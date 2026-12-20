"""Startup bootstrap and full catalog synchronization from backend catalog-service.

Keeps ``ai_products`` populated on fresh databases and fills in products that
existed in ``catalog-service`` before the RabbitMQ consumer started listening.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from typing import Any

import httpx
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import CATALOG_SERVICE_URL
from app.core.product_source import ProductSourceConflictError
from app.db.models import AIProduct
from app.db.session import SessionLocal
from app.repositories import product_repository as prod_repo
from app.repositories.product_repository import upsert_product
from app.schemas.product import Product
from app.services.backend_sync import CatalogServiceError, map_dto_to_product
from app.services.catalog_variant import VARIANT_SNAPSHOT_KEY, variants_from_product
from app.services.product_content import build_content_text
from app.services.recommendation.caching import recommendation_response_cache

logger = logging.getLogger("ai-service.catalog-bootstrap")
PRICE_RECHECK_SECONDS = 15 * 60


def _invalidate_caches() -> None:
    recommendation_response_cache.clear()
    prod_repo._products_cache = None
    prod_repo._products_cache_time = 0.0


def fetch_all_backend_products(
    *,
    catalog_url: str | None = None,
    page_size: int = 100,
    timeout: float = 10.0,
) -> list[Product]:
    """Fetch all active catalog products via paginated GET /api/v1/products."""
    base_url = (catalog_url or CATALOG_SERVICE_URL).rstrip("/")
    endpoint = f"{base_url}/api/v1/products"
    products: list[Product] = []
    seen_ids: set[int] = set()

    try:
        with httpx.Client(timeout=timeout) as client:
            for page in range(1000):
                response = client.get(endpoint, params={"page": page, "size": page_size})
                if response.status_code != 200:
                    raise CatalogServiceError(
                        f"Catalog list returned HTTP {response.status_code}"
                    )
                payload: Any = response.json()
                if not isinstance(payload, dict):
                    raise CatalogServiceError("Catalog list response is not a JSON object")

                items = payload.get("content")
                total_elements = payload.get("totalElements")
                if not isinstance(items, list):
                    raise CatalogServiceError("Catalog list response missing 'content' list")

                if not items:
                    break

                for item in items:
                    if not isinstance(item, dict) or type(item.get("id")) is not int:
                        raise CatalogServiceError("Catalog list contains an invalid product item")
                    product_id = item["id"]
                    if product_id in seen_ids:
                        continue
                    seen_ids.add(product_id)
                    products.append(map_dto_to_product(item))

                is_last = bool(payload.get("last"))
                if is_last or (
                    isinstance(total_elements, int) and len(products) >= total_elements
                ) or len(items) < page_size:
                    break
    except CatalogServiceError:
        raise
    except (httpx.HTTPError, ValueError) as exc:
        raise CatalogServiceError(
            f"Catalog list fetch failed ({type(exc).__name__})"
        ) from exc

    return sorted(products, key=lambda product: product.product_id)


def sync_backend_catalog(
    db: Session,
    *,
    only_missing: bool = False,
    products: list[Product] | None = None,
) -> dict[str, int]:
    """Upsert backend products into ``ai_products`` and refresh caches when changed."""
    snapshot = products if products is not None else fetch_all_backend_products()
    existing_ids = set(db.scalars(select(AIProduct.product_id)).all())

    created = 0
    updated = 0
    skipped_existing = 0
    skipped_conflicts = 0

    for product in snapshot:
        if only_missing and product.product_id in existing_ids:
            skipped_existing += 1
            continue
        try:
            action = upsert_product(db, product, commit=False, source="catalog-service")
        except ProductSourceConflictError as exc:
            skipped_conflicts += 1
            logger.warning(
                "Skipped product %d during catalog sync due to source conflict: %s",
                product.product_id,
                exc,
            )
            continue
        if action == "created":
            created += 1
        else:
            updated += 1

    if created or updated:
        db.commit()
        _invalidate_caches()
    else:
        db.rollback()

    return {
        "fetched": len(snapshot),
        "created": created,
        "updated": updated,
        "skipped_existing": skipped_existing,
        "skipped_conflicts": skipped_conflicts,
    }


def _refresh_prices(row: AIProduct, incoming: Product) -> bool:
    """Patch prices only. An existing SKU must match by product, variant ID and code."""
    if row.product_id != incoming.product_id or not row.is_active or row.source == "json-seed":
        return False
    if incoming.original_price is None or incoming.discounted_price is None:
        return False
    current = prod_repo.to_product_schema(row)
    stored = variants_from_product(current)
    prices = {(v.variant_id, v.sku): v for v in variants_from_product(incoming)}
    if not stored or {(v.variant_id, v.sku) for v in stored} != prices.keys():
        # Changes in SKU membership require a lifecycle event or a full sync.
        return False

    specs = current.specs or {}
    rows = []
    for variant, raw in zip(stored, specs[VARIANT_SNAPSHOT_KEY], strict=True):
        quote = prices[variant.variant_id, variant.sku]
        rows.append(dict(raw, price_vnd=quote.price_vnd, sale_price_vnd=quote.sale_price_vnd))
    discount = incoming.discount_percent if incoming.discount_percent is not None else row.discount_percent
    if (
        rows == specs[VARIANT_SNAPSHOT_KEY]
        and row.original_price == incoming.original_price
        and row.discounted_price == incoming.discounted_price
        and row.discount_percent == discount
    ):
        return False

    row.original_price = incoming.original_price
    row.discounted_price = incoming.discounted_price
    row.discount_percent = discount
    row.specs = {**specs, VARIANT_SNAPSHOT_KEY: rows}
    # Search text contains prices, while semantic embeddings deliberately exclude them.
    row.content_text = build_content_text(prod_repo.to_product_schema(row))
    return True


def _sync_prices_and_load_catalog() -> tuple[list[Product], int]:
    # Direct SQL migrations can change prices without publishing product.updated.
    # Fetch before taking locks, and leave concurrent event updates untouched.
    started_at = datetime.now(timezone.utc)
    products = fetch_all_backend_products()
    by_id = {p.product_id: p for p in products}
    changed = 0
    with SessionLocal() as db:
        existing = db.scalars(
            select(AIProduct).where(
                AIProduct.is_active.is_(True),
                AIProduct.product_id.in_(by_id.keys()),
                AIProduct.updated_at < started_at,
            ).order_by(AIProduct.product_id).with_for_update()
        )
        for row in existing:
            try:
                changed += int(_refresh_prices(row, by_id[row.product_id]))
            except ValueError:
                logger.warning("Skipping invalid price snapshot for product %d", row.product_id)
        if changed:
            db.commit()
            _invalidate_caches()
    return products, changed


def _run_startup_sync_once() -> dict[str, int]:
    products, changed = _sync_prices_and_load_catalog()
    with SessionLocal() as db:
        summary = sync_backend_catalog(db, only_missing=True, products=products)
    summary["updated"] += changed
    summary["skipped_existing"] -= changed
    return summary


async def bootstrap_catalog_on_startup(
    *,
    max_attempts: int = 10,
    initial_delay: float = 5.0,
    max_delay: float = 30.0,
) -> dict[str, int] | None:
    """Refresh prices and add missing catalog products with bounded retries."""
    delay = initial_delay
    for attempt in range(1, max_attempts + 1):
        try:
            summary = await asyncio.to_thread(_run_startup_sync_once)
            logger.info("Catalog startup bootstrap completed: %s", summary)
            return summary
        except asyncio.CancelledError:
            raise
        except CatalogServiceError as exc:
            if attempt >= max_attempts:
                logger.warning(
                    "Catalog startup bootstrap gave up after %d attempts: %s",
                    attempt,
                    exc,
                )
                return None
            logger.info(
                "Catalog startup bootstrap attempt %d/%d deferred (%s); retrying in %.1fs",
                attempt,
                max_attempts,
                exc,
                delay,
            )
            await asyncio.sleep(delay)
            delay = min(delay * 1.5, max_delay)
        except Exception:
            logger.exception("Unexpected error during catalog startup bootstrap")
            return None
    return None


async def maintain_catalog_prices() -> None:
    """Keep the normal event path fast and repair missed price events in the background."""
    await bootstrap_catalog_on_startup()
    while True:
        await asyncio.sleep(PRICE_RECHECK_SECONDS)
        try:
            _, changed = await asyncio.to_thread(_sync_prices_and_load_catalog)
            if changed:
                logger.info("Reconciled SKU prices for %d products", changed)
        except CatalogServiceError as exc:
            logger.warning("Catalog price refresh deferred: %s", exc)
        except Exception:
            logger.exception("Catalog price refresh failed")
