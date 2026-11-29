"""Startup bootstrap and full catalog synchronization from backend catalog-service.

Keeps ``ai_products`` populated on fresh databases and fills in products that
existed in ``catalog-service`` before the RabbitMQ consumer started listening.
"""

from __future__ import annotations

import asyncio
import logging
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
from app.services.recommendation.caching import recommendation_response_cache

logger = logging.getLogger("ai-service.catalog-bootstrap")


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


def _run_startup_sync_once() -> dict[str, int]:
    with SessionLocal() as db:
        return sync_backend_catalog(db, only_missing=True)


async def bootstrap_catalog_on_startup(
    *,
    max_attempts: int = 10,
    initial_delay: float = 5.0,
    max_delay: float = 30.0,
) -> dict[str, int] | None:
    """Sync missing catalog products in the background with bounded retries."""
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
