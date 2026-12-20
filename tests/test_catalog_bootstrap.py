import asyncio
from unittest.mock import MagicMock, patch

import httpx
import pytest
from fastapi import HTTPException

from app.core.product_source import ProductSourceConflictError
from app.db.models import AIProduct
from app.repositories.product_repository import to_product_schema
from app.routes.products import sync_all_products_from_backend
from app.schemas.product import Product
from app.services.backend_sync import CatalogServiceError, map_dto_to_product
from app.services.catalog_bootstrap import (
    _refresh_prices,
    _run_startup_sync_once,
    bootstrap_catalog_on_startup,
    fetch_all_backend_products,
    maintain_catalog_prices,
    sync_backend_catalog,
)
from app.services.catalog_variant import VARIANT_SNAPSHOT_KEY, variants_from_product
from app.services.chat_tools import eligible_products
from app.services.consultation_core import parse_requirements


def _sample_product(product_id: int, title: str = "Laptop Demo") -> Product:
    return Product(product_id=product_id, title=title, category_name="laptop", brand="Dell")


def _priced_product(prices):
    return map_dto_to_product({
        "id": 14, "title": "Laptop M2", "topLevelCategory": "Laptop",
        "minPrice": min(prices.values()), "minSalePrice": min(prices.values()) * 94 // 100,
        "discountPercent": 6,
        "variants": [
            {"id": vid, "sku": f"KYRO-P14-V{vid}", "variantName": "8GB/256GB" if vid == 27 else "16GB/512GB",
             "price": price, "salePrice": price * 94 // 100, "stock": 2, "active": True}
            for vid, price in prices.items()
        ],
    })


def _old_row():
    product = _priced_product({27: 30_990_000, 28: 30_990_000})
    row = AIProduct(**product.model_dump(), source="catalog-event")
    row.specs[VARIANT_SNAPSHOT_KEY][0].update(stock=1, stock_version=9)
    row.specs["local"] = "preserve"
    row.embedding_metadata = {"policy": "preserve"}
    return row


def test_startup_reconciles_existing_prices_by_sku_and_keeps_stock_and_metadata():
    row = _old_row()
    fresh = _priced_product({28: 31_990_000, 27: 24_990_000})
    db = MagicMock()
    db.scalars.side_effect = [[row], MagicMock(**{"all.return_value": [14]})]
    with (
        patch("app.services.catalog_bootstrap.SessionLocal") as sessions,
        patch("app.services.catalog_bootstrap.fetch_all_backend_products", return_value=[fresh]) as fetch,
        patch("app.services.catalog_bootstrap._invalidate_caches") as invalidate,
        patch("app.services.catalog_bootstrap.upsert_product") as upsert,
    ):
        sessions.return_value.__enter__.return_value = db
        result = _run_startup_sync_once()
    assert result["updated"] == 1 and result["skipped_existing"] == 0
    fetch.assert_called_once()
    db.commit.assert_called_once()
    invalidate.assert_called_once()
    upsert.assert_not_called()
    assert (row.original_price, row.discounted_price) == (24_990_000, 23_490_600)
    product = to_product_schema(row)
    first, second = variants_from_product(product)
    assert (first.variant_id, first.price_vnd, first.sale_price_vnd) == (27, 24_990_000, 23_490_600)
    assert (second.variant_id, second.price_vnd, second.sale_price_vnd) == (28, 31_990_000, 30_070_600)
    assert (first.stock, first.stock_version) == (1, 9)
    assert row.source == "catalog-event" and row.specs["local"] == "preserve"
    assert row.embedding_metadata == {"policy": "preserve"}
    assert "23490600" in row.content_text and "29130600" not in row.content_text
    assert not _refresh_prices(row, fresh)
    matches = eligible_products(parse_requirements("Laptop dưới 25 triệu"), [product])
    assert [v.variant_id for v in matches.matched_variants[14]] == [27]


def test_reprice_when_parent_minimum_is_unchanged_can_change_the_recommended_sku():
    row = _old_row()
    assert _refresh_prices(row, _priced_product({27: 35_990_000, 28: 30_990_000}))
    matches = eligible_products(parse_requirements("Laptop"), [to_product_schema(row)])
    assert matches.matched_variants[14][0].variant_id == 28
    assert matches.candidates[14].discounted_price == 29_130_600


@pytest.mark.parametrize("change", ["other_product", "different_sku", "missing_variant", "seed", "inactive"])
def test_price_refresh_does_not_overwrite_unrelated_data(change):
    row = _old_row()
    product = _priced_product({27: 24_990_000, 28: 31_990_000})
    if change == "other_product":
        product.product_id = 15
    elif change == "different_sku":
        product.specs[VARIANT_SNAPSHOT_KEY][0]["sku"] = "REPLACED"
    elif change == "missing_variant":
        product.specs[VARIANT_SNAPSHOT_KEY].pop()
    elif change == "seed":
        row.source = "json-seed"
    else:
        row.is_active = False
    before = to_product_schema(row).model_copy(deep=True)
    assert not _refresh_prices(row, product)
    assert to_product_schema(row) == before


@pytest.mark.anyio
async def test_scheduled_price_check_retries_after_catalog_outage(monkeypatch):
    from app.services import catalog_bootstrap as service

    monkeypatch.setattr(service, "PRICE_RECHECK_SECONDS", 0)
    with (
        patch.object(service, "bootstrap_catalog_on_startup") as startup,
        patch.object(service, "_sync_prices_and_load_catalog",
                     side_effect=[CatalogServiceError("offline"), ([], 0), asyncio.CancelledError]) as refresh,
        pytest.raises(asyncio.CancelledError),
    ):
        await maintain_catalog_prices()
    startup.assert_awaited_once()
    assert refresh.call_count == 3


def test_fetch_all_backend_products_paginates_and_deduplicates():
    page0 = httpx.Response(
        200,
        json={
            "content": [
                {"id": 11, "title": "Laptop 11", "topLevelCategory": "Laptop"},
                {"id": 12, "title": "Laptop 12", "topLevelCategory": "Laptop"},
            ],
            "totalElements": 3,
            "last": False,
        },
    )
    page1 = httpx.Response(
        200,
        json={
            "content": [
                {"id": 12, "title": "Laptop 12 dup", "topLevelCategory": "Laptop"},
                {"id": 13, "title": "Laptop 13", "topLevelCategory": "Laptop"},
            ],
            "totalElements": 3,
            "last": True,
        },
    )
    with patch("app.services.catalog_bootstrap.httpx.Client") as client:
        client.return_value.__enter__.return_value.get.side_effect = [page0, page1]
        products = fetch_all_backend_products(catalog_url="http://api-gateway:8080", page_size=2)

    assert [p.product_id for p in products] == [11, 12, 13]


def test_fetch_all_backend_products_raises_on_upstream_error():
    with patch("app.services.catalog_bootstrap.httpx.Client") as client:
        client.return_value.__enter__.return_value.get.return_value = httpx.Response(503)
        with pytest.raises(CatalogServiceError):
            fetch_all_backend_products(catalog_url="http://api-gateway:8080")


def test_sync_backend_catalog_only_missing_preserves_existing_rows():
    db = MagicMock()
    db.scalars.return_value.all.return_value = [10]
    products = [_sample_product(10, "Existing"), _sample_product(11, "Missing")]

    with (
        patch("app.services.catalog_bootstrap.upsert_product", return_value="created") as upsert,
        patch("app.services.catalog_bootstrap._invalidate_caches") as invalidate,
    ):
        summary = sync_backend_catalog(db, only_missing=True, products=products)

    assert summary == {
        "fetched": 2,
        "created": 1,
        "updated": 0,
        "skipped_existing": 1,
        "skipped_conflicts": 0,
    }
    assert upsert.call_count == 1
    assert upsert.call_args.args[1].product_id == 11
    assert upsert.call_args.kwargs == {"commit": False, "source": "catalog-service"}
    db.commit.assert_called_once()
    invalidate.assert_called_once()


def test_sync_backend_catalog_full_sync_skips_source_conflicts_without_aborting():
    db = MagicMock()
    db.scalars.return_value.all.return_value = [10, 11]
    products = [_sample_product(10), _sample_product(11), _sample_product(12)]

    with (
        patch(
            "app.services.catalog_bootstrap.upsert_product",
            side_effect=[ProductSourceConflictError("seed row"), "updated", "created"],
        ),
        patch("app.services.catalog_bootstrap._invalidate_caches") as invalidate,
    ):
        summary = sync_backend_catalog(db, only_missing=False, products=products)

    assert summary == {
        "fetched": 3,
        "created": 1,
        "updated": 1,
        "skipped_existing": 0,
        "skipped_conflicts": 1,
    }
    db.commit.assert_called_once()
    invalidate.assert_called_once()


@pytest.mark.anyio
async def test_bootstrap_catalog_on_startup_retries_transient_catalog_errors():
    expected = {"fetched": 1, "created": 1, "updated": 0, "skipped_existing": 0, "skipped_conflicts": 0}
    with patch(
        "app.services.catalog_bootstrap._run_startup_sync_once",
        side_effect=[CatalogServiceError("gateway starting"), expected],
    ) as run_once:
        result = await bootstrap_catalog_on_startup(max_attempts=3, initial_delay=0.01, max_delay=0.02)

    assert result == expected
    assert run_once.call_count == 2


def test_sync_all_endpoint_returns_502_when_catalog_is_unavailable():
    with patch(
        "app.services.catalog_bootstrap.sync_backend_catalog",
        side_effect=CatalogServiceError("offline"),
    ):
        with pytest.raises(HTTPException) as error:
            sync_all_products_from_backend(only_missing=False, db=MagicMock(), _authorized=None)
    assert error.value.status_code == 502
