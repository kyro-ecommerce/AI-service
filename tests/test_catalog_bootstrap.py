from unittest.mock import MagicMock, patch

import httpx
import pytest
from fastapi import HTTPException

from app.core.product_source import ProductSourceConflictError
from app.routes.products import sync_all_products_from_backend
from app.schemas.product import Product
from app.services.backend_sync import CatalogServiceError
from app.services.catalog_bootstrap import (
    bootstrap_catalog_on_startup,
    fetch_all_backend_products,
    sync_backend_catalog,
)


def _sample_product(product_id: int, title: str = "Laptop Demo") -> Product:
    return Product(product_id=product_id, title=title, category_name="laptop", brand="Dell")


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
