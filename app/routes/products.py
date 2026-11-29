from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.core.security import require_internal_request
from app.core.product_source import ProductSourceConflictError
from app.repositories.product_repository import (
    deactivate_product,
    list_active_product_summaries,
    upsert_product,
)
from app.schemas.product import (
    Product,
    ProductDeactivateResponse,
    ProductListResponse,
    ProductSyncResponse,
)


router = APIRouter()


@router.get("/products", response_model=ProductListResponse)
def get_products(
    page: int = Query(default=1, ge=1),
    size: int = Query(default=50, ge=1, le=100),
    db: Session = Depends(get_db),
) -> ProductListResponse:
    products, total = list_active_product_summaries(db, page=page, size=size)

    return ProductListResponse(
        items=products,
        total=total,
        page=page,
        size=size,
    )


@router.post("/products/sync", response_model=ProductSyncResponse)
def sync_product(
    product: Product,
    db: Session = Depends(get_db),
    _authorized: None = Depends(require_internal_request),
) -> ProductSyncResponse:
    try:
        action = upsert_product(db, product, source="internal-sync")
    except ProductSourceConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    return ProductSyncResponse(
        message="Product synced successfully",
        product_id=product.product_id,
        action=action,
    )


@router.patch("/products/{product_id}/deactivate", response_model=ProductDeactivateResponse)
def deactivate_product_by_id(
    product_id: int,
    db: Session = Depends(get_db),
    _authorized: None = Depends(require_internal_request),
) -> ProductDeactivateResponse:
    try:
        was_deactivated = deactivate_product(db, product_id, source="internal-sync")
    except ProductSourceConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    if not was_deactivated:
        raise HTTPException(status_code=404, detail="Product not found")

    return ProductDeactivateResponse(
        message="Product deactivated successfully",
        product_id=product_id,
    )


@router.post("/products/sync-backend/{product_id}")
def sync_product_from_backend(
    product_id: int,
    db: Session = Depends(get_db),
    _authorized: None = Depends(require_internal_request),
):
    from app.services.backend_sync import CatalogServiceError, fetch_product_dto_from_backend, map_dto_to_product

    try:
        dto = fetch_product_dto_from_backend(product_id)
        product = map_dto_to_product(dto) if dto is not None else None
    except (CatalogServiceError, ValueError) as exc:
        raise HTTPException(status_code=502, detail="Catalog Service is unavailable or returned an invalid product") from exc
    if not dto:
        raise HTTPException(
            status_code=404,
            detail=f"Product ID {product_id} not found in Backend Catalog Service",
        )

    if product is None:
        raise HTTPException(status_code=502, detail="Catalog Service returned an invalid product")
    try:
        action = upsert_product(db, product, source="catalog-service")
    except ProductSourceConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    return {
        "message": f"Successfully synced product {product_id} from Backend",
        "action": action,
        "product_id": product_id,
        "title": product.title,
    }


@router.post("/products/sync-backend-all")
def sync_all_products_from_backend(
    only_missing: bool = Query(default=False),
    db: Session = Depends(get_db),
    _authorized: None = Depends(require_internal_request),
):
    from app.services.backend_sync import CatalogServiceError
    from app.services.catalog_bootstrap import sync_backend_catalog

    try:
        summary = sync_backend_catalog(db, only_missing=only_missing)
    except CatalogServiceError as exc:
        raise HTTPException(
            status_code=502,
            detail="Catalog Service is unavailable or returned an invalid product list",
        ) from exc

    return {
        "message": "Backend catalog synchronization completed",
        "only_missing": only_missing,
        **summary,
    }

