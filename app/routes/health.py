import asyncio
from typing import Any

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request
from PIL import Image
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core import config
from app.core.security import require_internal_request
from app.db.session import get_db
from app.services import chat_image, llm_client


router = APIRouter()


@router.post("/internal/gemini/check", dependencies=[Depends(require_internal_request)])
async def check_gemini(request: Request) -> dict[str, str]:
    """Explicit, authenticated vision probe. Never run during liveness/readiness checks."""
    if config.LLM_PROVIDER != "gemini":
        raise HTTPException(status_code=409, detail="gemini_not_selected")
    if llm_client.configured_provider() != "gemini" or not config.GEMINI_MODEL.strip():
        raise HTTPException(status_code=503, detail="gemini_not_configured")
    # Use the same model and schema as photo chat, without any customer data.
    sample = chat_image.encode_jpeg(Image.new("RGB", (128, 128), "white"))
    try:
        async with asyncio.timeout(min(12.0, config.LLM_TOTAL_BUDGET_SECONDS)):
            await chat_image.request_vision_label(sample, getattr(request.app.state, "http_client", None))
    except (TimeoutError, httpx.HTTPError, ValueError, LookupError, TypeError) as exc:
        reason = llm_client.report_failure("gemini_check", exc)
        raise HTTPException(status_code=503, detail=reason) from None
    return {"status": "ok", "provider": "gemini"}


@router.get("/live")
def liveness_check() -> dict[str, str]:
    """Process liveness probe; it intentionally does not touch dependencies."""
    return {"status": "alive", "service": "ai-service"}


def _readiness_payload(db: Session) -> dict[str, str]:
    try:
        db.execute(text("SELECT 1"))
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=503,
            detail="Database connection failed",
        ) from exc

    return {
        "status": "ready",
        "service": "ai-service",
        "database": "ok",
    }


@router.get("/ready")
def readiness_check(db: Session = Depends(get_db)) -> dict[str, str]:
    """Readiness probe; durable processing requires PostgreSQL."""
    return _readiness_payload(db)


@router.get("/health")
def health_check(db: Session = Depends(get_db)) -> dict[str, str]:
    """Backward-compatible readiness alias."""
    return _readiness_payload(db)


@router.get("/metrics")
def metrics_check(db: Session = Depends(get_db)) -> dict[str, Any]:
    from app.services.recommendation.caching import recommendation_response_cache

    db_status = "connected"
    try:
        db.execute(text("SELECT 1"))
    except SQLAlchemyError:
        db_status = "disconnected"

    cache_backend = "redis" if recommendation_response_cache.redis_client else "memory_fallback"
    service_status = "healthy" if db_status == "connected" else "degraded"

    return {
        "service": "ai-service",
        "version": "1.0.0",
        "database_status": db_status,
        "cache_backend": cache_backend,
        "recommendation_cache_items": len(recommendation_response_cache),
        "status": service_status,
    }

