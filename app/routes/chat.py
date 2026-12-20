from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.core.security import RequestIdentity, get_request_identity
from app.core.rate_limit import enforce_chat_rate_limit
from app.core.privacy import redact_pii
from app.schemas.chat import ChatFeedbackRequest, ChatFeedbackResponse, ChatRequest, ChatResponse
from app.repositories.user_interaction_repository import record_chat_feedback
from app.services.chat_image import PreparedImage, prepare_image
from app.services.chat_v2 import process_turn, stream_turn

router = APIRouter()


async def _chat_image(image_base64: str | None) -> PreparedImage | None:
    if image_base64 is None:
        return None
    try:
        return await run_in_threadpool(prepare_image, image_base64)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/chat/feedback", response_model=ChatFeedbackResponse)
async def chat_feedback(
    feedback_req: ChatFeedbackRequest,
    db: Session = Depends(get_db),
    identity: RequestIdentity = Depends(get_request_identity),
    _rate_limit: None = Depends(enforce_chat_rate_limit),
) -> ChatFeedbackResponse:
    """Record explicit user feedback (thumbs_up / thumbs_down) on AI response."""
    record_chat_feedback(
        db=db,
        user_id=identity.resolve(feedback_req.user_id),
        message_text=redact_pii(feedback_req.message_text),
        feedback=feedback_req.feedback,
        session_id=feedback_req.session_id,
    )
    return ChatFeedbackResponse()



@router.post("/chat", response_model=ChatResponse)
async def chat_consultation(
    chat_req: ChatRequest,
    request: Request,
    db: Session = Depends(get_db),
    identity: RequestIdentity = Depends(get_request_identity),
    _rate_limit: None = Depends(enforce_chat_rate_limit),
) -> ChatResponse:
    """Multi-turn shopping assistant (JSON). Send back ``conversation_id`` to continue."""
    http_client = getattr(request.app.state, "http_client", None)
    return await process_turn(
        chat_req.message,
        conversation_id=chat_req.conversation_id,
        user_id=identity.resolve(chat_req.user_id),
        session_id=chat_req.session_id,
        db=db,
        limit=chat_req.limit,
        image_base64=await _chat_image(chat_req.image_base64),
        http_client=http_client,
    )


@router.post("/chat/stream")
async def chat_consultation_stream(
    chat_req: ChatRequest,
    request: Request,
    db: Session = Depends(get_db),
    identity: RequestIdentity = Depends(get_request_identity),
    _rate_limit: None = Depends(enforce_chat_rate_limit),
) -> StreamingResponse:
    """Send chat metadata first, followed by verified answer chunks over SSE."""
    http_client = getattr(request.app.state, "http_client", None)
    generator = stream_turn(
        chat_req.message,
        include_outcome=request.headers.get("X-Chat-Outcome") == "1",
        conversation_id=chat_req.conversation_id,
        user_id=identity.resolve(chat_req.user_id),
        session_id=chat_req.session_id,
        db=db,
        limit=chat_req.limit,
        image_base64=await _chat_image(chat_req.image_base64),
        http_client=http_client,
    )
    return StreamingResponse(
        generator,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )



