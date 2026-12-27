"""Chat endpoint."""
from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.schemas.chat import ChatRequest, ChatResponse
from app.services.chat_service import ChatService

router = APIRouter()


@router.post("/chat", response_model=ChatResponse, tags=["chat"])
def chat_endpoint(
    payload: ChatRequest,
    db: Session = Depends(get_db),
) -> ChatResponse:
    """Route a user message with session memory and safe deletion confirmation."""
    service = ChatService()
    result = service.handle_message(db, payload.session_id, payload.message)
    return ChatResponse(**result)
