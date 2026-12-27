"""Reset and health routes."""
from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.database import get_db
from app.models.article import Article, CompanyArticle
from app.models.company import Company
from app.models.event import Event, EventArticle, Sentiment
from app.models.session import ChatSession
from app.schemas.article import ResetResponse

router = APIRouter()


@router.get("/health", tags=["system"])
def health_check() -> dict[str, str]:
    """Liveness check reporting whether optional LLM mode is active."""
    settings = get_settings()
    mode = settings.active_llm_provider or "deterministic"
    return {"status": "ok", "mode": mode}


@router.post("/reset", response_model=ResetResponse, tags=["system"])
def reset_all(db: Session = Depends(get_db)) -> ResetResponse:
    """Clear all stored news, derived events/sentiments, companies, and chat sessions."""
    try:
        db.query(EventArticle).delete()
        db.query(Event).delete()
        db.query(Sentiment).delete()
        db.query(CompanyArticle).delete()
        db.query(Article).delete()
        db.query(Company).delete()
        db.query(ChatSession).delete()
        db.commit()
    except Exception:
        db.rollback()
        raise
    return ResetResponse(status="ok")
