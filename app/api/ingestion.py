"""Ingestion endpoint."""
from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.schemas.article import IngestRequest, IngestResponse
from app.services.ingestion_service import FeedIngestionError, IngestionService

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/ingest", response_model=IngestResponse, tags=["ingestion"])
def ingest_feed(
    payload: IngestRequest,
    db: Session = Depends(get_db),
) -> IngestResponse:
    """Collect companies and articles from the configured feed URL."""
    service = IngestionService()
    try:
        result = service.ingest(db, payload.feed_url)
    except FeedIngestionError as exc:
        logger.error("Feed ingestion failed: %s", exc)
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return IngestResponse(stored=result["stored"], rejected=result["rejected"])
