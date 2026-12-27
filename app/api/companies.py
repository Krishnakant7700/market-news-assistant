"""Company timeline and sentiment endpoints."""
from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.models.article import Article
from app.models.company import Company
from app.models.event import Event, EventArticle, Sentiment
from app.schemas.event import (
    SentimentItem,
    SentimentResponse,
    TimelineEvent,
    TimelineResponse,
)

router = APIRouter(prefix="/companies", tags=["companies"])


def _format_value(val: float | None) -> int | float | None:
    if val is None:
        return None
    return int(val) if float(val).is_integer() else round(val, 2)


@router.get("/{ticker}/timeline", response_model=TimelineResponse)
def get_company_timeline(
    ticker: str,
    db: Session = Depends(get_db),
) -> TimelineResponse:
    """Return deduplicated events for a company ticker (excluding withdrawn/deleted articles)."""
    ticker_norm = ticker.strip().upper()
    company = db.query(Company).filter(Company.ticker == ticker_norm).first()
    if company is None:
        return TimelineResponse(ticker=ticker_norm, events=[])

    events = (
        db.query(Event)
        .filter(Event.company_id == company.id)
        .order_by(Event.event_date.asc(), Event.id.asc())
        .all()
    )
    items: list[TimelineEvent] = []
    for ev in events:
        # Join Article defensively to guarantee withdrawn articles never leak into responses.
        rows = (
            db.query(EventArticle.article_id)
            .join(Article, Article.id == EventArticle.article_id)
            .filter(EventArticle.event_id == ev.id, Article.status == "published")
            .all()
        )
        article_ids = sorted(row[0] for row in rows)
        if not article_ids:
            continue
        items.append(
            TimelineEvent(
                event_type=ev.event_type,
                status=ev.status,
                value=_format_value(ev.value),
                date=ev.event_date,
                article_ids=article_ids,
            )
        )
    return TimelineResponse(ticker=company.ticker, events=items)


@router.get("/{ticker}/sentiment", response_model=SentimentResponse)
def get_company_sentiment(
    ticker: str,
    db: Session = Depends(get_db),
) -> SentimentResponse:
    """Return company-specific sentiment and exact supporting quotes."""
    ticker_norm = ticker.strip().upper()
    company = db.query(Company).filter(Company.ticker == ticker_norm).first()
    if company is None:
        return SentimentResponse(ticker=ticker_norm, articles=[])

    rows = (
        db.query(Sentiment)
        .join(Article, Article.id == Sentiment.article_id)
        .filter(Sentiment.company_id == company.id, Article.status == "published")
        .order_by(Sentiment.article_id.asc())
        .all()
    )
    items = [
        SentimentItem(
            article_id=row.article_id,
            sentiment=row.sentiment,
            quote=row.quote,
        )
        for row in rows
    ]
    return SentimentResponse(ticker=company.ticker, articles=items)
