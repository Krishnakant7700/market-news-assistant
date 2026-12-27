"""Schemas for timeline and sentiment endpoints following API_CONTRACT.md exactly."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

EventType = Literal[
    "results",
    "recall",
    "order_win",
    "regulatory",
    "layoffs",
    "acquisition",
    "fire",
    "other",
]
EventStatus = Literal["confirmed", "rumour", "denied"]
SentimentLabel = Literal["positive", "negative", "neutral", "mixed"]


class TimelineEvent(BaseModel):
    event_type: EventType
    status: EventStatus
    value: int | float | None
    date: str
    article_ids: list[str]


class TimelineResponse(BaseModel):
    ticker: str
    events: list[TimelineEvent]


class SentimentItem(BaseModel):
    article_id: str
    sentiment: SentimentLabel
    quote: str


class SentimentResponse(BaseModel):
    ticker: str
    articles: list[SentimentItem]
