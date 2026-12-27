"""Schemas for chat endpoint following API_CONTRACT.md exactly."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

ChatIntent = Literal[
    "timeline",
    "sentiment",
    "compare",
    "delete",
    "cancelled",
    "clarify",
    "refuse",
    "out_of_scope",
]


class ChatRequest(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=128)
    message: str = Field(..., max_length=4000)


class ChatResponse(BaseModel):
    intent: ChatIntent
    tickers: list[str]
    reply: str
    article_ids: list[str]
    needs_confirmation: bool
