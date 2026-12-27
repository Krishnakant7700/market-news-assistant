"""Schemas for ingestion and article validation."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class IngestRequest(BaseModel):
    feed_url: str = Field(..., min_length=1, description="Base URL of the news feed server.")


class IngestResponse(BaseModel):
    stored: int
    rejected: list[str]


class ResetResponse(BaseModel):
    status: Literal["ok"] = "ok"
