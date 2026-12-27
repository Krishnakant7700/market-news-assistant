"""ChatSession ORM model for conversation memory and pending confirmations."""
from __future__ import annotations

import json
from typing import Any

from sqlalchemy import String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.core.database import Base


class ChatSession(Base):
    """Persists per-session context and pending destructive actions."""

    __tablename__ = "chat_sessions"

    session_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    last_company_context_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    pending_action_json: Mapped[str | None] = mapped_column(Text, nullable=True, default=None)
    updated_at: Mapped[str] = mapped_column(String(64), nullable=False, default="")

    @property
    def last_company_context(self) -> list[str]:
        try:
            data = json.loads(self.last_company_context_json)
            return [str(t) for t in data] if isinstance(data, list) else []
        except json.JSONDecodeError:
            return []

    @last_company_context.setter
    def last_company_context(self, value: list[str]) -> None:
        self.last_company_context_json = json.dumps(value)

    @property
    def pending_action(self) -> dict[str, Any] | None:
        if not self.pending_action_json:
            return None
        try:
            data = json.loads(self.pending_action_json)
            return data if isinstance(data, dict) else None
        except json.JSONDecodeError:
            return None

    @pending_action.setter
    def pending_action(self, value: dict[str, Any] | None) -> None:
        self.pending_action_json = None if value is None else json.dumps(value)
