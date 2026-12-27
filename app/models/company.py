"""Company ORM model."""
from __future__ import annotations

import json

from sqlalchemy import Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.database import Base


class Company(Base):
    """Represents a tracked company loaded dynamically from the news feed."""

    __tablename__ = "companies"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ticker: Mapped[str] = mapped_column(String(32), unique=True, nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    aliases_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")

    article_links = relationship("CompanyArticle", back_populates="company", cascade="all, delete-orphan")
    events = relationship("Event", back_populates="company", cascade="all, delete-orphan")
    sentiments = relationship("Sentiment", back_populates="company", cascade="all, delete-orphan")

    @property
    def aliases(self) -> list[str]:
        try:
            data = json.loads(self.aliases_json)
            return [str(a) for a in data] if isinstance(data, list) else []
        except json.JSONDecodeError:
            return []

    @aliases.setter
    def aliases(self, value: list[str]) -> None:
        self.aliases_json = json.dumps(value)
