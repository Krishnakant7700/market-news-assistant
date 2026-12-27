"""Event, EventArticle, and Sentiment ORM models."""
from __future__ import annotations

from sqlalchemy import Float, ForeignKey, Index, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.database import Base


class Event(Base):
    """Deduplicated real-world event for a single company."""

    __tablename__ = "events"
    __table_args__ = (
        Index("ix_events_company_date", "company_id", "event_date"),
        Index("ix_events_company_type", "company_id", "event_type"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    company_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("companies.id", ondelete="CASCADE"), nullable=False, index=True
    )
    event_type: Mapped[str] = mapped_column(String(32), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="confirmed")
    value: Mapped[float | None] = mapped_column(Float, nullable=True)
    unit: Mapped[str | None] = mapped_column(String(32), nullable=True)
    event_date: Mapped[str] = mapped_column(String(16), nullable=False)
    summary: Mapped[str] = mapped_column(Text, nullable=False, default="")
    evidence: Mapped[str] = mapped_column(Text, nullable=False, default="")
    normalized_key: Mapped[str] = mapped_column(Text, nullable=False, default="")
    latest_published_at: Mapped[str] = mapped_column(String(64), nullable=False, default="")

    company = relationship("Company", back_populates="events")
    article_links = relationship("EventArticle", back_populates="event", cascade="all, delete-orphan")


class EventArticle(Base):
    """Traceability link between a deduplicated event and its supporting articles."""

    __tablename__ = "event_articles"
    __table_args__ = (
        Index("ix_event_articles_article_id", "article_id"),
    )

    event_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("events.id", ondelete="CASCADE"), primary_key=True
    )
    article_id: Mapped[str] = mapped_column(
        String(128), ForeignKey("articles.id", ondelete="CASCADE"), primary_key=True
    )

    event = relationship("Event", back_populates="article_links")
    article = relationship("Article", back_populates="event_links")


class Sentiment(Base):
    """Company-specific sentiment derived from a single published article."""

    __tablename__ = "sentiments"
    __table_args__ = (
        UniqueConstraint("company_id", "article_id", name="uq_sentiments_company_article"),
        Index("ix_sentiments_company_id", "company_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    company_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("companies.id", ondelete="CASCADE"), nullable=False
    )
    article_id: Mapped[str] = mapped_column(
        String(128), ForeignKey("articles.id", ondelete="CASCADE"), nullable=False
    )
    sentiment: Mapped[str] = mapped_column(String(16), nullable=False)
    quote: Mapped[str] = mapped_column(Text, nullable=False)

    company = relationship("Company", back_populates="sentiments")
    article = relationship("Article", back_populates="sentiments")
