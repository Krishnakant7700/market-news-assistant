"""Article and CompanyArticle ORM models."""
from __future__ import annotations

from sqlalchemy import ForeignKey, Index, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.database import Base


class Article(Base):
    """Stores the highest-version record for each ingested article ID."""

    __tablename__ = "articles"

    id: Mapped[str] = mapped_column(String(128), primary_key=True)
    version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="published", index=True)
    headline: Mapped[str] = mapped_column(Text, nullable=False)
    clean_headline: Mapped[str] = mapped_column(Text, nullable=False)
    body: Mapped[str] = mapped_column(Text, nullable=False)
    clean_body: Mapped[str] = mapped_column(Text, nullable=False)
    source: Mapped[str] = mapped_column(String(255), nullable=False, default="")
    published_at: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    event_date: Mapped[str] = mapped_column(String(16), nullable=False, index=True)

    company_links = relationship("CompanyArticle", back_populates="article", cascade="all, delete-orphan")
    event_links = relationship("EventArticle", back_populates="article", cascade="all, delete-orphan")
    sentiments = relationship("Sentiment", back_populates="article", cascade="all, delete-orphan")


class CompanyArticle(Base):
    """Many-to-many association between companies and active articles."""

    __tablename__ = "company_articles"
    __table_args__ = (
        Index("ix_company_articles_article_id", "article_id"),
    )

    company_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("companies.id", ondelete="CASCADE"), primary_key=True
    )
    article_id: Mapped[str] = mapped_column(
        String(128), ForeignKey("articles.id", ondelete="CASCADE"), primary_key=True
    )

    company = relationship("Company", back_populates="article_links")
    article = relationship("Article", back_populates="company_links")
