"""Orchestrates article NLP processing, deduplication, and derived table rebuilds."""
from __future__ import annotations

import logging

from sqlalchemy.orm import Session

from app.models.article import Article, CompanyArticle
from app.models.company import Company
from app.models.event import Event, EventArticle, Sentiment
from app.services.company_resolver import find_companies_in_article
from app.services.correction_handler import merge_company_events
from app.services.event_extractor import ExtractedEvent, extract_event_for_company
from app.services.llm_service import LLMService
from app.services.sentiment_analyzer import analyze_sentiment_for_company
from app.utils.text_cleaner import strip_injection_sentences

logger = logging.getLogger(__name__)


class ArticleProcessor:
    """Builds company links, deduplicated events, and per-company sentiments."""

    def __init__(self, llm_service: LLMService | None = None) -> None:
        self.llm_service = llm_service or LLMService()

    def rebuild_all_derived_data(self, db: Session) -> dict[str, int]:
        """Recompute derived tables cleanly from published articles.

        Why rebuild? Because feeds can deliver out-of-order pages, newer versions
        (e.g. value revisions), late withdrawals, corrections, and rumour denials.
        Rebuilding derived state from the authoritative highest-version articles
        guarantees zero stale events, zero withdrawn leakage, and idempotency.
        """
        companies = db.query(Company).order_by(Company.id.asc()).all()
        published_articles = (
            db.query(Article)
            .filter(Article.status == "published")
            .order_by(Article.published_at.asc(), Article.id.asc())
            .all()
        )

        # Clear derived tables inside the same transaction so readers never see partial state.
        db.query(EventArticle).delete()
        db.query(Event).delete()
        db.query(Sentiment).delete()
        db.query(CompanyArticle).delete()
        db.flush()

        extractions_by_company: dict[int, list[ExtractedEvent]] = {c.id: [] for c in companies}
        sentiment_count = 0
        link_count = 0

        for article in published_articles:
            safe_body_for_matching = strip_injection_sentences(article.clean_body)
            matched_companies = find_companies_in_article(
                article.clean_headline,
                safe_body_for_matching,
                companies,
            )
            if not matched_companies:
                continue

            for company in matched_companies:
                db.add(CompanyArticle(company_id=company.id, article_id=article.id))
                link_count += 1

                ext = extract_event_for_company(
                    article_id=article.id,
                    clean_headline=article.clean_headline,
                    clean_body=article.clean_body,
                    event_date=article.event_date,
                    published_at=article.published_at,
                    company=company,
                    all_companies=companies,
                )
                sent = analyze_sentiment_for_company(
                    article_id=article.id,
                    clean_headline=article.clean_headline,
                    clean_body=article.clean_body,
                    company=company,
                    all_companies=companies,
                )

                # When Gemini/OpenAI is configured, enhance articles (all published articles by
                # default, or only 'other' if LLM_ENHANCE_ALL_ARTICLES=false). Every LLM output
                # is strictly validated against allowlists and exact body quotes before acceptance.
                should_call_llm = self.llm_service.enabled and (
                    self.llm_service.settings.llm_enhance_all_articles
                    or (ext.event_type == "other" and not ext.is_correction)
                )
                if should_call_llm:
                    refined = self.llm_service.refine_article_analysis(
                        company_name=company.name,
                        ticker=company.ticker,
                        clean_headline=article.clean_headline,
                        clean_body=article.clean_body,
                    )
                    if refined:
                        ext.event_type = refined["event_type"]
                        ext.status = refined["status"]
                        if refined["value"] is not None:
                            ext.value = refined["value"]
                        sent.sentiment = refined["sentiment"]
                        sent.quote = refined["quote"]

                extractions_by_company[company.id].append(ext)
                db.add(
                    Sentiment(
                        company_id=company.id,
                        article_id=article.id,
                        sentiment=sent.sentiment,
                        quote=sent.quote,
                    )
                )
                sentiment_count += 1

        event_count = 0
        for company in companies:
            company_exts = extractions_by_company.get(company.id, [])
            if not company_exts:
                continue
            clusters = merge_company_events(company_exts)
            for cluster in clusters:
                event_row = Event(
                    company_id=cluster.company_id,
                    event_type=cluster.event_type,
                    status=cluster.status,
                    value=float(cluster.value) if cluster.value is not None else None,
                    unit=cluster.unit,
                    event_date=cluster.event_date,
                    summary=cluster.summary,
                    evidence=cluster.evidence,
                    normalized_key=" ".join(sorted(cluster.tokens))[:500],
                    latest_published_at=cluster.latest_published_at,
                )
                db.add(event_row)
                db.flush()
                for art_id in cluster.article_ids:
                    db.add(EventArticle(event_id=event_row.id, article_id=art_id))
                event_count += 1

        logger.info(
            "Rebuilt derived data: %d companies, %d published articles, %d links, %d events, %d sentiments",
            len(companies),
            len(published_articles),
            link_count,
            event_count,
            sentiment_count,
        )
        return {
            "links": link_count,
            "events": event_count,
            "sentiments": sentiment_count,
        }
