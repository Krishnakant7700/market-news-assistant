"""Reliable news feed ingestion with pagination, retries, rate-limit handling, and validation."""
from __future__ import annotations

import logging
import random
import time
from typing import Any

import httpx
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.models.article import Article
from app.models.company import Company
from app.services.article_processor import ArticleProcessor
from app.utils.date_utils import parse_iso8601, to_event_date
from app.utils.text_cleaner import clean_html_text

logger = logging.getLogger(__name__)

_VALID_ARTICLE_STATUSES = {"published", "withdrawn"}


class FeedIngestionError(RuntimeError):
    """Raised when the upstream feed cannot be reached or fails past retry limits."""


def validate_article_record(raw: object) -> tuple[dict[str, Any] | None, str | None]:
    """Validate a single article dictionary against API_CONTRACT.md.

    Returns (validated_article, None) if valid, or (None, article_id_or_None) if invalid.
    """
    if not isinstance(raw, dict):
        return None, None

    raw_id = raw.get("id")
    article_id = raw_id.strip() if isinstance(raw_id, str) else None
    if not article_id:
        return None, None

    headline = raw.get("headline")
    if not isinstance(headline, str) or not headline.strip():
        return None, article_id

    body = raw.get("body")
    if not isinstance(body, str) or not body.strip():
        return None, article_id

    published_at = raw.get("published_at")
    if parse_iso8601(published_at) is None:
        return None, article_id

    status = raw.get("status", "published")
    if not isinstance(status, str) or status.strip().lower() not in _VALID_ARTICLE_STATUSES:
        return None, article_id

    version = raw.get("version", 1)
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        return None, article_id

    source = raw.get("source", "")
    if not isinstance(source, str):
        source = str(source)

    iso_str = published_at.strip()
    return {
        "id": article_id,
        "version": version,
        "status": status.strip().lower(),
        "headline": headline.strip(),
        "clean_headline": clean_html_text(headline),
        "body": body.strip(),
        "clean_body": clean_html_text(body),
        "source": source.strip(),
        "published_at": iso_str,
        "event_date": to_event_date(iso_str),
    }, None


class IngestionService:
    """Fetches companies and paginated news from the feed and updates SQLite safely."""

    def __init__(
        self,
        settings: Settings | None = None,
        processor: ArticleProcessor | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.processor = processor or ArticleProcessor()

    def _compute_backoff(self, attempt: int) -> float:
        exp = self.settings.feed_base_backoff * (2 ** attempt)
        jitter = random.uniform(0.0, 0.25)
        return min(exp + jitter, self.settings.feed_max_backoff)

    def _parse_retry_after(self, header_value: str | None, attempt: int) -> float:
        if header_value:
            try:
                seconds = float(header_value.strip())
                return max(0.1, min(seconds, self.settings.feed_max_backoff))
            except ValueError:
                pass
        return self._compute_backoff(attempt)

    def _get_json_with_retries(
        self,
        client: httpx.Client,
        url: str,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Perform a GET request with bounded retries for 429, 5xx, timeouts, and broken JSON."""
        last_error: str = "unknown error"
        headers = {"X-Api-Key": self.settings.default_feed_api_key}

        for attempt in range(self.settings.feed_max_retries + 1):
            try:
                response = client.get(url, params=params, headers=headers)
            except (httpx.TimeoutException, httpx.ConnectError, httpx.RequestError) as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                logger.warning("Feed request error for %s params=%s (attempt %d): %s", url, params, attempt + 1, last_error)
                if attempt < self.settings.feed_max_retries:
                    time.sleep(self._compute_backoff(attempt))
                    continue
                break

            if response.status_code == 429:
                wait = self._parse_retry_after(response.headers.get("Retry-After"), attempt)
                last_error = f"HTTP 429 rate limited (Retry-After={wait:.2f}s)"
                logger.info("Rate limited by feed (%s); sleeping %.2fs (attempt %d)", url, wait, attempt + 1)
                if attempt < self.settings.feed_max_retries:
                    time.sleep(wait)
                    continue
                break

            if 500 <= response.status_code < 600:
                last_error = f"HTTP {response.status_code}"
                logger.warning("Feed server error %s for %s params=%s (attempt %d)", response.status_code, url, params, attempt + 1)
                if attempt < self.settings.feed_max_retries:
                    time.sleep(self._compute_backoff(attempt))
                    continue
                break

            if response.status_code >= 400:
                raise FeedIngestionError(f"Feed rejected request with HTTP {response.status_code}")

            try:
                payload = response.json()
            except ValueError as exc:
                last_error = f"Malformed JSON: {exc}"
                logger.warning("Malformed JSON from %s params=%s (attempt %d)", url, params, attempt + 1)
                if attempt < self.settings.feed_max_retries:
                    time.sleep(self._compute_backoff(attempt))
                    continue
                break

            if not isinstance(payload, dict):
                last_error = "Response JSON is not an object"
                logger.warning("Unexpected JSON type from %s params=%s (attempt %d)", url, params, attempt + 1)
                if attempt < self.settings.feed_max_retries:
                    time.sleep(self._compute_backoff(attempt))
                    continue
                break

            return payload

        raise FeedIngestionError(f"Exhausted retries fetching {url}: {last_error}")

    def _upsert_companies(self, db: Session, raw_companies: list[Any]) -> int:
        count = 0
        for item in raw_companies:
            if not isinstance(item, dict):
                continue
            ticker = item.get("ticker")
            name = item.get("name")
            if not isinstance(ticker, str) or not ticker.strip():
                continue
            if not isinstance(name, str) or not name.strip():
                continue
            aliases = item.get("aliases", [])
            if not isinstance(aliases, list):
                aliases = []
            clean_aliases = [str(a).strip() for a in aliases if isinstance(a, str) and a.strip()]

            ticker_norm = ticker.strip().upper()
            existing = db.query(Company).filter(Company.ticker == ticker_norm).first()
            if existing is None:
                company = Company(ticker=ticker_norm, name=name.strip())
                company.aliases = clean_aliases
                db.add(company)
            else:
                existing.name = name.strip()
                existing.aliases = clean_aliases
            count += 1
        db.flush()
        return count

    def _upsert_article(self, db: Session, record: dict[str, Any]) -> bool:
        """Upsert article ensuring highest version wins and repeated ingests stay idempotent.

        Returns True if the article was newly inserted or updated to a higher version.
        """
        existing = db.get(Article, record["id"])
        if existing is None:
            db.add(Article(**record))
            return True
        if record["version"] > existing.version:
            existing.version = record["version"]
            existing.status = record["status"]
            existing.headline = record["headline"]
            existing.clean_headline = record["clean_headline"]
            existing.body = record["body"]
            existing.clean_body = record["clean_body"]
            existing.source = record["source"]
            existing.published_at = record["published_at"]
            existing.event_date = record["event_date"]
            return True
        return False

    def ingest(self, db: Session, feed_url: str) -> dict[str, Any]:
        """Execute full ingestion cycle against `feed_url`."""
        base_url = feed_url.strip().rstrip("/")
        if not base_url.startswith(("http://", "https://")):
            raise FeedIngestionError("feed_url must start with http:// or https://")

        companies_url = f"{base_url}/v1/companies"
        news_url = f"{base_url}/v1/news"

        timeout = httpx.Timeout(self.settings.feed_request_timeout, connect=5.0)
        with httpx.Client(timeout=timeout) as client:
            companies_payload = self._get_json_with_retries(client, companies_url)
            raw_companies = companies_payload.get("companies", [])
            if not isinstance(raw_companies, list):
                raise FeedIngestionError("Feed /v1/companies response missing 'companies' list")

            # Crawl all pages via cursor pagination; track seen cursors to avoid infinite loops.
            collected_articles: list[Any] = []
            cursor: str | None = None
            seen_cursors: set[str] = set()
            max_pages = 500

            for _ in range(max_pages):
                params = {"cursor": cursor} if cursor is not None else None
                page_payload = self._get_json_with_retries(client, news_url, params=params)
                articles = page_payload.get("articles")
                if not isinstance(articles, list):
                    raise FeedIngestionError(f"Feed /v1/news missing 'articles' list (cursor={cursor!r})")
                collected_articles.extend(articles)

                next_cursor = page_payload.get("next_cursor")
                if next_cursor is None or next_cursor == "":
                    break
                next_cursor_str = str(next_cursor)
                if next_cursor_str in seen_cursors:
                    logger.warning("Detected repeating cursor %s; stopping pagination", next_cursor_str)
                    break
                seen_cursors.add(next_cursor_str)
                cursor = next_cursor_str

        # Validate & deduplicate raw articles in-memory by (id, highest version) before DB writes.
        rejected_ids: list[str] = []
        seen_rejected: set[str] = set()
        valid_best_by_id: dict[str, dict[str, Any]] = {}

        for raw in collected_articles:
            valid, bad_id = validate_article_record(raw)
            if valid is None:
                if bad_id and bad_id not in seen_rejected:
                    seen_rejected.add(bad_id)
                    rejected_ids.append(bad_id)
                continue

            art_id = valid["id"]
            prev = valid_best_by_id.get(art_id)
            if prev is None or valid["version"] >= prev["version"]:
                valid_best_by_id[art_id] = valid

        # Commit companies, articles, and rebuilt derived state atomically.
        try:
            self._upsert_companies(db, raw_companies)
            stored_count = 0
            for record in valid_best_by_id.values():
                if self._upsert_article(db, record):
                    stored_count += 1
            db.flush()

            self.processor.rebuild_all_derived_data(db)
            db.commit()
        except Exception:
            db.rollback()
            raise

        total_published = db.query(Article).filter(Article.status == "published").count()
        logger.info(
            "Ingestion complete: %d valid fetched, %d new/updated stored, %d published in DB, %d rejected",
            len(valid_best_by_id),
            stored_count,
            total_published,
            len(rejected_ids),
        )
        return {
            "stored": len(valid_best_by_id),
            "rejected": rejected_ids,
        }
