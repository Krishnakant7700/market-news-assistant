"""Tests for ingestion validation, versioning, pagination, retries, and idempotency."""
from __future__ import annotations

import httpx

from app.core.config import Settings
from app.models.article import Article
from app.services.ingestion_service import IngestionService, validate_article_record
from tests.conftest import load_data_into_db


def test_validate_article_rejects_invalid_records():
    assert validate_article_record({"id": "x1", "headline": "", "body": "ok", "published_at": "2026-11-01T00:00:00Z"}) == (None, "x1")
    assert validate_article_record({"id": "x2", "headline": "ok", "published_at": "2026-11-01T00:00:00Z"}) == (None, "x2")
    assert validate_article_record({"id": "x3", "headline": "ok", "body": "ok", "published_at": "05/11/2026"}) == (None, "x3")
    assert validate_article_record({"headline": "no id", "body": "ok", "published_at": "2026-11-01T00:00:00Z"}) == (None, None)


def test_validate_article_cleans_html_and_entities():
    valid, bad = validate_article_record({
        "id": "h1",
        "version": 1,
        "status": "published",
        "headline": "<b>Results</b> &amp; Outlook",
        "body": "<p>Revenue steady &amp; healthy.</p><table><tr><td>Q3</td><td>482</td></tr></table>",
        "source": "Wire",
        "published_at": "2026-11-07T09:30:00+05:30",
    })
    assert bad is None
    assert valid is not None
    assert valid["clean_headline"] == "Results & Outlook"
    assert "&amp;" not in valid["clean_body"]
    assert "steady & healthy" in valid["clean_body"]
    assert "482" in valid["clean_body"]


def test_highest_version_wins_and_withdrawn_stored(db_session, sample_feed_data):
    result = load_data_into_db(db_session, sample_feed_data)
    assert set(result["rejected"]) == {"n011", "n017", "n023"}

    n006 = db_session.get(Article, "n006")
    assert n006 is not None
    assert n006.version == 2
    assert "165" in n006.clean_body

    n010 = db_session.get(Article, "n010")
    assert n010 is not None
    assert n010.version == 2
    assert n010.status == "withdrawn"


def test_older_version_does_not_overwrite_newer_version(db_session):
    data_v2 = {
        "companies": [{"ticker": "ALPH", "name": "Alpha Corp", "aliases": ["Alpha"]}],
        "articles": [{
            "id": "a1", "version": 2, "status": "withdrawn",
            "headline": "Withdrawn", "body": "Withdrawn body.", "source": "Wire",
            "published_at": "2026-11-05T10:00:00Z",
        }],
    }
    data_v1 = {
        "companies": [{"ticker": "ALPH", "name": "Alpha Corp", "aliases": ["Alpha"]}],
        "articles": [{
            "id": "a1", "version": 1, "status": "published",
            "headline": "Alpha Corp wins order", "body": "Alpha Corp won an order worth 50 crore.", "source": "Wire",
            "published_at": "2026-11-05T10:00:00Z",
        }],
    }
    load_data_into_db(db_session, data_v2)
    load_data_into_db(db_session, data_v1)

    stored = db_session.get(Article, "a1")
    assert stored.version == 2
    assert stored.status == "withdrawn"


def test_repeated_ingestion_is_idempotent(db_session, sample_feed_data):
    load_data_into_db(db_session, sample_feed_data)
    count_first = db_session.query(Article).count()
    load_data_into_db(db_session, sample_feed_data)
    count_second = db_session.query(Article).count()
    assert count_first == count_second


def test_retry_handles_429_500_and_malformed_json(monkeypatch, db_session):
    calls = {"companies": 0, "news_0": 0, "news_1": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("X-Api-Key") == "demo-key"
        if request.url.path == "/v1/companies":
            calls["companies"] += 1
            if calls["companies"] == 1:
                return httpx.Response(429, headers={"Retry-After": "0.05"}, json={"error": "rate limit"})
            return httpx.Response(200, json={"companies": [{"ticker": "ACME", "name": "Acme Grid", "aliases": []}]})
        cursor = request.url.params.get("cursor")
        if cursor is None:
            calls["news_0"] += 1
            if calls["news_0"] == 1:
                return httpx.Response(500, json={"error": "boom"})
            return httpx.Response(200, json={
                "articles": [{"id": "m1", "version": 1, "status": "published", "headline": "Acme Grid order", "body": "Acme Grid won an order worth 80 crore.", "source": "Wire", "published_at": "2026-11-01T10:00:00Z"}],
                "next_cursor": "1",
            })
        if cursor == "1":
            calls["news_1"] += 1
            if calls["news_1"] == 1:
                return httpx.Response(200, content=b'{"articles": [{"id": "broken')
            return httpx.Response(200, json={
                "articles": [
                    {"id": "m1", "version": 1, "status": "published", "headline": "Acme Grid order", "body": "Acme Grid won an order worth 80 crore.", "source": "Wire", "published_at": "2026-11-01T10:00:00Z"},
                    {"id": "bad1", "version": 1, "status": "published", "headline": "", "body": "missing headline", "source": "Wire", "published_at": "2026-11-01T10:00:00Z"},
                ],
                "next_cursor": None,
            })
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    original_client = httpx.Client

    def mock_client(*args, **kwargs):
        kwargs["transport"] = transport
        return original_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "Client", mock_client)
    cfg = Settings(feed_base_backoff=0.01, feed_max_backoff=0.1, feed_max_retries=3)
    result = IngestionService(settings=cfg).ingest(db_session, "http://mock-feed")
    assert result["stored"] == 1
    assert result["rejected"] == ["bad1"]
    assert calls == {"companies": 2, "news_0": 2, "news_1": 2}
