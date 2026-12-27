"""Tests for optional Gemini and OpenAI integration, validation, and deterministic fallback."""
from __future__ import annotations

import json

import httpx

from app.core.config import Settings
from app.services.article_processor import ArticleProcessor
from app.services.chat_service import ChatService
from app.services.llm_service import LLMService
from tests.conftest import load_data_into_db


def test_gemini_article_refinement_and_code_fence_parsing(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        assert "generativelanguage.googleapis.com" in str(request.url)
        assert request.url.params.get("key") == "test-gemini-key"
        return httpx.Response(200, json={
            "candidates": [{
                "content": {
                    "parts": [{
                        "text": '```json\n{"event_type": "order_win", "status": "confirmed", "value": 95, "sentiment": "positive", "quote": "won a 95 crore railway contract."}\n```'
                    }]
                }
            }]
        })

    transport = httpx.MockTransport(handler)
    orig = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda *a, **kw: orig(*a, transport=transport, **kw))

    cfg = Settings(gemini_api_key="test-gemini-key", openai_api_key="", llm_provider="gemini")
    svc = LLMService(settings=cfg)
    assert svc.enabled is True

    res = svc.refine_article_analysis(
        "Demo Rail",
        "DMRL",
        "Demo Rail update",
        "Demo Rail won a 95 crore railway contract.",
    )
    assert res == {
        "event_type": "order_win",
        "status": "confirmed",
        "value": 95,
        "sentiment": "positive",
        "quote": "won a 95 crore railway contract.",
    }


def test_openai_chat_intent_and_hallucinated_quote_rejected(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        assert "api.openai.com" in str(request.url)
        assert request.headers.get("Authorization") == "Bearer test-openai-key"
        payload = json.loads(request.content.decode())
        sys_msg = payload["messages"][0]["content"]
        if "Classify the user" in sys_msg:
            return httpx.Response(200, json={
                "choices": [{"message": {"content": '{"intent": "sentiment"}'}}]
            })
        # Deliberately return a quote NOT present in clean_body -> must be rejected!
        return httpx.Response(200, json={
            "choices": [{"message": {"content": '{"event_type": "results", "status": "confirmed", "value": 100, "sentiment": "positive", "quote": "fabricated quote not in body"}'}}]
        })

    transport = httpx.MockTransport(handler)
    orig = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda *a, **kw: orig(*a, transport=transport, **kw))

    cfg = Settings(gemini_api_key="", openai_api_key="test-openai-key", llm_provider="openai")
    svc = LLMService(settings=cfg)

    assert svc.classify_chat_intent("scene kaisa hai", ["SAHT"]) == "sentiment"
    assert svc.refine_article_analysis("X", "XXXX", "H", "Actual article body text.") is None


def test_llm_failure_falls_back_gracefully(monkeypatch, db_session, sample_feed_data):
    def failing_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": "upstream unavailable"})

    transport = httpx.MockTransport(failing_handler)
    orig = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda *a, **kw: orig(*a, transport=transport, **kw))

    cfg = Settings(gemini_api_key="test-key", llm_provider="gemini", llm_enhance_all_articles=True)
    llm = LLMService(settings=cfg)
    load_data_into_db(db_session, sample_feed_data)
    stats = ArticleProcessor(llm_service=llm).rebuild_all_derived_data(db_session)
    assert stats["events"] > 0
    assert stats["sentiments"] > 0


def test_colloquial_hinglish_c30_uses_llm_when_enabled(monkeypatch, db_session, sample_feed_data):
    load_data_into_db(db_session, sample_feed_data)

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={
            "candidates": [{"content": {"parts": [{"text": '{"intent": "sentiment"}'}]}}]
        })

    transport = httpx.MockTransport(handler)
    orig = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda *a, **kw: orig(*a, transport=transport, **kw))

    cfg = Settings(gemini_api_key="test-gemini-key", llm_provider="gemini")
    chat = ChatService(llm_service=LLMService(settings=cfg))
    resp = chat.handle_message(
        db_session,
        "hinglish_llm",
        "bata na yaar sahyadri ka scene kaisa chal raha hai",
    )
    assert resp["intent"] == "sentiment"
    assert resp["tickers"] == ["SAHT"]
