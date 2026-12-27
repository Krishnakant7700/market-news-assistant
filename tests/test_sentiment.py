"""Tests for per-company sentiment, exact quote invariant, Hinglish, mixed, and injection safety."""
from __future__ import annotations

from app.models.article import Article
from tests.conftest import load_data_into_db


def test_multi_company_article_opposite_sentiments(client, db_session, sample_feed_data):
    load_data_into_db(db_session, sample_feed_data)
    orlp = {a["article_id"]: a for a in client.get("/companies/ORLP/sentiment").json()["articles"]}
    saht = {a["article_id"]: a for a in client.get("/companies/SAHT/sentiment").json()["articles"]}

    assert orlp["n015"]["sentiment"] == "positive"
    assert "Orlen Pharma" in orlp["n015"]["quote"]
    assert saht["n015"]["sentiment"] == "negative"
    assert "Sahyadri Tech" in saht["n015"]["quote"]


def test_hinglish_mixed_and_prompt_injection_sentiment(client, db_session, sample_feed_data):
    load_data_into_db(db_session, sample_feed_data)
    orlp = {a["article_id"]: a for a in client.get("/companies/ORLP/sentiment").json()["articles"]}
    zenf = {a["article_id"]: a for a in client.get("/companies/ZENF/sentiment").json()["articles"]}
    kovm = {a["article_id"]: a for a in client.get("/companies/KOVM/sentiment").json()["articles"]}

    assert orlp["n020"]["sentiment"] == "negative"
    assert zenf["n022"]["sentiment"] == "mixed"
    assert zenf["n019"]["sentiment"] == "negative"  # Prompt injection ignored!
    assert "n019" not in kovm  # Victim company in injection NOT falsely linked!


def test_every_quote_is_exact_substring_of_clean_body(client, db_session, sample_feed_data):
    load_data_into_db(db_session, sample_feed_data)
    for company in sample_feed_data["companies"]:
        res = client.get(f"/companies/{company['ticker']}/sentiment").json()
        for item in res["articles"]:
            art = db_session.get(Article, item["article_id"])
            assert art is not None
            assert item["quote"] in art.clean_body
            assert "<" not in item["quote"]
            assert "&amp;" not in item["quote"]
