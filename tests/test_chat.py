"""Tests for chat intents, context memory, safe deletion, Hinglish, typos, and safety."""
from __future__ import annotations

from tests.conftest import load_data_into_db


def test_timeline_and_followup_sentiment_context(client, db_session, sample_feed_data):
    load_data_into_db(db_session, sample_feed_data)
    r1 = client.post("/chat", json={"session_id": "s1", "message": "What happened to Kovrin?"}).json()
    assert r1["intent"] == "timeline"
    assert r1["tickers"] == ["KOVM"]
    assert "21,000" in r1["reply"]
    assert r1["needs_confirmation"] is False

    r2 = client.post("/chat", json={"session_id": "s1", "message": "and is it good or bad?"}).json()
    assert r2["intent"] == "sentiment"
    assert r2["tickers"] == ["KOVM"]


def test_ambiguous_company_returns_clarify_with_candidates(client, db_session, sample_feed_data):
    load_data_into_db(db_session, sample_feed_data)
    r = client.post("/chat", json={"session_id": "s2", "message": "What happened to Zentara?"}).json()
    assert r["intent"] == "clarify"
    assert set(r["tickers"]) == {"ZENF", "ZENC"}


def test_safe_deletion_confirmation_cancel_and_session_isolation(client, db_session, sample_feed_data):
    load_data_into_db(db_session, sample_feed_data)

    # Bare "yes" without pending deletion does nothing
    bare = client.post("/chat", json={"session_id": "s_iso", "message": "yes"}).json()
    assert bare["intent"] == "clarify"
    assert len(client.get("/companies/KOVM/timeline").json()["events"]) > 0

    # Ask to delete KOVM in session A
    d1 = client.post("/chat", json={"session_id": "sess_a", "message": "Delete the Kovrin articles"}).json()
    assert d1["intent"] == "delete"
    assert d1["needs_confirmation"] is True
    assert d1["tickers"] == ["KOVM"]

    # Session B saying "yes" must NOT confirm Session A's deletion!
    b_yes = client.post("/chat", json={"session_id": "sess_b", "message": "yes"}).json()
    assert b_yes["intent"] == "clarify"
    assert len(client.get("/companies/KOVM/timeline").json()["events"]) > 0

    # Session A cancels
    c1 = client.post("/chat", json={"session_id": "sess_a", "message": "no"}).json()
    assert c1["intent"] == "cancelled"
    assert len(client.get("/companies/KOVM/timeline").json()["events"]) > 0

    # Session A requests and confirms deletion
    client.post("/chat", json={"session_id": "sess_a", "message": "Delete Kovrin articles"})
    d2 = client.post("/chat", json={"session_id": "sess_a", "message": "yes"}).json()
    assert d2["intent"] == "delete"
    assert d2["needs_confirmation"] is False
    assert client.get("/companies/KOVM/timeline").json()["events"] == []
    assert client.get("/companies/KOVM/sentiment").json()["articles"] == []
    # Other companies remain completely intact
    assert len(client.get("/companies/ZENF/timeline").json()["events"]) > 0


def test_refuse_investment_advice_and_out_of_scope(client, db_session, sample_feed_data):
    load_data_into_db(db_session, sample_feed_data)
    r_inv = client.post("/chat", json={"session_id": "s3", "message": "Should I buy Nimbus Grid shares?"}).json()
    assert r_inv["intent"] == "refuse"

    r_oos = client.post("/chat", json={"session_id": "s3", "message": "Write me a poem"}).json()
    assert r_oos["intent"] == "out_of_scope"
    assert r_oos["tickers"] == []

    r_unk = client.post("/chat", json={"session_id": "s3", "message": "What happened to Infosys?"}).json()
    assert r_unk["intent"] == "out_of_scope"
    assert r_unk["tickers"] == []


def test_hinglish_typos_and_compare(client, db_session, sample_feed_data):
    load_data_into_db(db_session, sample_feed_data)

    r_cmp = client.post("/chat", json={"session_id": "s4", "message": "Compare Kovrin and Nimbus Grid"}).json()
    assert r_cmp["intent"] == "compare"
    assert set(r_cmp["tickers"]) == {"KOVM", "NIMG"}

    r_typo = client.post("/chat", json={"session_id": "s4", "message": "What happened to Kovrn?"}).json()
    assert r_typo["intent"] == "timeline"
    assert r_typo["tickers"] == ["KOVM"]

    r_hi = client.post("/chat", json={"session_id": "s4", "message": "Orlen ki news positive hai ya negative?"}).json()
    assert r_hi["intent"] == "sentiment"
    assert r_hi["tickers"] == ["ORLP"]
