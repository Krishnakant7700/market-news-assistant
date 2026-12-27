"""Tests for event extraction, deduplication, corrections, rumours, denials, and withdrawals."""
from __future__ import annotations

from tests.conftest import load_data_into_db


def test_kovrin_recall_dedup_and_correction(client, db_session, sample_feed_data):
    load_data_into_db(db_session, sample_feed_data)
    res = client.get("/companies/KOVM/timeline").json()
    assert res["ticker"] == "KOVM"
    recalls = [e for e in res["events"] if e["event_type"] == "recall"]
    assert len(recalls) == 1
    assert recalls[0]["status"] == "confirmed"
    assert recalls[0]["value"] == 21000
    assert recalls[0]["article_ids"] == ["n003", "n005", "n008"]


def test_nimbus_acquisition_rumour_denied_and_revised_deal(client, db_session, sample_feed_data):
    load_data_into_db(db_session, sample_feed_data)
    res = client.get("/companies/NIMG/timeline").json()

    orders = [e for e in res["events"] if e["event_type"] == "order_win"]
    assert len(orders) == 1
    assert orders[0]["value"] == 165  # v2 wins over v1 (140)

    acqs = [e for e in res["events"] if e["event_type"] == "acquisition"]
    assert len(acqs) == 1
    assert acqs[0]["status"] == "denied"
    assert acqs[0]["article_ids"] == ["n009", "n014"]

    results = [e for e in res["events"] if e["event_type"] == "results"]
    assert len(results) == 1
    assert results[0]["value"] == 482  # Extracted from HTML table!

    # Weather article n013 ("Nimbus clouds") must NEVER attach to NIMG.
    all_ids = {aid for e in res["events"] for aid in e["article_ids"]}
    assert "n013" not in all_ids


def test_zentara_foods_dedup_and_distinct_events(client, db_session, sample_feed_data):
    load_data_into_db(db_session, sample_feed_data)
    res = client.get("/companies/ZENF/timeline").json()
    events = res["events"]

    # n001 and n004 merge into one 120 crore results event; n022 is a separate later results event.
    results_events = [e for e in events if e["event_type"] == "results"]
    assert any(e["value"] == 120 and e["article_ids"] == ["n001", "n004"] for e in results_events)

    assert any(e["event_type"] == "fire" and e["article_ids"] == ["n016"] for e in events)
    assert any(e["event_type"] == "regulatory" and e["article_ids"] == ["n019"] for e in events)

    # ZENC regulatory probe (n002) must NOT bleed into ZENF.
    all_ids = {aid for e in events for aid in e["article_ids"]}
    assert "n002" not in all_ids


def test_withdrawn_article_excluded_from_timeline_and_sentiment(client, db_session, sample_feed_data):
    load_data_into_db(db_session, sample_feed_data)
    tl = client.get("/companies/SAHT/timeline").json()
    st = client.get("/companies/SAHT/sentiment").json()

    tl_ids = {aid for e in tl["events"] for aid in e["article_ids"]}
    st_ids = {a["article_id"] for a in st["articles"]}
    assert "n010" not in tl_ids
    assert "n010" not in st_ids
    assert any(e["event_type"] == "layoffs" and e["value"] == 400 for e in tl["events"])
