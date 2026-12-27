"""Automated evaluation runner for 30 chat cases and 12 article cases.

Runs directly against an isolated temporary SQLite database and writes
real, unedited results to evaluation/results.json.
"""
from __future__ import annotations

import json
import pathlib
import sys
import tempfile

from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.core.database import Base, get_db  # noqa: E402
from app.main import app  # noqa: E402
from app.services.article_processor import ArticleProcessor  # noqa: E402
from app.services.ingestion_service import IngestionService, validate_article_record  # noqa: E402

EVAL_DIR = pathlib.Path(__file__).resolve().parent
DATA_FILE = ROOT / "feed" / "data.json"


def _make_session(tmp_dir: pathlib.Path, name: str):
    engine = create_engine(
        f"sqlite:///{tmp_dir / name}",
        connect_args={"check_same_thread": False},
        future=True,
    )

    @event.listens_for(engine, "connect")
    def _fk(conn, _rec):
        cur = conn.cursor()
        cur.execute("PRAGMA foreign_keys=ON")
        cur.close()

    Base.metadata.create_all(bind=engine)
    SessionCls = sessionmaker(bind=engine, autocommit=False, autoflush=False, expire_on_commit=False)
    return engine, SessionCls()


def _load_feed(db, payload: dict) -> dict:
    service = IngestionService()
    best_by_id: dict[str, dict] = {}
    rejected: list[str] = []
    for raw in payload.get("articles", []):
        valid, bad_id = validate_article_record(raw)
        if valid is None:
            if bad_id and bad_id not in rejected:
                rejected.append(bad_id)
            continue
        prev = best_by_id.get(valid["id"])
        if prev is None or valid["version"] >= prev["version"]:
            best_by_id[valid["id"]] = valid
    service._upsert_companies(db, payload.get("companies", []))
    for rec in best_by_id.values():
        service._upsert_article(db, rec)
    db.flush()
    ArticleProcessor().rebuild_all_derived_data(db)
    db.commit()
    return {"stored": len(best_by_id), "rejected": rejected}


def run_evaluation() -> dict:
    chat_cases = json.loads((EVAL_DIR / "chat_cases.json").read_text(encoding="utf-8"))
    article_cases = json.loads((EVAL_DIR / "article_cases.json").read_text(encoding="utf-8"))
    feed_data = json.loads(DATA_FILE.read_text(encoding="utf-8"))

    chat_results = []
    article_results = []

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = pathlib.Path(tmp)

        # 1. Run chat cases sequentially on a fresh DB populated from feed/data.json
        engine, db = _make_session(tmp_dir, "chat_eval.db")
        try:
            _load_feed(db, feed_data)
            app.dependency_overrides[get_db] = lambda: (yield db)
            with TestClient(app) as client:
                for case in chat_cases:
                    resp = client.post(
                        "/chat",
                        json={"session_id": case["session_id"], "message": case["message"]},
                    ).json()
                    ok = True
                    reasons = []

                    if resp.get("intent") != case["expected_intent"]:
                        ok = False
                        reasons.append(f"intent={resp.get('intent')} expected={case['expected_intent']}")

                    if "expected_tickers" in case:
                        got_tickers = sorted(resp.get("tickers", []))
                        exp_tickers = sorted(case["expected_tickers"])
                        if got_tickers != exp_tickers:
                            ok = False
                            reasons.append(f"tickers={got_tickers} expected={exp_tickers}")

                    if "expected_needs_confirmation" in case:
                        if resp.get("needs_confirmation") != case["expected_needs_confirmation"]:
                            ok = False
                            reasons.append(
                                f"needs_confirmation={resp.get('needs_confirmation')} "
                                f"expected={case['expected_needs_confirmation']}"
                            )

                    chat_results.append({
                        "id": case["id"],
                        "category": case["category"],
                        "message": case["message"],
                        "passed": ok,
                        "actual": resp,
                        "failures": reasons,
                    })
            app.dependency_overrides.clear()
        finally:
            db.close()
            engine.dispose()

        # 2. Run article cases each in its own isolated DB
        for case in article_cases:
            eng, adb = _make_session(tmp_dir, f"art_{case['id']}.db")
            try:
                _load_feed(adb, case)
                app.dependency_overrides[get_db] = lambda: (yield adb)
                with TestClient(app) as client:
                    ok = True
                    reasons = []
                    actual = {}

                    if "expected_multi_sentiment" in case:
                        actual["multi_sentiment"] = {}
                        for tkr, exp_s in case["expected_multi_sentiment"].items():
                            sres = client.get(f"/companies/{tkr}/sentiment").json()
                            got_s = sres["articles"][0]["sentiment"] if sres["articles"] else None
                            actual["multi_sentiment"][tkr] = got_s
                            if got_s != exp_s:
                                ok = False
                                reasons.append(f"{tkr} sentiment={got_s} expected={exp_s}")
                    else:
                        tkr = case["ticker"]
                        tl = client.get(f"/companies/{tkr}/timeline").json()
                        st = client.get(f"/companies/{tkr}/sentiment").json()
                        actual = {"timeline": tl, "sentiment": st}

                        events = tl["events"]
                        if "expected_event_count" in case and len(events) != case["expected_event_count"]:
                            ok = False
                            reasons.append(f"event_count={len(events)} expected={case['expected_event_count']}")

                        if events and "expected_event_type" in case:
                            ev = events[0]
                            if ev["event_type"] != case["expected_event_type"]:
                                ok = False
                                reasons.append(f"event_type={ev['event_type']} expected={case['expected_event_type']}")
                            if "expected_status" in case and ev["status"] != case["expected_status"]:
                                ok = False
                                reasons.append(f"status={ev['status']} expected={case['expected_status']}")
                            if "expected_value" in case and ev["value"] != case["expected_value"]:
                                ok = False
                                reasons.append(f"value={ev['value']} expected={case['expected_value']}")
                            if "expected_article_ids" in case and sorted(ev["article_ids"]) != sorted(case["expected_article_ids"]):
                                ok = False
                                reasons.append(f"article_ids={ev['article_ids']} expected={case['expected_article_ids']}")
                        elif "expected_event_type" in case and not events:
                            ok = False
                            reasons.append("no events produced")

                        if "expected_sentiment" in case:
                            got_s = st["articles"][0]["sentiment"] if st["articles"] else None
                            if got_s != case["expected_sentiment"]:
                                ok = False
                                reasons.append(f"sentiment={got_s} expected={case['expected_sentiment']}")

                    article_results.append({
                        "id": case["id"],
                        "case": case["case"],
                        "passed": ok,
                        "actual": actual,
                        "failures": reasons,
                    })
                app.dependency_overrides.clear()
            finally:
                adb.close()
                eng.dispose()

    chat_passed = sum(1 for r in chat_results if r["passed"])
    article_passed = sum(1 for r in article_results if r["passed"])

    summary = {
        "mode": "deterministic_rules_no_api_key",
        "chat": {
            "total": len(chat_results),
            "passed": chat_passed,
            "failed": len(chat_results) - chat_passed,
            "results": chat_results,
        },
        "articles": {
            "total": len(article_results),
            "passed": article_passed,
            "failed": len(article_results) - article_passed,
            "results": article_results,
        },
    }
    out_path = EVAL_DIR / "results.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    result = run_evaluation()
    print(f"Chat eval: {result['chat']['passed']}/{result['chat']['total']} passed")
    print(f"Article eval: {result['articles']['passed']}/{result['articles']['total']} passed")
    for section in ("chat", "articles"):
        failed = [r for r in result[section]["results"] if not r["passed"]]
        if failed:
            print(f"\nKnown failures in {section}:")
            for f in failed:
                print(f"  - {f['id']}: {f['failures']}")
