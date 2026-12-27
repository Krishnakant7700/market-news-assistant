"""Shared pytest fixtures using an isolated temporary SQLite database."""
from __future__ import annotations

import json
import pathlib

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from app.core.database import Base, get_db
from app.main import app
from app.services.article_processor import ArticleProcessor
from app.services.ingestion_service import IngestionService

DATA_PATH = pathlib.Path(__file__).resolve().parent.parent / "feed" / "data.json"


@pytest.fixture()
def sample_feed_data() -> dict:
    return json.loads(DATA_PATH.read_text(encoding="utf-8"))


@pytest.fixture()
def db_session(tmp_path):
    db_file = tmp_path / "test_market_news.db"
    engine = create_engine(
        f"sqlite:///{db_file}",
        connect_args={"check_same_thread": False},
        future=True,
    )

    @event.listens_for(engine, "connect")
    def _fk(conn, _rec):
        cur = conn.cursor()
        cur.execute("PRAGMA foreign_keys=ON")
        cur.close()

    Base.metadata.create_all(bind=engine)
    TestingSession = sessionmaker(bind=engine, autocommit=False, autoflush=False, expire_on_commit=False)
    session = TestingSession()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


@pytest.fixture()
def client(db_session):
    def _override_get_db():
        yield db_session

    app.dependency_overrides[get_db] = _override_get_db
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


def load_data_into_db(db_session, data: dict) -> dict:
    """Helper that validates, stores, and processes a feed dictionary directly."""
    from app.services.ingestion_service import validate_article_record

    service = IngestionService()
    rejected: list[str] = []
    best_by_id: dict[str, dict] = {}
    for raw in data.get("articles", []):
        valid, bad_id = validate_article_record(raw)
        if valid is None:
            if bad_id and bad_id not in rejected:
                rejected.append(bad_id)
            continue
        prev = best_by_id.get(valid["id"])
        if prev is None or valid["version"] >= prev["version"]:
            best_by_id[valid["id"]] = valid

    service._upsert_companies(db_session, data.get("companies", []))
    for rec in best_by_id.values():
        service._upsert_article(db_session, rec)
    db_session.flush()
    ArticleProcessor().rebuild_all_derived_data(db_session)
    db_session.commit()
    return {"stored": len(best_by_id), "rejected": rejected}
