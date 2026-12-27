# Market News Assistant

A reliable, testable Python backend that ingests company news from an unreliable cursor-paginated feed, normalizes and understands articles (events, sentiment with exact quotes, deduplication, corrections, rumours, denials, withdrawals, Hinglish, and prompt-injection safety), and answers conversational queries with session context and safe deletion confirmation.

Works **100% deterministically without any API key**. Optional Gemini (`GEMINI_API_KEY`) or OpenAI (`OPENAI_API_KEY`) refinement can be enabled strictly as a validated fallback layer.

---

## Problem Statement

Financial news feeds are messy and unreliable: they rate-limit (`429`), fail transiently (`500`), stall (slow responses), truncate JSON, overlap pages, emit newer article versions, withdraw articles, include HTML/entities, repeat syndicated stories, correct numbers later, report rumours then denials, mention multiple companies with opposite sentiment, mix English and Hinglish, and can contain untrusted prompt injections.

This backend turns that noisy feed into trustworthy, deduplicated company timelines, per-company sentiment with exact verbatim quotes, and a safe conversational API following `API_CONTRACT.md` verbatim.

---

## Key Features

- **Resilient Ingestion (`POST /ingest`)**: Cursor pagination, `X-Api-Key` header, bounded retries with exponential backoff + jitter, `Retry-After` respect for `429`, `500`/timeout/malformed-JSON recovery, loop-safe cursor tracking, strict ISO 8601 and required-field validation, highest-version-wins upsert, idempotent re-ingestion, and complete withdrawal exclusion.
- **Article Understanding Pipeline**: Dynamic company resolution (zero hardcoded sample names), common-word alias false-positive protection (e.g., `"Nimbus clouds"`), multi-company clause slicing, HTML tag stripping & entity decoding, prompt-injection stripping, Hinglish keywords, event extraction (`results`, `recall`, `order_win`, `regulatory`, `layoffs`, `acquisition`, `fire`, `other`), status (`confirmed`, `rumour`, `denied`), and numeric extraction (including correction syntax like `"21,000 units, not 12,000"`).
- **Deduplication & Correction Handling**: Token Jaccard similarity + event type + date window + value checks merge syndicated duplicates into one event with all supporting `article_ids`. Later corrections update the event's value; denials flip `rumour` → `denied`; withdrawn articles never leak into events or sentiment.
- **Company-Specific Sentiment**: Evaluates each company independently inside multi-company articles, supports `positive`, `negative`, `neutral`, `mixed`, and enforces that every returned `quote` is an exact substring of the cleaned article body.
- **Conversational Router (`POST /chat`)**: Supports `timeline`, `sentiment`, `compare`, `delete`, `cancelled`, `clarify`, `refuse`, `out_of_scope`; per-session follow-up memory; ambiguous company clarification with candidate tickers; typo tolerance (Levenshtein edit similarity); Hinglish queries; investment-advice refusal; prompt-injection refusal; and two-step per-session delete confirmation that preserves shared multi-company articles and unrelated companies.
- **Optional LLM Layer**: Uses `GEMINI_API_KEY` or `OPENAI_API_KEY` via `httpx` only when present, wraps untrusted content in delimiters, validates every JSON field and verbatim quote before accepting, and falls back seamlessly to deterministic rules on failure.

---

## Technology Stack

- **Python 3.11+**, **FastAPI**, **Uvicorn**
- **SQLite** + **SQLAlchemy 2.0** (foreign keys enabled, WAL mode, indexed tables)
- **Pydantic v2** for strict API contract schemas
- **HTTPX** for resilient feed and optional LLM requests
- **Pytest** for automated unit, integration, edge-case, and evaluation testing
- **Docker** & **Docker Compose** for single-command startup

---

## Architecture

```text
market-news-assistant/
├── app/
│   ├── main.py                      # FastAPI app, lifespan DB init, exception handler
│   ├── api/
│   │   ├── routes.py                # GET /health, POST /reset
│   │   ├── ingestion.py             # POST /ingest
│   │   ├── companies.py             # GET /companies/{ticker}/timeline, /sentiment
│   │   └── chat.py                  # POST /chat
│   ├── core/
│   │   ├── config.py                # Env-driven Settings (no hardcoded keys)
│   │   ├── database.py              # SQLAlchemy engine, PRAGMAs, session dependency
│   │   └── logging_config.py        # Structured console logging
│   ├── models/
│   │   ├── company.py               # Company (ticker, name, aliases)
│   │   ├── article.py               # Article, CompanyArticle
│   │   ├── event.py                 # Event, EventArticle, Sentiment
│   │   └── session.py               # ChatSession (context + pending_action)
│   ├── schemas/
│   │   ├── article.py               # Ingest & reset schemas
│   │   ├── event.py                 # Timeline & sentiment schemas
│   │   └── chat.py                  # Chat request/response schemas
│   ├── services/
│   │   ├── ingestion_service.py     # Resilient HTTP client, pagination, validation
│   │   ├── article_processor.py     # Orchestrates NLP + transactional DB rebuild
│   │   ├── company_resolver.py      # Dynamic name/alias/ticker/typo resolution
│   │   ├── event_extractor.py       # Clause-scoped event, status, number extraction
│   │   ├── duplicate_detector.py    # Similarity & value-based duplicate clustering
│   │   ├── correction_handler.py    # Correction & rumour->denial merging
│   │   ├── sentiment_analyzer.py    # Per-company sentiment + verbatim quotes
│   │   ├── chat_service.py          # Intents, context, safe delete workflow
│   │   └── llm_service.py           # Optional Gemini/OpenAI JSON fallback
│   └── utils/
│       ├── text_cleaner.py          # HTML parser, entity decoding, injection filter
│       └── date_utils.py            # Strict ISO 8601 validation & date math
├── tests/                           # Pytest suite
├── evaluation/
│   ├── chat_cases.json              # 30 chat test cases
│   ├── article_cases.json           # 12 unseen-company article cases
│   ├── run_eval.py                  # Automated evaluator
│   └── results.json                 # Actual executed evaluation output
├── feed/                            # Provided mock feed (UNMODIFIED)
├── samples/check.py                 # Provided smoke test (UNMODIFIED)
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .env.example
├── run.py
└── NOTES.md
```

**Data flow:**
`POST /ingest` → `IngestionService` (retries + validation + highest-version upsert) → `ArticleProcessor` (clean text → strip injection directives → resolve companies → extract events & sentiment → merge duplicates/corrections/denials → rebuild derived tables atomically).

---

## Setup & Running

### One Command (Docker — Recommended)

```bash
docker compose up --build
```

- News feed runs on `http://localhost:9000`
- Backend API runs on `http://localhost:8000`
- In Docker Compose, call `POST /ingest` with `{"feed_url": "http://feed:9000"}` (or `http://host.docker.internal:9000` if targeting a host-run feed).

### Local Python Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Start the feed and backend in two terminals:

```bash
python feed/server.py
```

```bash
python run.py
```

Verify with the provided contract check:

```bash
python samples/check.py
```

---

## Environment Variables

See `.env.example`:

| Variable | Default | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | *(empty)* | Optional Gemini API key |
| `OPENAI_API_KEY` | *(empty)* | Optional OpenAI API key |
| `LLM_PROVIDER` | `auto` | `auto`, `gemini`, `openai`, or `none` |
| `GEMINI_MODEL` | `gemini-2.0-flash` | Gemini model name when using `GEMINI_API_KEY` |
| `OPENAI_MODEL` | `gpt-4o-mini` | OpenAI model name when using `OPENAI_API_KEY` |
| `LLM_ENHANCE_ALL_ARTICLES` | `true` | When an API key is set, enhance all published articles (`false` = only `other`) |
| `DEFAULT_FEED_API_KEY` | `demo-key` | Sent as `X-Api-Key` header to feed |
| `FEED_REQUEST_TIMEOUT` | `15.0` | HTTP timeout per feed request (seconds) |
| `FEED_MAX_RETRIES` | `4` | Max retry attempts per failing request |
| `DATABASE_URL` | `sqlite:///./market_news.db` | SQLite database path |
| `LOG_LEVEL` | `INFO` | Logging verbosity |

---

## API Documentation

Interactive OpenAPI docs are available at `http://localhost:8000/docs`.

### `POST /reset`
```json
{"status": "ok"}
```

### `POST /ingest`
Request:
```json
{"feed_url": "http://localhost:9000"}
```
Response:
```json
{"stored": 22, "rejected": ["n011", "n017", "n023"]}
```

### `GET /companies/{ticker}/timeline`
```json
{
  "ticker": "KOVM",
  "events": [
    {
      "event_type": "recall",
      "status": "confirmed",
      "value": 21000,
      "date": "2026-11-03",
      "article_ids": ["n003", "n005", "n008"]
    }
  ]
}
```

### `GET /companies/{ticker}/sentiment`
```json
{
  "ticker": "ORLP",
  "articles": [
    {
      "article_id": "n015",
      "sentiment": "positive",
      "quote": "Orlen Pharma won regulatory approval for its new diabetes drug."
    }
  ]
}
```

### `POST /chat`
Request:
```json
{"session_id": "s1", "message": "What happened to Kovrin?"}
```
Response:
```json
{
  "intent": "timeline",
  "tickers": ["KOVM"],
  "reply": "Timeline for Kovrin Motors (KOVM):\n- 2026-11-03: recall — 21,000 units [articles: n003, n005, n008]",
  "article_ids": ["n003", "n005", "n008"],
  "needs_confirmation": false
}
```

---

## Testing & Evaluation

```bash
# Run full unit, integration, edge-case, and evaluation test suite
python -m pytest -v

# Run standalone evaluation script (writes evaluation/results.json)
python evaluation/run_eval.py
```

### Latest Verified Results (Deterministic Mode, No API Key)

- **Pytest suite**: `26/26 passed` (via Docker `python:3.11-slim`, including mocked Gemini & OpenAI integration tests)
- **Chat evaluation** (`evaluation/chat_cases.json`): `29/30 passed`
  - Known failure: `c30` (`"bata na yaar sahyadri ka scene kaisa chal raha hai"`) returned `intent="timeline"` instead of `intent="sentiment"` because colloquial Hinglish phrasing without explicit sentiment keywords falls through to the company-mention timeline default.
- **Article evaluation** (`evaluation/article_cases.json`, 12 unseen fictional companies): `12/12 passed`
- **Live Docker Compose verification** (`feed/server.py` on `:9000` + backend on `:8000`):
  - `POST /ingest` completed in `11.3s`, returning `{"stored": 22, "rejected": ["n011", "n017", "n023"]}` (recovered from `429`, `500`, `8s` delay, and truncated JSON on page 3)
  - Repeated `POST /ingest` was idempotent (`stored: 22`, zero duplicates)
  - All 6 companies (`ZENF`, `ZENC`, `KOVM`, `NIMG`, `ORLP`, `SAHT`), `samples/check.py` chat prompts, withdrawal exclusion (`n010`), weather false-positive exclusion (`n013`), prompt-injection defense (`n019`), and shared-article deletion (`SAHT` deleted while `ORLP` kept `n015`) verified live.

---

## Limitations & Future Improvements

- **Known Limitations**:
  - Very colloquial free-form Hinglish without standard keywords (e.g., `"bata na yaar sahyadri ka scene kaisa chal raha hai"`) can fall back to `clarify` in deterministic mode without an LLM.
  - Full-table rebuild of derived events/sentiments works great for hundreds/low thousands of articles, but should switch to incremental per-company rebuilds at larger scale (detailed in `NOTES.md`).
  - Rule-based duplicate detection relies on lexical Jaccard similarity rather than semantic embeddings, so complete paraphrases with almost zero shared words could stay separate.
- **Future Improvements**:
  - Incremental per-company event rebuilding and SQLite FTS5 / pgvector indexing.
  - Optional GDELT DOC 2.0 adapter for real-world news ingestion.
  - Dedicated Hindi/Hinglish sentiment classifier or small local transformer model.
  - Async job queue (`Celery`/`RQ`) for very large feed backfills.
