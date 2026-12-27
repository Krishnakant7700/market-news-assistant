"""FastAPI application entrypoint."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.api.chat import router as chat_router
from app.api.companies import router as companies_router
from app.api.ingestion import router as ingestion_router
from app.api.routes import router as system_router
from app.core.config import get_settings
from app.core.database import init_db
from app.core.logging_config import configure_logging

settings = get_settings()
configure_logging(settings.log_level)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize database schema on startup."""
    init_db()
    mode = settings.active_llm_provider or "deterministic"
    logger.info("Market News Assistant started (mode=%s)", mode)
    yield


app = FastAPI(
    title="Market News Assistant API",
    description="Reliable market news ingestion, understanding, deduplication, and conversational assistant.",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(system_router)
app.include_router(ingestion_router)
app.include_router(companies_router)
app.include_router(chat_router)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Catch unexpected errors without leaking stack traces or secrets."""
    logger.exception("Unhandled error on %s %s: %s", request.method, request.url.path, type(exc).__name__)
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error"},
    )
