"""Application configuration loaded from environment variables."""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    """Immutable application settings. Never hardcode secrets here."""

    database_url: str = os.getenv("DATABASE_URL", "sqlite:///./market_news.db")
    default_feed_api_key: str = os.getenv("DEFAULT_FEED_API_KEY", "demo-key")
    feed_request_timeout: float = float(os.getenv("FEED_REQUEST_TIMEOUT", "15.0"))
    feed_max_retries: int = int(os.getenv("FEED_MAX_RETRIES", "4"))
    feed_base_backoff: float = float(os.getenv("FEED_BASE_BACKOFF", "0.5"))
    feed_max_backoff: float = float(os.getenv("FEED_MAX_BACKOFF", "6.0"))

    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "").strip()
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "").strip()
    llm_provider: str = os.getenv("LLM_PROVIDER", "auto").strip().lower()
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-2.0-flash").strip()
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()
    llm_timeout: float = float(os.getenv("LLM_TIMEOUT", "10.0"))
    llm_enhance_all_articles: bool = os.getenv("LLM_ENHANCE_ALL_ARTICLES", "true").strip().lower() in {
        "1", "true", "yes", "on"
    }

    app_host: str = os.getenv("APP_HOST", "0.0.0.0")
    app_port: int = int(os.getenv("APP_PORT", "8000"))
    log_level: str = os.getenv("LOG_LEVEL", "INFO").upper()

    @property
    def active_llm_provider(self) -> str | None:
        """Return the active LLM provider if configured with a key, else None."""
        if self.llm_provider == "none":
            return None
        if self.llm_provider == "gemini":
            return "gemini" if self.gemini_api_key else None
        if self.llm_provider == "openai":
            return "openai" if self.openai_api_key else None
        # Auto mode prefers Gemini if key is set, then OpenAI.
        if self.gemini_api_key:
            return "gemini"
        if self.openai_api_key:
            return "openai"
        return None


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
