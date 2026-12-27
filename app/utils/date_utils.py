"""ISO 8601 date validation and comparison helpers."""
from __future__ import annotations

import re
from datetime import datetime, timezone

_ISO_DATETIME_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:\d{2})?)?$"
)


def parse_iso8601(value: object) -> datetime | None:
    """Parse a strict ISO 8601 date or datetime string; return None if invalid.

    Rejects ambiguous locale formats like '05/11/2026' as required by API_CONTRACT.md.
    """
    if not isinstance(value, str):
        return None
    raw = value.strip()
    if not raw or not _ISO_DATETIME_RE.match(raw):
        return None

    candidate = raw.replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(candidate)
    except ValueError:
        return None
    return dt


def to_event_date(iso_str: str) -> str:
    """Extract YYYY-MM-DD from a validated ISO 8601 string."""
    dt = parse_iso8601(iso_str)
    if dt is None:
        raise ValueError(f"Invalid ISO 8601 timestamp: {iso_str!r}")
    return dt.date().isoformat()


def to_sort_timestamp(iso_str: str) -> float:
    """Convert ISO 8601 string to UTC epoch seconds for reliable ordering."""
    dt = parse_iso8601(iso_str)
    if dt is None:
        return 0.0
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).timestamp()


def days_between(iso_a: str, iso_b: str) -> float:
    """Return absolute number of days between two ISO 8601 timestamps."""
    ts_a = to_sort_timestamp(iso_a)
    ts_b = to_sort_timestamp(iso_b)
    return abs(ts_a - ts_b) / 86400.0


def utc_now_iso() -> str:
    """Return current UTC time as ISO 8601 string."""
    return datetime.now(timezone.utc).isoformat()
