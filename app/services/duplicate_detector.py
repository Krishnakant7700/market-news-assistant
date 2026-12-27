"""Duplicate detection logic for merging repeated news stories per company."""
from __future__ import annotations

from dataclasses import dataclass, field

from app.services.event_extractor import ExtractedEvent
from app.utils.date_utils import days_between
from app.utils.text_cleaner import content_tokens, jaccard_similarity


@dataclass
class EventCluster:
    """In-memory cluster representing one real-world event backed by 1+ articles."""

    company_id: int
    ticker: str
    event_type: str
    status: str
    value: int | float | None
    unit: str | None
    event_date: str
    latest_published_at: str
    summary: str
    evidence: str
    tokens: set[str] = field(default_factory=set)
    known_values: set[float] = field(default_factory=set)
    article_ids: list[str] = field(default_factory=list)


def is_duplicate_event(candidate: ExtractedEvent, cluster: EventCluster) -> bool:
    """Return True if `candidate` reports the same real-world event as `cluster`."""
    if candidate.company_id != cluster.company_id:
        return False
    if candidate.event_type != cluster.event_type:
        return False

    gap_days = days_between(candidate.published_at, cluster.latest_published_at)
    cand_tokens = content_tokens(candidate.summary_text)
    sim = jaccard_similarity(cand_tokens, cluster.tokens)

    # Strong textual similarity within a week (syndicated wire copies).
    if gap_days <= 7.0 and sim >= 0.40:
        return True

    # For specific non-'other' events, same type + same numeric value within 5 days
    # (e.g. two rewritten articles about the same 120 crore profit or 12,000 recall).
    if (
        candidate.event_type != "other"
        and gap_days <= 5.0
        and candidate.value is not None
        and float(candidate.value) in cluster.known_values
        and sim >= 0.15
    ):
        return True

    # Headline containment for tightly rewritten syndicated copies within 3 days.
    if gap_days <= 3.0 and candidate.event_type != "other":
        overlap = len(cand_tokens & cluster.tokens)
        min_len = min(len(cand_tokens), len(cluster.tokens))
        if min_len >= 4 and overlap / min_len >= 0.65:
            return True

    return False
