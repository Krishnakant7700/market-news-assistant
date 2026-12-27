"""Merging, correction handling, and rumour-to-denial transitions for event clusters."""
from __future__ import annotations

from app.services.duplicate_detector import EventCluster, is_duplicate_event
from app.services.event_extractor import ExtractedEvent
from app.utils.date_utils import days_between
from app.utils.text_cleaner import content_tokens, jaccard_similarity


def _matches_correction_target(candidate: ExtractedEvent, cluster: EventCluster) -> bool:
    """Check if a correction article updates an existing event cluster."""
    if not candidate.is_correction:
        return False
    if candidate.company_id != cluster.company_id:
        return False
    if candidate.event_type != cluster.event_type:
        return False
    if days_between(candidate.published_at, cluster.latest_published_at) > 30.0:
        return False

    # Strongest signal: explicitly cites the old value ("21,000 units, not 12,000").
    if (
        candidate.corrected_from_value is not None
        and float(candidate.corrected_from_value) in cluster.known_values
    ):
        return True

    cand_tokens = content_tokens(candidate.summary_text)
    return jaccard_similarity(cand_tokens, cluster.tokens) >= 0.12 or candidate.event_type != "other"


def _matches_denial_target(candidate: ExtractedEvent, cluster: EventCluster) -> bool:
    """Check if a denial article refutes an earlier rumour/report for the same event."""
    if candidate.status != "denied":
        return False
    if candidate.company_id != cluster.company_id:
        return False
    if candidate.event_type != cluster.event_type:
        return False
    if days_between(candidate.published_at, cluster.latest_published_at) > 30.0:
        return False

    # Prior rumour of same event type (e.g. acquisition rumour -> acquisition denial).
    if cluster.status == "rumour":
        return True

    cand_tokens = content_tokens(candidate.summary_text)
    return jaccard_similarity(cand_tokens, cluster.tokens) >= 0.25


def merge_company_events(extractions: list[ExtractedEvent]) -> list[EventCluster]:
    """Fold chronologically sorted extractions for one company into deduplicated events."""
    # Sort chronologically; tie-break by article_id for determinism.
    ordered = sorted(extractions, key=lambda e: (e.published_at, e.article_id))
    clusters: list[EventCluster] = []

    for ext in ordered:
        target_cluster: EventCluster | None = None
        merge_reason: str | None = None

        # Check most recent clusters first so corrections/denials attach to the latest relevant event.
        for cluster in reversed(clusters):
            if _matches_correction_target(ext, cluster):
                target_cluster = cluster
                merge_reason = "correction"
                break
            if _matches_denial_target(ext, cluster):
                target_cluster = cluster
                merge_reason = "denial"
                break
            if is_duplicate_event(ext, cluster):
                target_cluster = cluster
                merge_reason = "duplicate"
                break

        if target_cluster is None:
            known_vals: set[float] = set()
            if ext.value is not None:
                known_vals.add(float(ext.value))
            clusters.append(
                EventCluster(
                    company_id=ext.company_id,
                    ticker=ext.ticker,
                    event_type=ext.event_type,
                    status=ext.status,
                    value=ext.value,
                    unit=ext.unit,
                    event_date=ext.event_date,
                    latest_published_at=ext.published_at,
                    summary=ext.headline,
                    evidence=ext.evidence,
                    tokens=content_tokens(ext.summary_text),
                    known_values=known_vals,
                    article_ids=[ext.article_id],
                )
            )
            continue

        # Merge into existing cluster while preserving full source traceability.
        if ext.article_id not in target_cluster.article_ids:
            target_cluster.article_ids.append(ext.article_id)
        target_cluster.tokens |= content_tokens(ext.summary_text)
        if ext.published_at > target_cluster.latest_published_at:
            target_cluster.latest_published_at = ext.published_at

        if merge_reason == "correction":
            if ext.value is not None:
                target_cluster.value = ext.value
                target_cluster.known_values.add(float(ext.value))
            if ext.unit is not None:
                target_cluster.unit = ext.unit
            target_cluster.evidence = ext.evidence
            if target_cluster.status == "rumour" and ext.status == "confirmed":
                target_cluster.status = "confirmed"
        elif merge_reason == "denial":
            target_cluster.status = "denied"
            target_cluster.evidence = ext.evidence
        else:
            # Duplicate: keep earlier date, fill in missing value if duplicate has one.
            if ext.value is not None:
                target_cluster.known_values.add(float(ext.value))
                if target_cluster.value is None:
                    target_cluster.value = ext.value
                    target_cluster.unit = ext.unit
            if ext.status == "confirmed" and target_cluster.status == "rumour":
                target_cluster.status = "confirmed"

    for cluster in clusters:
        cluster.article_ids.sort()
    return clusters
