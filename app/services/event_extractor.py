"""Deterministic event extraction and company-scoped text slicing."""
from __future__ import annotations

import re
from dataclasses import dataclass

from app.models.company import Company
from app.services.company_resolver import find_company_mentions_in_text
from app.utils.text_cleaner import split_sentences, strip_injection_sentences


@dataclass
class ExtractedEvent:
    """Structured event extracted for one (article, company) pair."""

    company_id: int
    ticker: str
    article_id: str
    event_type: str
    status: str
    value: int | float | None
    unit: str | None
    event_date: str
    published_at: str
    headline: str
    summary_text: str
    evidence: str
    is_correction: bool = False
    corrected_from_value: int | float | None = None


_DENIAL_PATTERNS = [
    re.compile(r"\b(?:denied|denies|deny|refuted|refutes|dismissed|baseless|unfounded|no such|rules out|ruled out|not in talks|khandan)\b", re.IGNORECASE),
]

_RUMOUR_PATTERNS = [
    re.compile(
        r"\b(?:may\s+(?:buy|acquire|merge|launch|sell|raise|cut)|might\s+(?:buy|acquire)|"
        r"could\s+(?:buy|acquire)|in\s+talks\s+to|reportedly|rumou?r(?:ed|s)?|speculation|"
        r"sources?\s+(?:say|said)|people\s+familiar\s+with|exploring\s+a?\s*(?:deal|buy|sale|acquisition)|"
        r"likely\s+to\s+acquire|afwah)\b",
        re.IGNORECASE,
    ),
]

_CORRECTION_PATTERNS = [
    re.compile(r"\b(?:correction|corrected|corrects|revised|clarification|not\s+\d[\d,]*\s+as\s+reported\s+earlier)\b", re.IGNORECASE),
]

# Ordered carefully so specific event types win over generic keywords.
_EVENT_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("recall", re.compile(r"\b(?:recall|recalled|recalls|recalling|safety\s+recall)\b", re.IGNORECASE)),
    ("fire", re.compile(r"\b(?:fire|blaze|explosion|aag)\b", re.IGNORECASE)),
    ("layoffs", re.compile(r"\b(?:lay\s*off|layoffs?|laid\s+off|job\s+cuts?|retrench(?:ed|ment)?|downsiz(?:e|ed|ing)|chhatni)\b", re.IGNORECASE)),
    ("acquisition", re.compile(r"\b(?:acquir(?:e|ed|es|ing)|acquisition|takeover|buyout|buy\s+(?:a\s+)?(?:solar|firm|company|maker|stake)|merger|adhigrahan|kharid(?:a|egi)?)\b", re.IGNORECASE)),
    ("regulatory", re.compile(r"\b(?:regulat(?:or|ory)|probe|investigation|scanner|penalty|fined?|ban(?:ned)?|approval|approved|clearance|lawsuit|sued|court|notice|show[\s-]?cause|jaanch|manzoori)\b", re.IGNORECASE)),
    ("order_win", re.compile(r"\b(?:order|orders|contract|supply\s+deal|bags|bagged|won\s+an?\s+order|wins\s+a?\s*(?:fleet\s+)?order|fleet\s+order|deal\s+worth|tender|project\s+win|order\s+mila)\b", re.IGNORECASE)),
    ("results", re.compile(r"\b(?:results?|quarter(?:ly)?|net\s+profit|profit|revenue|earnings|sales|q[1-4]|fy\d{2}|ebitda|margin|munafa|nateeje)\b", re.IGNORECASE)),
]


def _parse_number(raw: str) -> int | float:
    cleaned = raw.replace(",", "").strip()
    num = float(cleaned)
    return int(num) if num.is_integer() else round(num, 2)


def extract_company_text(
    clean_headline: str,
    clean_body: str,
    company: Company,
    all_companies: list[Company],
) -> str:
    """Return text scoped to `company`, avoiding leakage in multi-company articles."""
    safe_body = strip_injection_sentences(clean_body)
    if len(all_companies) <= 1:
        return f"{clean_headline}. {safe_body}".strip()

    # Check if the body explicitly mentions more than one distinct company.
    body_hits = find_company_mentions_in_text(safe_body, all_companies)
    unique_ids = {c.id for _, _, c in body_hits}
    if len(unique_ids) <= 1:
        return f"{clean_headline}. {safe_body}".strip()

    body_sentences = split_sentences(safe_body)
    scoped_body: list[str] = []
    active_owner_ids: set[int] = set()

    for sent in body_sentences:
        sent_hits = find_company_mentions_in_text(sent, all_companies)
        sent_ids = {c.id for _, _, c in sent_hits}
        if sent_ids:
            active_owner_ids = sent_ids
            if company.id in sent_ids:
                # If a single sentence contains multiple companies separated by contrast/conjunction,
                # try splitting into clauses so each company keeps its own clause.
                if len(sent_ids) > 1:
                    clauses = _split_multi_company_sentence(sent, company, all_companies)
                    scoped_body.extend(clauses)
                else:
                    scoped_body.append(sent)
        else:
            # Pronoun / continuation sentence inherits the previous sentence's company.
            if company.id in active_owner_ids:
                scoped_body.append(sent)

    # Include headline if it only mentions this company (or extract its clause if split).
    headline_hits = find_company_mentions_in_text(clean_headline, all_companies)
    headline_ids = {c.id for _, _, c in headline_hits}
    scoped_headline = ""
    if not headline_ids or (len(headline_ids) == 1 and company.id in headline_ids):
        scoped_headline = clean_headline
    elif company.id in headline_ids:
        clauses = _split_multi_company_sentence(clean_headline, company, all_companies)
        scoped_headline = " ".join(clauses)

    combined = f"{scoped_headline}. {' '.join(scoped_body)}" if scoped_headline else " ".join(scoped_body)
    return combined.strip() or safe_body


def _split_multi_company_sentence(
    sentence: str,
    target: Company,
    all_companies: list[Company],
) -> list[str]:
    """Split a sentence mentioning multiple companies on clause boundaries."""
    # Split on comma+while / semicolon / comma before a company name / 'whereas' / 'separately'.
    parts = re.split(r"(?:;\s*|,\s+(?:while|whereas|but|and)\s+|\s+(?:while|whereas)\s+|,\s+(?=[A-Z]))", sentence)
    if len(parts) <= 1:
        return [sentence]
    matched = []
    for part in parts:
        ids = {c.id for _, _, c in find_company_mentions_in_text(part, all_companies)}
        if target.id in ids:
            matched.append(part.strip())
    return matched if matched else [sentence]


def _classify_event_type(text: str) -> str:
    # Prefer the first matching rule based on domain priority,
    # except handle 'lost a major client' -> other (not order_win!).
    if re.search(r"\blost\s+(?:a\s+|an\s+|its\s+)?(?:major\s+)?(?:\w+\s+){0,2}(?:client|contract|order|deal)\b", text, re.IGNORECASE):
        if not re.search(r"\b(?:won|wins|bagged|bags|signed|probe|approval|lawsuit|recall|fire|layoff)\b", text, re.IGNORECASE):
            return "other"

    for event_type, pattern in _EVENT_RULES:
        if pattern.search(text):
            return event_type
    return "other"


def _classify_status(text: str, is_correction: bool) -> str:
    if any(p.search(text) for p in _DENIAL_PATTERNS):
        return "denied"
    if not is_correction and any(p.search(text) for p in _RUMOUR_PATTERNS):
        return "rumour"
    return "confirmed"


def _extract_main_number(text: str, event_type: str) -> tuple[int | float | None, str | None, int | float | None]:
    """Extract the primary numerical value, unit, and optional 'corrected from' value."""
    # 1. Explicit correction patterns: "covers 21,000 units, not 12,000" / "revised to 165 crore from 140"
    corr_match = re.search(
        r"(\d[\d,]*(?:\.\d+)?)\s*(crore|cr|lakh|million|billion|units?|scooters?|cars?|vehicles?|employees?|jobs?|staff|people|%)?"
        r"[^.]{0,25}?\b(?:not|instead of|rather than|from|up from|down from)\s+(\d[\d,]*(?:\.\d+)?)",
        text,
        re.IGNORECASE,
    )
    if corr_match:
        new_val = _parse_number(corr_match.group(1))
        unit = (corr_match.group(2) or "").lower() or None
        old_val = _parse_number(corr_match.group(3))
        return new_val, unit, old_val

    # 2. Value + explicit unit (crore, lakh, million, units, scooters, employees, %)
    unit_patterns = [
        (r"(?:worth|profit\s+of|revenue\s+(?:of)?|deal\s+(?:worth|value)?)\s*(\d[\d,]*(?:\.\d+)?)\s*(crore|cr|lakh|million|billion)?", "crore"),
        (r"(\d[\d,]*(?:\.\d+)?)\s*(crore|cr|lakh|million|billion)", None),
        (r"(\d[\d,]*(?:\.\d+)?)\s*(scooters?|vehicles?|cars?|bikes?|units?|devices?|recall(?:ed)?)", "units"),
        (r"(\d[\d,]*(?:\.\d+)?)\s*(employees?|workers?|jobs?|staff|people)", "employees"),
        (r"(\d[\d,]*(?:\.\d+)?)\s*%", "%"),
    ]
    for pattern, fallback_unit in unit_patterns:
        m = re.search(pattern, text, re.IGNORECASE)
        if m:
            val = _parse_number(m.group(1))
            unit = (m.group(2).lower() if m.lastindex and m.lastindex >= 2 and m.group(2) else fallback_unit)
            return val, unit, None

    # 3. HTML-table style results: "Revenue (crore). Q3 482" or "Revenue (crore) Q3 482"
    if event_type == "results":
        table_match = re.search(
            r"revenue\s*\(\s*(crore|cr|million|billion|lakh)\s*\)[.;:,\-\s]*(?:q[1-4]\s+)?(\d[\d,]*(?:\.\d+)?)",
            text,
            re.IGNORECASE,
        )
        if table_match:
            return _parse_number(table_match.group(2)), table_match.group(1).lower(), None

    # 4. Event-specific bare integers (avoid picking quarter labels like Q3 or years like 2026!)
    if event_type in {"recall", "layoffs"}:
        m = re.search(r"\b(\d[\d,]{1,})\b", text)
        if m:
            val = _parse_number(m.group(1))
            if not (1990 <= val <= 2035):
                return val, ("units" if event_type == "recall" else "employees"), None

    return None, None, None


def extract_event_for_company(
    article_id: str,
    clean_headline: str,
    clean_body: str,
    event_date: str,
    published_at: str,
    company: Company,
    all_companies: list[Company],
) -> ExtractedEvent:
    """Extract one structured event candidate for a given (article, company) pair."""
    scoped_text = extract_company_text(clean_headline, clean_body, company, all_companies)
    is_correction = any(p.search(scoped_text) for p in _CORRECTION_PATTERNS)
    event_type = _classify_event_type(scoped_text)
    status = _classify_status(scoped_text, is_correction)
    value, unit, old_value = _extract_main_number(scoped_text, event_type)

    # Evidence = best matching sentence from safe clean body (guaranteed exact substring!).
    safe_body = strip_injection_sentences(clean_body)
    evidence = safe_body[:240].strip()
    sentences = split_sentences(safe_body)
    if sentences:
        # Prefer sentences that mention the company and contain a keyword for the event.
        scored: list[tuple[int, str]] = []
        for s in sentences:
            score = 0
            if any(c.id == company.id for _, _, c in find_company_mentions_in_text(s, all_companies)):
                score += 3
            if event_type != "other":
                for et, pat in _EVENT_RULES:
                    if et == event_type and pat.search(s):
                        score += 2
                        break
            scored.append((score, s))
        scored.sort(key=lambda x: x[0], reverse=True)
        evidence = scored[0][1]

    return ExtractedEvent(
        company_id=company.id,
        ticker=company.ticker,
        article_id=article_id,
        event_type=event_type,
        status=status,
        value=value,
        unit=unit,
        event_date=event_date,
        published_at=published_at,
        headline=clean_headline,
        summary_text=scoped_text,
        evidence=evidence,
        is_correction=is_correction,
        corrected_from_value=old_value,
    )
