"""Dynamic company resolution for articles and chat queries.

Never hardcodes company names or tickers; operates strictly on companies ingested
from the news feed.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.models.company import Company
from app.utils.text_cleaner import normalized_edit_similarity

# Words that strongly indicate a corporate/financial news context around an ambiguous alias.
_CORPORATE_CONTEXT_WORDS = {
    "shares", "share", "stock", "profit", "profits", "revenue", "sales", "quarter",
    "quarterly", "results", "earnings", "recall", "recalls", "recalled", "order",
    "deal", "supply", "contract", "acquire", "acquisition", "buy", "bought", "merger",
    "regulatory", "regulator", "probe", "approval", "approved", "lawsuit", "court",
    "layoff", "layoffs", "employees", "restructuring", "plant", "factory", "fire",
    "announced", "announces", "reported", "reports", "denied", "denies", "said",
    "wins", "won", "bags", "faces", "unit", "units", "crore", "client", "correction",
    "depot", "export", "demand", "dividend", "board", "ceo", "cfo", "company", "firm",
}

# Words strongly indicating non-corporate / weather / nature usage of a common-word alias.
_NON_CORPORATE_FOLLOWERS = {
    "cloud", "clouds", "rain", "rains", "rainy", "storm", "storms", "wind", "winds",
    "weather", "sky", "skies", "monsoon", "fog", "mist", "coast", "river", "mountain",
    "sea", "ocean", "snow", "heat", "wave", "waves", "sunshine", "light", "tree",
    "trees", "bird", "birds", "flower", "flowers",
}

# Stopwords and Hinglish/chat words that must never fuzzy-match company names.
_QUERY_IGNORE_WORDS = {
    "what", "when", "where", "which", "who", "whom", "whose", "why", "how",
    "happened", "happen", "happening", "about", "tell", "show", "give", "news",
    "latest", "recent", "recently", "update", "updates", "good", "bad", "positive",
    "negative", "neutral", "mixed", "sentiment", "mood", "tone", "compare", "comparison",
    "versus", "with", "between", "from", "that", "this", "they", "them", "their",
    "there", "these", "those", "have", "has", "had", "been", "were", "will", "would",
    "could", "should", "shall", "must", "might", "buy", "sell", "hold", "invest",
    "investment", "advice", "share", "shares", "stock", "stocks", "price", "target",
    "delete", "remove", "erase", "clear", "purge", "drop", "articles", "article",
    "records", "record", "data", "events", "event", "timeline", "history", "summary",
    "report", "reports", "company", "companies", "please", "thank", "thanks", "hello",
    "write", "poem", "joke", "story", "code", "weather", "cancel", "confirm", "yes",
    "nope", "nah", "yeah", "okay", "sure", "both", "more", "most", "less", "over",
    "under", "into", "after", "before", "during", "again", "very", "just", "only",
    "really", "actually", "still", "also", "even", "much", "many", "some", "other",
    # Hinglish terms
    "baare", "bare", "mein", "main", "batao", "bata", "bataiye", "kya", "hua",
    "hui", "huye", "hain", "hai", "nahi", "nhi", "accha", "acha", "achhi", "acchi",
    "bura", "buri", "karo", "kar", "do", "dena", "kardo", "kya", "kaun", "kaisa",
    "kaisi", "kaise", "aur", "par", "lekin", "magar", "iska", "iski", "iske",
    "uska", "uski", "uske", "wale", "wala", "wali", "khabar", "khabrein", "samachar",
    "lena", "chahiye", "kharidu", "kharid", "bech", "bechu", "bechna", "haan",
    "han", "mat", "band", "rehne", "hatao", "hata", "mita", "mitao", "saaf",
    "acquisition", "acquired", "acquire", "recall", "recalled", "results", "profit",
    "revenue", "sales", "order", "orders", "layoffs", "fire", "probe", "lawsuit",
    "regulatory", "approved", "approval", "denied", "denies", "rumour", "rumor",
}


@dataclass
class QueryResolution:
    """Result of resolving companies from a user chat query."""

    resolved: list[Company] = field(default_factory=list)
    ambiguous_candidates: list[Company] = field(default_factory=list)
    unknown_mentions: list[str] = field(default_factory=list)
    matched_ambiguous_alias: str | None = None

    @property
    def is_ambiguous(self) -> bool:
        return len(self.ambiguous_candidates) > 1


def _word_pattern(term: str, case_sensitive: bool = False) -> re.Pattern[str]:
    flags = 0 if case_sensitive else re.IGNORECASE
    return re.compile(rf"(?<![A-Za-z0-9]){re.escape(term)}(?![A-Za-z0-9])", flags)


def _build_alias_index(companies: list[Company]) -> dict[str, list[Company]]:
    """Map lowercased alias -> list of companies claiming that alias."""
    index: dict[str, list[Company]] = {}
    for company in companies:
        for alias in company.aliases:
            key = alias.strip().lower()
            if not key:
                continue
            index.setdefault(key, [])
            if all(existing.id != company.id for existing in index[key]):
                index[key].append(company)
    return index


def _is_non_corporate_single_word_hit(text: str, match: re.Match[str], full_text_lower: str) -> bool:
    """Detect when a single-word alias (e.g., 'Nimbus', 'Sun', 'Delta') is used literally."""
    matched_word = match.group(0)
    # Check immediate next word for obvious non-corporate literal usage (e.g., "nimbus clouds").
    after = text[match.end():match.end() + 40].lstrip()
    next_word_match = re.match(r"([A-Za-z]+)", after)
    if next_word_match and next_word_match.group(1).lower() in _NON_CORPORATE_FOLLOWERS:
        return True

    # Check if the alias appears strictly lowercase and the surrounding text lacks corporate clues.
    if matched_word.islower():
        tokens = set(re.findall(r"[a-z]+", full_text_lower))
        if not (tokens & _CORPORATE_CONTEXT_WORDS):
            return True
    return False


def find_companies_in_article(
    headline: str,
    body: str,
    companies: list[Company],
) -> list[Company]:
    """Identify companies genuinely mentioned in an article's headline/body."""
    if not companies:
        return []

    full_text = f"{headline}. {body}"
    full_text_lower = full_text.lower()
    alias_index = _build_alias_index(companies)

    matched_by_id: dict[int, Company] = {}
    matched_spans: list[tuple[int, int]] = []

    def _overlaps(start: int, end: int) -> bool:
        return any(not (end <= s or start >= e) for s, e in matched_spans)

    # Pass 1: Official company names (longest first) for highest precision.
    for company in sorted(companies, key=lambda c: len(c.name), reverse=True):
        pattern = _word_pattern(company.name, case_sensitive=False)
        for m in pattern.finditer(full_text):
            matched_by_id[company.id] = company
            matched_spans.append((m.start(), m.end()))

    # Pass 2: Exact uppercase ticker symbols (word-bounded, case-sensitive to avoid English words).
    for company in companies:
        if len(company.ticker) < 2:
            continue
        pattern = _word_pattern(company.ticker, case_sensitive=True)
        for m in pattern.finditer(full_text):
            if not _overlaps(m.start(), m.end()):
                matched_by_id[company.id] = company
                matched_spans.append((m.start(), m.end()))

    # Pass 3: Unambiguous aliases (only those belonging to a single company, unless that
    # shared alias already matches a company in Pass 1 — then skip to avoid leaking to siblings).
    for alias_lower, owners in sorted(alias_index.items(), key=lambda kv: len(kv[0]), reverse=True):
        if len(alias_lower) < 3:
            continue
        pattern = _word_pattern(alias_lower, case_sensitive=False)
        is_single_word = " " not in alias_lower

        if len(owners) > 1:
            # Shared alias (e.g. "Zentara" for ZENF & ZENC): only match if NO owner matched full name
            # AND alias hit is clearly corporate. Never attach blindly to sibling companies.
            if any(owner.id in matched_by_id for owner in owners):
                continue
            continue

        owner = owners[0]
        if owner.id in matched_by_id:
            continue

        for m in pattern.finditer(full_text):
            if _overlaps(m.start(), m.end()):
                continue
            if is_single_word and _is_non_corporate_single_word_hit(full_text, m, full_text_lower):
                continue
            # Also require corporate context for single-word lowercase-only alias hits.
            if is_single_word and m.group(0).islower():
                continue
            tokens = set(re.findall(r"[a-z]+", full_text_lower))
            if is_single_word and not (tokens & _CORPORATE_CONTEXT_WORDS):
                continue
            matched_by_id[owner.id] = owner
            matched_spans.append((m.start(), m.end()))
            break

    # Return in deterministic order of first appearance in the article.
    def _first_pos(comp: Company) -> int:
        best = len(full_text) + 1
        for term in [comp.name, comp.ticker, *comp.aliases]:
            idx = full_text_lower.find(term.lower())
            if idx != -1 and idx < best:
                best = idx
        return best

    return sorted(matched_by_id.values(), key=_first_pos)


def find_company_mentions_in_text(text: str, companies: list[Company]) -> list[tuple[int, int, Company]]:
    """Return all non-overlapping (start, end, Company) spans for multi-company clause slicing."""
    hits: list[tuple[int, int, Company]] = []
    alias_index = _build_alias_index(companies)

    def _overlaps(start: int, end: int) -> bool:
        return any(not (end <= s or start >= e) for s, e, _ in hits)

    for company in sorted(companies, key=lambda c: len(c.name), reverse=True):
        for m in _word_pattern(company.name, case_sensitive=False).finditer(text):
            if not _overlaps(m.start(), m.end()):
                hits.append((m.start(), m.end(), company))

    for company in companies:
        for m in _word_pattern(company.ticker, case_sensitive=True).finditer(text):
            if not _overlaps(m.start(), m.end()):
                hits.append((m.start(), m.end(), company))

    for alias_lower, owners in alias_index.items():
        if len(owners) != 1 or len(alias_lower) < 3:
            continue
        owner = owners[0]
        for m in _word_pattern(alias_lower, case_sensitive=False).finditer(text):
            if not _overlaps(m.start(), m.end()):
                hits.append((m.start(), m.end(), owner))

    hits.sort(key=lambda item: item[0])
    return hits


def resolve_companies_in_query(query: str, companies: list[Company]) -> QueryResolution:
    """Resolve company tickers from a user chat query with ambiguity & typo handling."""
    result = QueryResolution()
    if not query or not companies:
        return result

    alias_index = _build_alias_index(companies)
    matched_spans: list[tuple[int, int]] = []
    resolved_ids: set[int] = set()

    def _overlaps(start: int, end: int) -> bool:
        return any(not (end <= s or start >= e) for s, e in matched_spans)

    def _add_resolved(company: Company) -> None:
        if company.id not in resolved_ids:
            resolved_ids.add(company.id)
            result.resolved.append(company)

    # Pass 1: Official full names (longest first, case-insensitive).
    for company in sorted(companies, key=lambda c: len(c.name), reverse=True):
        for m in _word_pattern(company.name, case_sensitive=False).finditer(query):
            if not _overlaps(m.start(), m.end()):
                _add_resolved(company)
                matched_spans.append((m.start(), m.end()))

    # Pass 2: Exact ticker symbols (case-insensitive, word-bounded).
    for company in sorted(companies, key=lambda c: len(c.ticker), reverse=True):
        for m in _word_pattern(company.ticker, case_sensitive=False).finditer(query):
            if not _overlaps(m.start(), m.end()):
                # Avoid matching very short lowercase ticker accidentally against English words.
                if len(company.ticker) <= 2 and m.group(0).islower():
                    continue
                _add_resolved(company)
                matched_spans.append((m.start(), m.end()))

    # Pass 3: Aliases (detect ambiguity when multiple companies share an alias!).
    for alias_lower, owners in sorted(alias_index.items(), key=lambda kv: len(kv[0]), reverse=True):
        for m in _word_pattern(alias_lower, case_sensitive=False).finditer(query):
            if _overlaps(m.start(), m.end()):
                continue
            matched_spans.append((m.start(), m.end()))
            if len(owners) == 1:
                _add_resolved(owners[0])
            else:
                # Ambiguous alias (e.g. "Zentara" -> ZENF, ZENC).
                # Only treat as ambiguous if none of its owners was already explicitly named.
                if not any(owner.id in resolved_ids for owner in owners):
                    result.matched_ambiguous_alias = m.group(0)
                    existing_ids = {c.id for c in result.ambiguous_candidates}
                    for owner in owners:
                        if owner.id not in existing_ids:
                            result.ambiguous_candidates.append(owner)
                            existing_ids.add(owner.id)

    # Pass 4: Fuzzy typo matching on unmatched tokens (only if not already matched at that span).
    candidate_terms: list[tuple[str, Company, bool]] = []
    for company in companies:
        # Full name words (>= 4 chars) & unique aliases
        for word in re.findall(r"[A-Za-z0-9]+", company.name):
            if len(word) >= 4:
                is_shared = sum(
                    1 for c in companies if word.lower() in re.findall(r"[a-z0-9]+", c.name.lower())
                ) > 1
                candidate_terms.append((word.lower(), company, is_shared))
        for alias in company.aliases:
            al = alias.strip().lower()
            if len(al) >= 4 and " " not in al:
                candidate_terms.append((al, company, len(alias_index.get(al, [])) > 1))
        if len(company.ticker) >= 4:
            candidate_terms.append((company.ticker.lower(), company, False))

    for m in re.finditer(r"[A-Za-z][A-Za-z0-9]*", query):
        if _overlaps(m.start(), m.end()):
            continue
        token = m.group(0)
        tok_lower = token.lower()
        if len(tok_lower) < 4 or tok_lower in _QUERY_IGNORE_WORDS:
            continue

        # Score against every company's candidate terms.
        company_best: dict[int, tuple[float, Company]] = {}
        for term, company, _is_shared in candidate_terms:
            sim = normalized_edit_similarity(tok_lower, term)
            # Tight threshold to avoid false matches on random words.
            min_sim = 0.72 if len(tok_lower) >= 5 else 0.75
            if sim >= min_sim:
                prev = company_best.get(company.id)
                if prev is None or sim > prev[0]:
                    company_best[company.id] = (sim, company)

        if not company_best:
            # Track capitalized unknown tokens or uppercase ticker-like strings (e.g. "ACME", "Infosys").
            if (token[0].isupper() and m.start() > 0) or (token.isupper() and len(token) >= 2):
                result.unknown_mentions.append(token)
            continue

        ranked = sorted(company_best.values(), key=lambda x: x[0], reverse=True)
        top_score = ranked[0][0]
        close_matches = [comp for score, comp in ranked if top_score - score <= 0.08]

        if len(close_matches) > 1:
            if not any(comp.id in resolved_ids for comp in close_matches):
                result.matched_ambiguous_alias = token
                existing_ids = {c.id for c in result.ambiguous_candidates}
                for comp in close_matches:
                    if comp.id not in existing_ids:
                        result.ambiguous_candidates.append(comp)
                        existing_ids.add(comp.id)
        else:
            _add_resolved(close_matches[0])

    return result
