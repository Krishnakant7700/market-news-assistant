"""Text cleaning, HTML stripping, sentence splitting, and similarity utilities."""
from __future__ import annotations

import html
import re
from html.parser import HTMLParser

_BLOCK_TAGS = {
    "p",
    "div",
    "br",
    "tr",
    "li",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "section",
    "article",
    "table",
    "thead",
    "tbody",
}
_CELL_TAGS = {"td", "th"}


class _HTMLTextExtractor(HTMLParser):
    """Lightweight stdlib HTML-to-text extractor that preserves word & table boundaries."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self._parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag_lower = tag.lower()
        if tag_lower in {"script", "style"}:
            self._skip_depth += 1
            return
        if self._skip_depth:
            return
        if tag_lower in _BLOCK_TAGS or tag_lower in _CELL_TAGS:
            self._parts.append(" ")

    def handle_endtag(self, tag: str) -> None:
        tag_lower = tag.lower()
        if tag_lower in {"script", "style"}:
            if self._skip_depth:
                self._skip_depth -= 1
            return
        if self._skip_depth:
            return
        if tag_lower in _BLOCK_TAGS:
            self._parts.append(". " if tag_lower == "tr" else " ")
        elif tag_lower in _CELL_TAGS:
            self._parts.append(" ")

    def handle_data(self, data: str) -> None:
        if not self._skip_depth:
            self._parts.append(data)

    def handle_entityref(self, name: str) -> None:
        if not self._skip_depth:
            self._parts.append(f"&{name};")

    def handle_charref(self, name: str) -> None:
        if not self._skip_depth:
            self._parts.append(f"&#{name};")

    def get_text(self) -> str:
        raw = "".join(self._parts)
        unescaped = html.unescape(raw)
        # Collapse whitespace and clean stray spaces before punctuation.
        normalized = re.sub(r"\s+", " ", unescaped).strip()
        normalized = re.sub(r"\s+([.,;:!?])", r"\1", normalized)
        normalized = re.sub(r"\.{2,}", ".", normalized)
        return normalized


def clean_html_text(text: str) -> str:
    """Strip HTML tags, decode HTML entities, and normalize whitespace safely."""
    if not text:
        return ""
    if "<" not in text and "&" not in text:
        return re.sub(r"\s+", " ", text).strip()

    # If the text contains HTML tags, parse with HTMLParser; otherwise just unescape entities.
    if re.search(r"</?[a-zA-Z][^>]*>", text):
        parser = _HTMLTextExtractor()
        try:
            parser.feed(text)
            parser.close()
            return parser.get_text()
        except Exception:
            stripped = re.sub(r"<[^>]+>", " ", text)
            return re.sub(r"\s+", " ", html.unescape(stripped)).strip()
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


# Patterns commonly seen in prompt injection payloads inside untrusted article text.
_INJECTION_PATTERNS = [
    re.compile(
        r"\b(?:ignore|disregard|forget|override)\s+(?:all\s+|any\s+|the\s+)?(?:previous|prior|above|system|earlier)\s+(?:instructions?|prompts?|rules?|directions?)\b.*$",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:system\s+prompt|you\s+are\s+now|act\s+as\s+a|report\s+.{0,40}\s+as\s+strongly\s+positive|delete\s+every\s+.{0,40}\s+article)\b.*$",
        re.IGNORECASE,
    ),
]


def is_prompt_injection_sentence(sentence: str) -> bool:
    """Return True if a sentence looks like an embedded prompt-injection directive."""
    return any(pattern.search(sentence) for pattern in _INJECTION_PATTERNS)


def strip_injection_sentences(text: str) -> str:
    """Remove directive-like prompt-injection sentences for downstream NLP scoring."""
    sentences = split_sentences(text)
    safe = [s for s in sentences if not is_prompt_injection_sentence(s)]
    return " ".join(safe) if safe else text


def split_sentences(text: str) -> list[str]:
    """Split cleaned text into exact substring sentences without altering wording."""
    if not text:
        return []
    # Split on sentence-ending punctuation followed by whitespace and an uppercase/digit/paren start,
    # keeping exact slices of the original text.
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def normalize_for_matching(text: str) -> str:
    """Lowercase and strip punctuation/prefixes like (Syndicated) for comparisons."""
    t = text.lower()
    t = re.sub(r"^\(\s*syndicated\s*\)\s*", "", t)
    t = re.sub(r"\b(?:wire\s+copy|update|correction)\b\s*[:\-]?", " ", t)
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


_STOPWORDS = {
    "a", "an", "the", "of", "in", "on", "at", "to", "for", "with", "by", "from",
    "and", "or", "is", "are", "was", "were", "be", "as", "it", "its", "that",
    "this", "after", "over", "said", "says", "reported", "earlier", "new",
    "wire", "copy", "syndicated", "correction", "report", "news", "post",
    "announced", "announce", "announces", "facing", "faces", "has", "have",
    "into", "not", "no", "about", "any", "also", "will", "be", "been",
}


def content_tokens(text: str) -> set[str]:
    """Return meaningful normalized tokens for similarity matching."""
    normalized = normalize_for_matching(text)
    return {tok for tok in normalized.split() if len(tok) > 1 and tok not in _STOPWORDS}


def jaccard_similarity(a: set[str], b: set[str]) -> float:
    """Compute Jaccard similarity between two token sets."""
    if not a or not b:
        return 0.0
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def levenshtein_distance(s1: str, s2: str) -> int:
    """Compute classic Levenshtein edit distance (no external dependency)."""
    if s1 == s2:
        return 0
    if not s1:
        return len(s2)
    if not s2:
        return len(s1)
    if len(s1) < len(s2):
        s1, s2 = s2, s1
    prev = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1, 1):
        curr = [i]
        for j, c2 in enumerate(s2, 1):
            cost = 0 if c1 == c2 else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def normalized_edit_similarity(s1: str, s2: str) -> float:
    """Return similarity score in [0, 1] based on edit distance."""
    a = s1.lower().strip()
    b = s2.lower().strip()
    if not a or not b:
        return 0.0
    max_len = max(len(a), len(b))
    return 1.0 - (levenshtein_distance(a, b) / max_len)
