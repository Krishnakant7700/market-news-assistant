"""Company-specific sentiment analysis with exact supporting quotations."""
from __future__ import annotations

import re
from dataclasses import dataclass

from app.models.company import Company
from app.services.company_resolver import find_company_mentions_in_text
from app.utils.text_cleaner import (
    is_prompt_injection_sentence,
    split_sentences,
    strip_injection_sentences,
)


@dataclass
class SentimentResult:
    """Sentiment classification and verbatim quote for one (article, company) pair."""

    company_id: int
    article_id: str
    sentiment: str  # positive | negative | neutral | mixed
    quote: str


# Positive phrases & words (English + Hinglish)
_POSITIVE_PATTERN = re.compile(
    r"\b(?:"
    r"record\s+(?:net\s+)?profit|record\s+quarter|record\s+high|strong\s+(?:boost|growth|demand|rural\s+demand|results?)|"
    r"steady\s*(?:&|and)\s*healthy|healthy\s+demand|strong|"
    r"approval|approved|won\s+(?:an?\s+|regulatory\s+)?|wins\s+(?:an?\s+|a\s+)?(?:fleet\s+)?order|"
    r"bags?\s+|bagged|signed\s+a\s+supply\s+deal|supply\s+deal|boost|rose|grew|growth|surged|jumped|soared|"
    r"higher\s+profit|profit\s+up|sales\s+(?:rose|up|surged|grew|hit)|beat\s+estimates|upgrade|upgraded|"
    r"profit\s+badha|munafa\s+badha|badha|badh\s+gaya|majboot|manzoori|fayda|order\s+mila|jeeta|accha"
    r")\b",
    re.IGNORECASE,
)

# Negative phrases & words (English + Hinglish)
_NEGATIVE_PATTERN = re.compile(
    r"\b(?:"
    r"recall(?:s|ed|ing)?|overheating|shares?\s+fell|fell\s+sharply|fell|drop(?:ped|s)?|slump(?:ed)?|"
    r"probe|investigation|regulatory\s+scanner|scanner|lawsuit|sued|misleading|fraud|penalty|fined?|"
    r"fire\s+broke\s+out|fire|blaze|production\s+has\s+stopped|stopped|shutdown|halt(?:ed)?|"
    r"lay\s*off|layoffs?|laid\s+off|job\s+cuts?|restructuring|"
    r"lost\s+a\s+major|blow\s+to|setback|loss|losses|profit\s+(?:fell|down|drop(?:ped)?|declined|slumped)|"
    r"weak\s+demand|higher\s+input\s+costs|decline[sd]?|missed\s+estimates|downgrade[sd]?|warning|"
    r"gira|gir\s+gaya|girawat|kamzor|nuksan|ghata|chhatni|jaanch|band\s+ho"
    r")\b",
    re.IGNORECASE,
)

# Neutralizing cues (denial of a rumour or pure routine correction without new sentiment swing)
_DENIAL_NEUTRAL_PATTERN = re.compile(
    r"\b(?:denied\s+that|denies\s+|calling\s+the\s+report\s+baseless|not\s+in\s+talks|khandan)\b",
    re.IGNORECASE,
)

_CONTRAST_SPLIT = re.compile(
    r",?\s*\b(?:but|however|although|though|while|whereas|yet|despite|lekin|par|magar)\b\s+",
    re.IGNORECASE,
)


def _score_clause(text: str) -> tuple[int, int]:
    pos = len(_POSITIVE_PATTERN.findall(text))
    neg = len(_NEGATIVE_PATTERN.findall(text))
    return pos, neg


def _select_company_sentences(
    clean_body: str,
    company: Company,
    all_companies: list[Company],
) -> list[str]:
    """Select exact sentences from `clean_body` that pertain to `company`."""
    all_sentences = split_sentences(clean_body)
    safe_sentences = [s for s in all_sentences if not is_prompt_injection_sentence(s)]
    if not safe_sentences:
        safe_sentences = all_sentences
    if not safe_sentences:
        return [clean_body] if clean_body else []

    if len(all_companies) <= 1:
        return safe_sentences

    body_hits = find_company_mentions_in_text(clean_body, all_companies)
    unique_ids = {c.id for _, _, c in body_hits}
    if len(unique_ids) <= 1:
        return safe_sentences

    selected: list[str] = []
    active_owner_ids: set[int] = set()
    for sent in safe_sentences:
        sent_hits = find_company_mentions_in_text(sent, all_companies)
        sent_ids = {c.id for _, _, c in sent_hits}
        if sent_ids:
            active_owner_ids = sent_ids
            if company.id in sent_ids:
                selected.append(sent)
        elif company.id in active_owner_ids:
            selected.append(sent)

    return selected if selected else safe_sentences


def _pick_best_quote(sentences: list[str], clean_body: str, sentiment: str) -> str:
    """Pick the most informative exact sentence substring from `clean_body`."""
    if not sentences:
        return clean_body.strip()[:240]

    def _score_sent(s: str) -> int:
        pos, neg = _score_clause(s)
        if sentiment == "mixed":
            return (pos + neg) * 2 + (3 if _CONTRAST_SPLIT.search(s) else 0)
        if sentiment == "positive":
            return pos * 3 - neg
        if sentiment == "negative":
            return neg * 3 - pos
        # Neutral: prefer sentences with actual info rather than boilerplate/table headers
        return len(s.split())

    ranked = sorted(sentences, key=_score_sent, reverse=True)
    for candidate in ranked:
        if candidate and candidate in clean_body:
            return candidate

    # Absolute guarantee: quote must be an exact substring of clean_body.
    safe_text = strip_injection_sentences(clean_body).strip()
    first = split_sentences(safe_text)
    if first and first[0] in clean_body:
        return first[0]
    return clean_body.strip()


def analyze_sentiment_for_company(
    article_id: str,
    clean_headline: str,
    clean_body: str,
    company: Company,
    all_companies: list[Company],
) -> SentimentResult:
    """Compute sentiment strictly for `company` with an exact verbatim body quote."""
    company_sentences = _select_company_sentences(clean_body, company, all_companies)
    scoped_body = " ".join(company_sentences)

    # Check if headline is single-company so we don't leak another company's headline sentiment.
    hl_hits = find_company_mentions_in_text(clean_headline, all_companies)
    hl_ids = {c.id for _, _, c in hl_hits}
    include_hl = (not hl_ids) or (len(hl_ids) == 1 and company.id in hl_ids)
    safe_text = f"{clean_headline}. {scoped_body}" if include_hl else scoped_body

    # Pure denial of rumour/acquisition talk is neutral unless strong extra positive/negative news exists.
    if _DENIAL_NEUTRAL_PATTERN.search(safe_text):
        # Verify it's not paired with a lawsuit/fire/recall/etc.
        if not re.search(r"\b(?:recall|fire|lawsuit|layoff|probe|profit\s+fell|lost\s+a\s+major)\b", safe_text, re.IGNORECASE):
            quote = _pick_best_quote(company_sentences, clean_body, "neutral")
            return SentimentResult(
                company_id=company.id,
                article_id=article_id,
                sentiment="neutral",
                quote=quote,
            )

    # Check contrast structure inside single company sentences (e.g. "sales rose, but profit fell").
    contrast_parts = _CONTRAST_SPLIT.split(scoped_body)
    if len(contrast_parts) >= 2:
        has_pos_clause = any(_score_clause(p)[0] > _score_clause(p)[1] for p in contrast_parts)
        has_neg_clause = any(_score_clause(p)[1] > _score_clause(p)[0] for p in contrast_parts)
        if has_pos_clause and has_neg_clause:
            quote = _pick_best_quote(company_sentences, clean_body, "mixed")
            return SentimentResult(
                company_id=company.id,
                article_id=article_id,
                sentiment="mixed",
                quote=quote,
            )

    pos, neg = _score_clause(safe_text)

    if pos > 0 and neg > 0:
        # Both positive and negative cues present.
        if pos >= neg * 2:
            label = "positive"
        elif neg >= pos * 2:
            label = "negative"
        else:
            label = "mixed"
    elif pos > 0:
        label = "positive"
    elif neg > 0:
        label = "negative"
    else:
        label = "neutral"

    quote = _pick_best_quote(company_sentences, clean_body, label)
    return SentimentResult(
        company_id=company.id,
        article_id=article_id,
        sentiment=label,
        quote=quote,
    )
