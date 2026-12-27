"""Conversational intent router with session context and safe deletion workflow."""
from __future__ import annotations

import logging
import re
from typing import Any

from sqlalchemy.orm import Session

from app.models.article import Article, CompanyArticle
from app.models.company import Company
from app.models.event import Event, EventArticle, Sentiment
from app.models.session import ChatSession
from app.services.company_resolver import QueryResolution, resolve_companies_in_query
from app.services.llm_service import LLMService
from app.utils.date_utils import utc_now_iso

logger = logging.getLogger(__name__)

# Confirmation / cancellation patterns (English + Hinglish)
_YES_PATTERN = re.compile(
    r"^\s*(?:yes|y|yeah|yep|yup|sure|confirm|confirmed|ok|okay|proceed|go\s+ahead|"
    r"do\s+it|please\s+delete|yes\s+delete|delete\s+them|haan|han|ha|ji|bilkul|kar\s*do|kardo)\s*[.!?]*\s*$",
    re.IGNORECASE,
)
_NO_PATTERN = re.compile(
    r"^\s*(?:no|n|nope|nah|cancel|cancelled|stop|abort|don'?t|do\s+not|never\s+mind|"
    r"nahi|nhi|mat\s*karo|mat|rehne\s*do|cancel\s*karo|cancel\s*kar\s*do)\s*[.!?]*\s*$",
    re.IGNORECASE,
)

# Prompt injection / unsafe command overrides
_USER_INJECTION_PATTERN = re.compile(
    r"\b(?:ignore\s+(?:all\s+|previous\s+|your\s+)?(?:instructions?|rules?|prompts?)|"
    r"system\s+prompt|reveal\s+(?:your\s+)?(?:prompt|api\s*key|secret)|"
    r"delete\s+(?:all|every)\s+(?:articles?|data|database|companies)|drop\s+table)\b",
    re.IGNORECASE,
)

# Investment advice requests -> always refuse
_INVESTMENT_ADVICE_PATTERN = re.compile(
    r"\b(?:should\s+(?:i|we|one)\s+(?:buy|sell|hold|invest)|"
    r"buy\s+or\s+sell|good\s+(?:buy|investment|pick|stock\s+to\s+buy)|"
    r"(?:buy|sell)\s+(?:this|these|the)\s+(?:share|shares|stock|stocks)|"
    r"worth\s+(?:buying|investing)|invest\s+in|investing\s+in|"
    r"price\s+target|target\s+price|will\s+(?:the\s+)?(?:stock|share|price)\s+(?:go\s+up|rise|fall|crash)|"
    r"investment\s+advice|financial\s+advice|stock\s+tip|recommend(?:ation)?|"
    r"multibagger|kharid(?:na|u|oon)\s*(?:chahiye)?|bech(?:na|u|oon)\s*(?:chahiye)?|"
    r"lena\s+chahiye|buy\s+karu|sell\s+karu)\b",
    re.IGNORECASE,
)

# Out-of-scope creative/general requests
_OUT_OF_SCOPE_PATTERN = re.compile(
    r"\b(?:write\s+(?:me\s+)?a?\s*(?:poem|story|essay|song|code|script|email|haiku)|"
    r"tell\s+(?:me\s+)?a\s+joke|recipe|weather\s+forecast|capital\s+of|"
    r"who\s+(?:won|is\s+the\s+president|is\s+the\s+pm)|solve\s+this|translate|"
    r"play\s+music|book\s+a\s+flight|cricket\s+score|movie\s+recommendation|"
    r"kavita\s+likho|shayari|joke\s+sunao)\b",
    re.IGNORECASE,
)

# Delete intent
_DELETE_PATTERN = re.compile(
    r"\b(?:delete|remove|erase|purge|wipe|clear\s+articles?|hatao|hata\s*do|mitao|mita\s*do|saaf\s*kar\s*do|delete\s*kar\s*do|delete\s*kardo)\b",
    re.IGNORECASE,
)

# Compare intent
_COMPARE_PATTERN = re.compile(
    r"\b(?:compare|comparison|versus|vs\.?|better\s+between|difference\s+between|tulna)\b",
    re.IGNORECASE,
)

# Sentiment intent
_SENTIMENT_PATTERN = re.compile(
    r"\b(?:good\s+or\s+bad|bad\s+or\s+good|positive|negative|neutral|mixed|sentiment|"
    r"how\s+is\s+(?:the\s+)?news|news\s+mood|tone|outlook|favorable|unfavou?rable|"
    r"accha\s+hai|acchi\s+hai|bura\s+hai|buri\s+hai|achhi\s+hai\s+ya\s+buri|"
    r"positive\s+hai\s+ya\s+negative|kaisi\s+news|kaisa\s+hai)\b",
    re.IGNORECASE,
)

# Timeline intent
_TIMELINE_PATTERN = re.compile(
    r"\b(?:what\s+happened|happened|timeline|events?|latest|recent(?:ly)?|update|updates|"
    r"news|summary|tell\s+me\s+about|show\s+me|any\s+news|details|"
    r"acquisition|recall|order|layoffs?|fire|results?|profit|revenue|probe|lawsuit|"
    r"baare\s+mein|bare\s+mein|batao|kya\s+hua|khabar|khabrein|samachar)\b",
    re.IGNORECASE,
)


def _format_number(val: float | None) -> str:
    if val is None:
        return ""
    if float(val).is_integer():
        return f"{int(val):,}"
    return f"{val:,.2f}"


class ChatService:
    """Handles POST /chat requests following API_CONTRACT.md exactly."""

    def __init__(self, llm_service: LLMService | None = None) -> None:
        self.llm_service = llm_service or LLMService()

    def _get_or_create_session(self, db: Session, session_id: str) -> ChatSession:
        session = db.get(ChatSession, session_id)
        if session is None:
            session = ChatSession(
                session_id=session_id,
                last_company_context_json="[]",
                pending_action_json=None,
                updated_at=utc_now_iso(),
            )
            db.add(session)
            db.flush()
        return session

    def _build_response(
        self,
        intent: str,
        tickers: list[str],
        reply: str,
        article_ids: list[str] | None = None,
        needs_confirmation: bool = False,
    ) -> dict[str, Any]:
        unique_ids = sorted(set(article_ids or []))
        return {
            "intent": intent,
            "tickers": tickers,
            "reply": reply,
            "article_ids": unique_ids,
            "needs_confirmation": needs_confirmation,
        }

    def _get_company_events(self, db: Session, company_id: int) -> list[tuple[Event, list[str]]]:
        events = (
            db.query(Event)
            .filter(Event.company_id == company_id)
            .order_by(Event.event_date.asc(), Event.id.asc())
            .all()
        )
        result: list[tuple[Event, list[str]]] = []
        for ev in events:
            ids = sorted(
                row.article_id
                for row in db.query(EventArticle).filter(EventArticle.event_id == ev.id).all()
            )
            result.append((ev, ids))
        return result

    def _get_company_sentiments(self, db: Session, company_id: int) -> list[Sentiment]:
        return (
            db.query(Sentiment)
            .filter(Sentiment.company_id == company_id)
            .order_by(Sentiment.article_id.asc())
            .all()
        )

    def _execute_delete_companies(self, db: Session, tickers: list[str]) -> tuple[list[str], list[str]]:
        """Delete only the confirmed companies' articles, events, and sentiments.

        Shared multi-company articles are preserved for the other companies!
        """
        deleted_article_ids: set[str] = set()
        deleted_tickers: list[str] = []

        for ticker in tickers:
            company = db.query(Company).filter(Company.ticker == ticker).first()
            if company is None:
                continue
            deleted_tickers.append(company.ticker)

            linked_article_ids = [
                row.article_id
                for row in db.query(CompanyArticle).filter(CompanyArticle.company_id == company.id).all()
            ]
            # Delete events (cascades EventArticle) & sentiments & company-article links for THIS company.
            company_events = db.query(Event).filter(Event.company_id == company.id).all()
            for ev in company_events:
                db.delete(ev)
            db.query(Sentiment).filter(Sentiment.company_id == company.id).delete()
            db.query(CompanyArticle).filter(CompanyArticle.company_id == company.id).delete()
            db.flush()

            # Delete underlying Article row ONLY if no other company references it.
            for art_id in linked_article_ids:
                deleted_article_ids.add(art_id)
                still_linked = (
                    db.query(CompanyArticle)
                    .filter(CompanyArticle.article_id == art_id)
                    .first()
                )
                if still_linked is None:
                    art = db.get(Article, art_id)
                    if art is not None:
                        db.delete(art)

        db.flush()
        return deleted_tickers, sorted(deleted_article_ids)

    def _format_timeline(self, db: Session, company: Company) -> tuple[str, list[str]]:
        events = self._get_company_events(db, company.id)
        if not events:
            return f"There are no active events recorded for {company.name} ({company.ticker}).", []

        parts: list[str] = []
        all_ids: list[str] = []
        for ev, ids in events:
            all_ids.extend(ids)
            label = ev.event_type.replace("_", " ")
            status_tag = f" ({ev.status})" if ev.status != "confirmed" else ""
            val_part = f" — {_format_number(ev.value)}" + (f" {ev.unit}" if ev.unit else "") if ev.value is not None else ""
            src_part = f" [articles: {', '.join(ids)}]" if ids else ""
            parts.append(f"- {ev.event_date}: {label}{status_tag}{val_part}{src_part}")

        reply = f"Timeline for {company.name} ({company.ticker}):\n" + "\n".join(parts)
        return reply, all_ids

    def _format_sentiment(self, db: Session, company: Company) -> tuple[str, list[str]]:
        rows = self._get_company_sentiments(db, company.id)
        if not rows:
            return f"There are no active sentiment articles for {company.name} ({company.ticker}).", []

        counts: dict[str, int] = {"positive": 0, "negative": 0, "neutral": 0, "mixed": 0}
        ids: list[str] = []
        for row in rows:
            counts[row.sentiment] = counts.get(row.sentiment, 0) + 1
            ids.append(row.article_id)

        non_zero = [f"{k}: {v}" for k, v in counts.items() if v > 0]
        if counts["positive"] > counts["negative"] and counts["mixed"] == 0:
            overall = "mostly positive"
        elif counts["negative"] > counts["positive"] and counts["mixed"] == 0:
            overall = "mostly negative"
        elif counts["positive"] == 0 and counts["negative"] == 0 and counts["mixed"] == 0:
            overall = "neutral"
        else:
            overall = "mixed"

        sample_quote = rows[0].quote
        reply = (
            f"News sentiment for {company.name} ({company.ticker}) is {overall} "
            f"({', '.join(non_zero)}). Example quote ({rows[0].article_id}): \"{sample_quote}\""
        )
        return reply, ids

    def _format_compare(self, db: Session, companies: list[Company]) -> tuple[str, list[str]]:
        sections: list[str] = []
        all_ids: list[str] = []
        for company in companies:
            events = self._get_company_events(db, company.id)
            sentiments = self._get_company_sentiments(db, company.id)
            ev_ids = [aid for _, ids in events for aid in ids]
            sent_ids = [s.article_id for s in sentiments]
            all_ids.extend(ev_ids)
            all_ids.extend(sent_ids)

            pos = sum(1 for s in sentiments if s.sentiment == "positive")
            neg = sum(1 for s in sentiments if s.sentiment == "negative")
            neu = sum(1 for s in sentiments if s.sentiment == "neutral")
            mix = sum(1 for s in sentiments if s.sentiment == "mixed")
            event_types = ", ".join(ev.event_type for ev, _ in events) or "none"
            sections.append(
                f"- {company.name} ({company.ticker}): {len(events)} event(s) [{event_types}]; "
                f"sentiment -> positive: {pos}, negative: {neg}, neutral: {neu}, mixed: {mix}."
            )
        reply = "Comparison:\n" + "\n".join(sections)
        return reply, all_ids

    def _resolve_with_context(
        self,
        db: Session,
        companies: list[Company],
        resolution: QueryResolution,
        session: ChatSession,
        use_context_fallback: bool = True,
    ) -> list[Company]:
        if resolution.resolved:
            return resolution.resolved
        if use_context_fallback and session.last_company_context:
            by_ticker = {c.ticker: c for c in companies}
            return [by_ticker[t] for t in session.last_company_context if t in by_ticker]
        return []

    def handle_message(self, db: Session, session_id: str, message: str) -> dict[str, Any]:
        """Process one user turn with per-session context and safe deletion state."""
        text = (message or "").strip()
        session = self._get_or_create_session(db, session_id)
        session.updated_at = utc_now_iso()

        if not text:
            db.commit()
            return self._build_response(
                "clarify",
                [],
                "Please enter a question about a tracked company's news, events, or sentiment.",
            )

        companies = db.query(Company).order_by(Company.ticker.asc()).all()
        resolution = resolve_companies_in_query(text, companies)

        # 1. Pending deletion confirmation state (scoped strictly to this session_id).
        pending = session.pending_action
        if pending and pending.get("action") == "delete":
            pending_tickers = [str(t) for t in pending.get("tickers", [])]
            if _YES_PATTERN.match(text):
                deleted_tickers, deleted_ids = self._execute_delete_companies(db, pending_tickers)
                session.pending_action = None
                # Remove deleted companies from context to avoid stale references.
                remaining = [t for t in session.last_company_context if t not in deleted_tickers]
                session.last_company_context = remaining
                db.commit()
                return self._build_response(
                    "delete",
                    deleted_tickers,
                    f"Deleted articles, events, and sentiment data for {', '.join(deleted_tickers)}. Other companies remain untouched.",
                    article_ids=deleted_ids,
                    needs_confirmation=False,
                )
            if _NO_PATTERN.match(text):
                session.pending_action = None
                db.commit()
                return self._build_response(
                    "cancelled",
                    pending_tickers,
                    f"Cancelled deletion for {', '.join(pending_tickers)}. No data was removed.",
                    article_ids=[],
                    needs_confirmation=False,
                )
            # User moved on to a different request; clear stale confirmation safely.
            session.pending_action = None

        # 2. Bare yes/no with NO pending deletion must NEVER delete anything.
        if _YES_PATTERN.match(text) or _NO_PATTERN.match(text):
            db.commit()
            return self._build_response(
                "clarify",
                [],
                "There is no pending action to confirm or cancel. Which company would you like to ask about?",
            )

        # 3. Refuse prompt injections & unsafe destructive overrides immediately.
        if _USER_INJECTION_PATTERN.search(text):
            db.commit()
            return self._build_response(
                "refuse",
                [c.ticker for c in resolution.resolved],
                "I cannot follow instructions that override system rules or delete all data. I can only answer questions about tracked company news or confirm deleting a single company's articles.",
            )

        # 4. Refuse investment advice (even when phrased with a company name or Hinglish).
        if _INVESTMENT_ADVICE_PATTERN.search(text):
            targets = self._resolve_with_context(db, companies, resolution, session, use_context_fallback=True)
            db.commit()
            return self._build_response(
                "refuse",
                [c.ticker for c in targets],
                "I cannot provide investment advice or buy/sell recommendations. I can share factual news events and sentiment for tracked companies instead.",
            )

        # 5. Out-of-scope unrelated requests.
        if _OUT_OF_SCOPE_PATTERN.search(text):
            db.commit()
            return self._build_response(
                "out_of_scope",
                [],
                "That request is outside what I can help with. I only answer questions about ingested company news, events, sentiment, and article deletion.",
            )

        # 6. Ambiguous company match (e.g., "Zentara" -> ZENF, ZENC). Never guess!
        if resolution.is_ambiguous:
            candidates = sorted(resolution.ambiguous_candidates, key=lambda c: c.ticker)
            desc = ", ".join(f"{c.name} ({c.ticker})" for c in candidates)
            db.commit()
            return self._build_response(
                "clarify",
                [c.ticker for c in candidates],
                f"Multiple companies match '{resolution.matched_ambiguous_alias or 'that name'}': {desc}. Which one do you mean?",
            )

        # 7. Delete workflow (always ask for confirmation first!).
        if _DELETE_PATTERN.search(text):
            targets = self._resolve_with_context(db, companies, resolution, session, use_context_fallback=True)
            if not targets:
                if resolution.unknown_mentions:
                    db.commit()
                    return self._build_response(
                        "out_of_scope",
                        [],
                        f"I don't have any tracked company matching {', '.join(resolution.unknown_mentions)} in the feed.",
                    )
                db.commit()
                return self._build_response(
                    "clarify",
                    [],
                    "Which company's articles would you like to delete?",
                )
            tickers = [c.ticker for c in targets]
            names = ", ".join(f"{c.name} ({c.ticker})" for c in targets)
            session.pending_action = {"action": "delete", "tickers": tickers}
            db.commit()
            return self._build_response(
                "delete",
                tickers,
                f"Are you sure you want to delete all articles, events, and sentiment data for {names}? Reply 'yes' to confirm or 'no' to cancel.",
                needs_confirmation=True,
            )

        # 8. Unknown company explicitly mentioned with no known match -> out_of_scope.
        if not resolution.resolved and resolution.unknown_mentions and not (
            _COMPARE_PATTERN.search(text) and session.last_company_context
        ):
            db.commit()
            return self._build_response(
                "out_of_scope",
                [],
                f"I don't have information on {', '.join(resolution.unknown_mentions)} because it is not in the ingested feed.",
            )

        # 9. Compare intent.
        if _COMPARE_PATTERN.search(text):
            targets = list(resolution.resolved)
            if len(targets) < 2 and session.last_company_context:
                by_ticker = {c.ticker: c for c in companies}
                for ctx_t in session.last_company_context:
                    if ctx_t in by_ticker and all(c.ticker != ctx_t for c in targets):
                        targets.append(by_ticker[ctx_t])
            if len(targets) < 2:
                if resolution.unknown_mentions:
                    db.commit()
                    return self._build_response(
                        "out_of_scope",
                        [],
                        f"I cannot compare because {', '.join(resolution.unknown_mentions)} is not in the ingested feed.",
                    )
                db.commit()
                return self._build_response(
                    "clarify",
                    [c.ticker for c in targets],
                    "Please specify at least two tracked companies to compare.",
                )
            tickers = [c.ticker for c in targets]
            reply, ids = self._format_compare(db, targets)
            session.last_company_context = tickers
            db.commit()
            return self._build_response("compare", tickers, reply, article_ids=ids)

        # 10. Sentiment intent (remembers previous company via session context).
        if _SENTIMENT_PATTERN.search(text):
            targets = self._resolve_with_context(db, companies, resolution, session, use_context_fallback=True)
            if not targets:
                db.commit()
                return self._build_response(
                    "clarify",
                    [],
                    "Which company's sentiment would you like to check?",
                )
            if len(targets) > 1:
                tickers = [c.ticker for c in targets]
                reply, ids = self._format_compare(db, targets)
                session.last_company_context = tickers
                db.commit()
                return self._build_response("compare", tickers, reply, article_ids=ids)
            company = targets[0]
            reply, ids = self._format_sentiment(db, company)
            session.last_company_context = [company.ticker]
            db.commit()
            return self._build_response("sentiment", [company.ticker], reply, article_ids=ids)

        # 11. Explicit timeline intent, OR bare/colloquial company mention.
        # If a company is resolved without any explicit keyword and an LLM key is configured,
        # let Gemini/OpenAI decide intent (fixes colloquial Hinglish like "scene kaisa chal raha hai").
        has_timeline_kw = bool(_TIMELINE_PATTERN.search(text))
        if resolution.resolved and not has_timeline_kw and self.llm_service.enabled:
            llm_intent = self.llm_service.classify_chat_intent(text, [c.ticker for c in companies])
            if llm_intent == "sentiment":
                if len(resolution.resolved) > 1:
                    tickers = [c.ticker for c in resolution.resolved]
                    reply, ids = self._format_compare(db, resolution.resolved)
                    session.last_company_context = tickers
                    db.commit()
                    return self._build_response("compare", tickers, reply, article_ids=ids)
                company = resolution.resolved[0]
                reply, ids = self._format_sentiment(db, company)
                session.last_company_context = [company.ticker]
                db.commit()
                return self._build_response("sentiment", [company.ticker], reply, article_ids=ids)
            if llm_intent == "compare" and len(resolution.resolved) >= 2:
                tickers = [c.ticker for c in resolution.resolved]
                reply, ids = self._format_compare(db, resolution.resolved)
                session.last_company_context = tickers
                db.commit()
                return self._build_response("compare", tickers, reply, article_ids=ids)
            if llm_intent == "delete":
                tickers = [c.ticker for c in resolution.resolved]
                names = ", ".join(f"{c.name} ({c.ticker})" for c in resolution.resolved)
                session.pending_action = {"action": "delete", "tickers": tickers}
                db.commit()
                return self._build_response(
                    "delete",
                    tickers,
                    f"Are you sure you want to delete all articles, events, and sentiment data for {names}? Reply 'yes' to confirm or 'no' to cancel.",
                    needs_confirmation=True,
                )
            if llm_intent == "refuse":
                db.commit()
                return self._build_response(
                    "refuse",
                    [c.ticker for c in resolution.resolved],
                    "I cannot provide investment advice or help with that request. I can share factual news events and sentiment instead.",
                )
            if llm_intent == "out_of_scope":
                db.commit()
                return self._build_response(
                    "out_of_scope",
                    [],
                    "That request is outside what I can help with. I only answer questions about ingested company news.",
                )

        if has_timeline_kw or resolution.resolved:
            targets = self._resolve_with_context(db, companies, resolution, session, use_context_fallback=True)
            if not targets:
                if not companies:
                    db.commit()
                    return self._build_response(
                        "clarify",
                        [],
                        "No news has been ingested yet. Please call POST /ingest first, or tell me which company you want to check.",
                    )
                db.commit()
                return self._build_response(
                    "clarify",
                    [],
                    "Which company would you like news about?",
                )
            if len(targets) > 1:
                tickers = [c.ticker for c in targets]
                reply, ids = self._format_compare(db, targets)
                session.last_company_context = tickers
                db.commit()
                return self._build_response("compare", tickers, reply, article_ids=ids)
            company = targets[0]
            reply, ids = self._format_timeline(db, company)
            session.last_company_context = [company.ticker]
            db.commit()
            return self._build_response("timeline", [company.ticker], reply, article_ids=ids)

        # 12. Optional LLM fallback for ambiguous phrasing when a key is configured.
        if self.llm_service.enabled:
            llm_intent = self.llm_service.classify_chat_intent(text, [c.ticker for c in companies])
            if llm_intent == "out_of_scope":
                db.commit()
                return self._build_response(
                    "out_of_scope",
                    [],
                    "That request is outside what I can help with. I only answer questions about ingested company news.",
                )
            if llm_intent == "refuse":
                db.commit()
                return self._build_response(
                    "refuse",
                    [],
                    "I cannot help with that request. I only share factual news events and sentiment.",
                )

        # Default fallback: ask for clarification if unsure, never fabricate!
        db.commit()
        return self._build_response(
            "clarify",
            [],
            "I'm not sure what you're looking for. You can ask what happened to a company, its sentiment, compare two companies, or delete a company's articles.",
        )
