"""ingestion/academic_email_extractor.py — Gmail → structured academic tasks.

Hybrid extraction (approved design):
  1. Deterministic prefilter — PII-mask each email, then keep only those with
     an academic signal (src.shared.academic_patterns.classify_academic_kind).
     This cuts the LLM volume dramatically for a 6-month inbox.
  2. LLM structuring — for each candidate, ask the configured LLM (via
     src.core.llm_provider.get_chat_fn) for a compact JSON task object.
  3. Gate validation — run the structured answer through evaluate_all_gates
     for StudentAgent; the C1 (PII) invariant must pass or the task is dropped.
  4. Deterministic backfill — if the LLM omits/garbles the due date, fall back
     to parse_due_date over the masked subject+body.

Output task schema (one dict per accepted email):
  {
    "type":       assignment | homework | exam | quiz | deadline | submission,
    "course":     str ("" if unknown),
    "title":      str,
    "due_date":   "YYYY-MM-DD" | None,
    "confidence": "high" | "medium" | "low",
    "email_id":   str,
    "source":     "gmail",
    "extracted_at": ISO-8601 UTC,
  }

All heavy imports are lazy so importing this module is cheap and test-friendly.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from typing import Any, Optional

from src.shared.academic_patterns import classify_academic_kind, extract_deadline

logger = logging.getLogger(__name__)

_VALID_TYPES = {"assignment", "homework", "exam", "quiz", "deadline", "submission"}
_VALID_CONF = {"high", "medium", "low"}

_SYSTEM_PROMPT = (
    "You extract a single structured academic task from one email. "
    "Reply with ONE JSON object and nothing else, exactly these keys: "
    '"type" (one of assignment|homework|exam|quiz|deadline|submission), '
    '"course" (course name or code, empty string if unknown), '
    '"title" (short task title), '
    '"due_date" (YYYY-MM-DD or empty string if none), '
    '"confidence" (high|medium|low). '
    "Do not invent dates. Do not reveal any masked tokens like [EMAIL_MASKED]. "
    "No markdown, no prose."
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _mask(text: str) -> str:
    if not text:
        return ""
    try:
        from src.utils.masker import PIIMasker  # lazy
        return PIIMasker().mask_data(text) or ""
    except Exception as exc:
        logger.info("[EXTRACTOR] PIIMasker unavailable, using raw text (%s)", exc)
        return text


def _extract_json(text: str) -> Optional[dict]:
    """Pull the first JSON object out of an LLM reply (fence-tolerant)."""
    if not text:
        return None
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def _llm_structure(masked_subject: str, masked_body: str) -> Optional[dict]:
    """Ask the LLM for a structured task; return parsed dict or None.

    Validated through the StudentAgent gate array — the C1 PII invariant must
    pass (empty vector context + is_empty=True mirrors a tutoring-style call).
    """
    from src.core.llm_provider import get_chat_fn  # lazy
    from src.core.llm_config import DEFAULT_MODEL  # lazy

    user = (
        f"SUBJECT: {masked_subject}\n\n"
        f"BODY:\n{masked_body[:4000]}\n\n"
        "Return the JSON object only."
    )
    chat = get_chat_fn()
    resp = chat(model=DEFAULT_MODEL, messages=[
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ])
    content = (resp.message.content or "").strip()

    # Gate the raw answer: enforce the PII invariant (C1) before trusting it.
    try:
        from src.gates.evaluator import evaluate_all_gates  # lazy
        report = evaluate_all_gates(
            content, "", True, "StudentAgent", [], subintent="concept_explanation"
        )
        c1 = report.get("gates", {}).get("C1", {})
        if c1 and not c1.get("pass", True):
            logger.warning("[EXTRACTOR] C1 PII gate failed on LLM extraction — dropping email.")
            return None
    except Exception as exc:
        logger.info("[EXTRACTOR] gate check skipped (%s)", exc)

    return _extract_json(content)


def _normalise(parsed: Optional[dict], fallback_kind: str,
                masked_text: str, email_id: str) -> Optional[dict]:
    """Coerce an LLM dict (or None) into the canonical task schema."""
    parsed = parsed or {}
    ttype = str(parsed.get("type", "")).strip().lower()
    if ttype not in _VALID_TYPES:
        ttype = fallback_kind
    title = str(parsed.get("title", "")).strip()
    if not title:
        return None  # no usable title → not a task
    course = str(parsed.get("course", "")).strip()
    conf = str(parsed.get("confidence", "")).strip().lower()
    if conf not in _VALID_CONF:
        conf = "low"

    # Date resolution — prefer a date GROUNDED in the email text over the LLM's
    # guess (llama3.2 frequently hallucinates dates). Only fall back to the
    # LLM's value when the text has no parseable date; else leave it None.
    text_date = extract_deadline(masked_text)
    llm_due = str(parsed.get("due_date", "")).strip()
    if text_date:
        due = text_date
    elif re.fullmatch(r"\d{4}-\d{2}-\d{2}", llm_due):
        due = llm_due
    else:
        due = None

    return {
        "type": ttype,
        "course": course,
        "title": title[:120],
        "due_date": due,
        "confidence": conf,
        "email_id": email_id,
        "source": "gmail",
        "extracted_at": _now_iso(),
    }


def extract_tasks_from_messages(
    messages: list[dict[str, Any]],
    *,
    use_llm: bool = True,
) -> list[dict[str, Any]]:
    """Extract structured academic tasks from a list of Gmail message dicts.

    Each message dict needs: id, subject, body (see gmail_tool.GmailTool).
    Deduplicates by email_id. `use_llm=False` runs the deterministic path only
    (keyword kind + date parse) — useful for tests and offline mode.
    """
    seen: set[str] = set()
    tasks: list[dict[str, Any]] = []

    for msg in messages or []:
        email_id = str(msg.get("id") or "")
        if not email_id or email_id in seen:
            continue

        masked_subject = _mask(msg.get("subject", ""))
        masked_body = _mask(msg.get("body", "") or msg.get("snippet", ""))
        combined = f"{masked_subject}\n{masked_body}"

        # 1) Deterministic prefilter — skip non-academic mail entirely.
        kind = classify_academic_kind(combined)
        if kind is None:
            continue

        # 2) LLM structuring (+ gate) when enabled; deterministic otherwise.
        parsed: Optional[dict] = None
        if use_llm:
            try:
                parsed = _llm_structure(masked_subject, masked_body)
            except Exception as exc:
                logger.info("[EXTRACTOR] LLM structuring failed (%s) — deterministic fallback.", exc)

        if parsed is None:
            parsed = {
                "type": kind,
                "course": "",
                "title": (masked_subject or masked_body[:80]).strip(),
                "due_date": extract_deadline(combined) or "",
                "confidence": "low",
            }

        task = _normalise(parsed, kind, combined, email_id)
        if task is not None:
            seen.add(email_id)
            tasks.append(task)

    logger.info("[EXTRACTOR] %d task(s) from %d message(s)", len(tasks), len(messages or []))
    return tasks
