"""services/api/intent_llm.py — LLM fallback for intent/subintent classification.

The regex classifier in student_intent.py is fast and deterministic but brittle:
phrasings it doesn't anticipate fall through to the `academic_qa` /
`concept_explanation` defaults. This module is a *fallback* consulted only when
the regex path is unconfident, so the common case stays free and offline.

Safety / cost properties:
  • Gated behind STUDENT_INTENT_LLM=1 (default OFF) — no behaviour change and
    no added latency unless an operator opts in.
  • Output is constrained to the known intent/subintent enums; anything off-menu
    is discarded.
  • Any failure (provider down, bad JSON, timeout) returns None so the caller
    keeps the regex result. This function never raises.
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Optional

logger = logging.getLogger(__name__)

# Allowed labels — must stay in sync with student_intent._INTENTS and the
# subintent set. Kept local (not imported) so this module has no import cycle
# with student_intent.
_VALID_INTENTS = frozenset({
    "study_plan", "exam_prep", "assignment_help", "email_draft",
    "course_memory", "resource_recommendation", "academic_qa",
})
_VALID_SUBINTENTS = frozenset({
    "planning_request", "exam_strategy", "coding_question",
    "resource_request", "concept_explanation",
})

_SYSTEM_PROMPT = (
    "You classify a university student's chat message into exactly one intent "
    "and one subintent. Respond with ONLY a compact JSON object, no prose.\n"
    f"intent must be one of: {sorted(_VALID_INTENTS)}\n"
    f"subintent must be one of: {sorted(_VALID_SUBINTENTS)}\n"
    'Format: {"intent": "...", "subintent": "..."}'
)

_JSON_RE = re.compile(r"\{.*\}", re.S)


def is_enabled() -> bool:
    """True when the LLM fallback is opted in via STUDENT_INTENT_LLM=1."""
    return os.environ.get("STUDENT_INTENT_LLM", "").strip().lower() in {"1", "true", "yes"}


def _model() -> str:
    """Pick a cheap model for classification.

    Honours STUDENT_INTENT_LLM_MODEL when set; otherwise prefers Haiku on the
    Anthropic provider and falls back to the configured DEFAULT_MODEL elsewhere.
    """
    override = os.environ.get("STUDENT_INTENT_LLM_MODEL", "").strip()
    if override:
        return override
    if os.environ.get("LLM_PROVIDER", "ollama").lower() == "anthropic":
        return "claude-haiku-4-5"
    from src.core.llm_config import DEFAULT_MODEL
    return DEFAULT_MODEL


def classify_intent_llm(message: str) -> Optional[dict[str, str]]:
    """Return {"intent", "subintent"} from the LLM, or None on any failure.

    Only call this when the regex classifier is unconfident — it performs a
    network round-trip. Returns None (never raises) so the caller can fall back
    to the regex result.
    """
    if not is_enabled() or not (message or "").strip():
        return None

    try:
        from src.core.llm_provider import get_chat_fn
        chat = get_chat_fn()
        resp = chat(
            model=_model(),
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": message.strip()},
            ],
        )
        raw = (resp.message.content or "").strip()
    except Exception as exc:
        logger.info("intent LLM fallback failed (%s); keeping regex result", exc)
        return None

    m = _JSON_RE.search(raw)
    if not m:
        logger.info("intent LLM returned no JSON object: %r", raw[:120])
        return None
    try:
        parsed = json.loads(m.group())
    except Exception:
        logger.info("intent LLM JSON parse failed: %r", raw[:120])
        return None

    intent = str(parsed.get("intent", "")).strip()
    subintent = str(parsed.get("subintent", "")).strip()
    if intent not in _VALID_INTENTS or subintent not in _VALID_SUBINTENTS:
        logger.info("intent LLM produced off-menu labels: %r/%r", intent, subintent)
        return None

    return {"intent": intent, "subintent": subintent}
