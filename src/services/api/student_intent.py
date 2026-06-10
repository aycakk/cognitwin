"""services/api/student_intent.py — Intent and subintent classification engine.

Extracted from student_agent_routes.py to keep route logic thin.

Public API used by student_agent_routes and tests:
    _classify_intent(message, mode) -> str
    _detect_subintent(message) -> str
    _resolve_output_policy(intent, subintent) -> str
    _SUBINTENT_DEFAULT: str
"""
from __future__ import annotations

import logging
import re
from typing import Optional

logger = logging.getLogger(__name__)

_INTENTS = {
    "study_plan", "exam_prep", "assignment_help", "email_draft",
    "course_memory", "resource_recommendation", "academic_qa",
}

# Map UI mode tab → intent. Modes that don't dictate intent fall through to
# keyword-based detection on the user message.
_MODE_TO_INTENT: dict[str, str] = {
    "study_plan":           "study_plan",
    "exam_prep":            "exam_prep",
    "exam_focus":           "exam_prep",       # legacy alias
    "assignment_help":      "assignment_help",
    "email_draft":          "email_draft",
    "course_memory":        "course_memory",
    "footprint_explorer":   "course_memory",   # legacy alias
    "resources":            "resource_recommendation",
}

# Modes that explicitly defer to keyword classification on the message body.
# Listed for documentation: any mode not in `_MODE_TO_INTENT` falls through to
# the keyword path, but naming these makes the contract obvious — task buttons
# pin the intent, view buttons (and the bare "Ask a question" button) let the
# message decide.
_KEYWORD_FALLBACK_MODES: set[str] = {"ask", "dashboard", "validation"}

# Keyword cues for free-text classification (case-insensitive).
_INTENT_KEYWORDS: list[tuple[str, re.Pattern]] = [
    ("email_draft",
     re.compile(r"\b(email|e-?mail|e-?posta|mail\s+at|draft|write\s+a\s+mail|hocaya\s+mail)\b", re.I)),
    ("assignment_help",
     re.compile(r"\b(assignment|homework|ödev|teslim|submit\s+by|essay|report\s+due)\b", re.I)),
    ("exam_prep",
     re.compile(r"\b(exam|midterm|final|quiz|sınav|vize|bütünleme)\b", re.I)),
    ("study_plan",
     re.compile(r"\b(study\s+plan|schedule|weekly|daily|plan\s+my|haftalık|günlük|çalışma\s+plan)\b", re.I)),
    ("resource_recommendation",
     re.compile(r"\b(resource|link|book|video|reading|tutorial|kaynak|kitap)\b", re.I)),
    ("course_memory",
     re.compile(r"\b(footprint|course\s+memory|recent\s+course|history|geçmiş|son\s+ders)\b", re.I)),
]


def _classify_intent_traced(message: str, mode: Optional[str]) -> tuple[str, bool]:
    """Pick a single intent, reporting whether the choice was confident.

    Returns (intent, matched). `matched` is True when a task-mode button or a
    keyword rule fired; False when the message fell through to the
    `academic_qa` default — the signal the hybrid layer uses to decide whether
    to consult the LLM fallback.
    """
    if mode and mode in _MODE_TO_INTENT:
        return _MODE_TO_INTENT[mode], True
    # `mode in _KEYWORD_FALLBACK_MODES` or unset/unknown → keyword fallback.
    text = message or ""
    for intent, rx in _INTENT_KEYWORDS:
        if rx.search(text):
            return intent, True
    return "academic_qa", False


def _classify_intent(message: str, mode: Optional[str]) -> str:
    """Pick a single intent.

    Task-mode buttons (in `_MODE_TO_INTENT`) dominate — the selected button
    pins the intent regardless of what the student typed. View/ask modes
    (`ask`, `dashboard`, `validation`) defer to keyword classification.
    """
    return _classify_intent_traced(message, mode)[0]


# ── Subintent detection ───────────────────────────────────────────────────────
# A second classification pass that runs on the *message text* regardless of
# the workspace mode. This separates what the student is working toward (mode /
# intent) from what they are asking right now (subintent), so that a conceptual
# question inside Exam Prep returns an explanation, not a planner.
#
# Ordering matters: more specific planful subintents are checked first so that
# a query containing both planning and concept signals (e.g. "ne zaman ve nasıl
# kullanılır") resolves to the planful side, not the generic explanation side.

_SUBINTENT_KEYWORDS: list[tuple[str, re.Pattern]] = [
    ("planning_request",
     re.compile(
         r"\b(study\s+plan|schedule|haftalık|günlük|plan\s+my|ne\s+zaman"
         r"|how\s+many\s+days|kaç\s+gün|çalışma\s+program|takvim)\b",
         re.I,
     )),
    ("exam_strategy",
     re.compile(
         # neye\s+çalış\w* consumes the full Turkish word (e.g. çalışmalıyım)
         # so the trailing \b lands after the word, not mid-word.
         r"\b(what\s+to\s+study|neye\s+çalış\w*|high.yield|important\s+topics"
         r"|odaklan|focus\s+on|öncelik|konu\s+önem|hangi\s+konular)\b",
         re.I,
     )),
    ("coding_question",
     re.compile(
         r"\b(kod|code|implement|syntax|hata|error|debug|örnek\s+ver|example"
         r"|nasıl\s+yazılır|write\s+a\s+function|write\s+code)\b",
         re.I,
     )),
    ("resource_request",
     re.compile(
         r"\b(resource|kaynak|book|kitap|video|link|where\s+can\s+I"
         r"|nereden\s+bulabilirim|tutorial|okuma\s+listesi)\b",
         re.I,
     )),
    ("concept_explanation",
     re.compile(
         r"\b(nedir|what\s+is|explain|nasıl\s+çalışır|tanımla|ne\s+demek"
         r"|define|difference\s+between|farkı\s+ne|anlat|açıkla|ne\s+anlama)\b",
         re.I,
     )),
]

# Safe fallback: never triggers a planner from an ambiguous message.
_SUBINTENT_DEFAULT = "concept_explanation"


def _detect_subintent_traced(message: str) -> tuple[str, bool]:
    """Classify the current ask, reporting whether a rule fired.

    Returns (subintent, matched). `matched` is False when the message fell
    through to the ``concept_explanation`` default.
    """
    text = message or ""
    for subintent, rx in _SUBINTENT_KEYWORDS:
        if rx.search(text):
            return subintent, True
    return _SUBINTENT_DEFAULT, False


def _detect_subintent(message: str) -> str:
    """Classify *what the student is asking right now* inside any workspace.

    Returns one of: ``planning_request``, ``exam_strategy``,
    ``coding_question``, ``resource_request``, ``concept_explanation``.
    Falls back to ``concept_explanation`` — the safest minimum that never
    generates schedule blocks or checklists.
    """
    return _detect_subintent_traced(message)[0]


# ── Output policy dispatch ────────────────────────────────────────────────────
# Maps (workspace_intent, subintent) → output_policy string consumed by
# _build_student_output.  A wildcard key ("*", subintent) covers workspaces
# not explicitly listed; the final fallback is "explanation".

_OUTPUT_POLICY: dict[tuple[str, str], str] = {
    # exam_prep workspace
    ("exam_prep",   "planning_request"):    "planner",
    ("exam_prep",   "exam_strategy"):       "strategy",
    ("exam_prep",   "concept_explanation"): "explanation",
    ("exam_prep",   "coding_question"):     "coding",
    ("exam_prep",   "resource_request"):    "resources",
    # study_plan workspace
    ("study_plan",  "planning_request"):    "planner",
    ("study_plan",  "exam_strategy"):       "strategy",
    ("study_plan",  "concept_explanation"): "explanation",
    ("study_plan",  "coding_question"):     "coding",
    ("study_plan",  "resource_request"):    "resources",
    # assignment_help workspace
    ("assignment_help", "coding_question"):     "coding",
    ("assignment_help", "concept_explanation"): "explanation",
    ("assignment_help", "planning_request"):    "planner",
    ("assignment_help", "resource_request"):    "resources",
    # wildcards — any other workspace follows subintent directly
    ("*", "planning_request"):    "planner",
    ("*", "exam_strategy"):       "strategy",
    ("*", "concept_explanation"): "explanation",
    ("*", "coding_question"):     "coding",
    ("*", "resource_request"):    "resources",
}


def _resolve_output_policy(intent: str, subintent: str) -> str:
    """Return the output policy for a given (intent, subintent) pair."""
    return (
        _OUTPUT_POLICY.get((intent, subintent))
        or _OUTPUT_POLICY.get(("*", subintent))
        or "explanation"
    )


# ── Hybrid classification (regex fast-path + optional LLM fallback) ────────────
# The regex path stays authoritative for confident matches. The LLM is consulted
# ONLY when the message fell through to a default label AND the fallback is
# opted in (STUDENT_INTENT_LLM=1). A task-mode button always pins the intent —
# the LLM may then refine only the subintent the regex was unsure about.

def classify_message(message: str, mode: Optional[str]) -> tuple[str, str]:
    """Return (intent, subintent), using the LLM fallback when regex is unconfident.

    Pure-regex behaviour is preserved when the fallback is disabled (the
    default) or when both labels matched a rule — so existing callers and tests
    see no change unless an operator opts in.
    """
    intent, intent_matched = _classify_intent_traced(message, mode)
    subintent, sub_matched = _detect_subintent_traced(message)
    mode_pinned = bool(mode and mode in _MODE_TO_INTENT)
    source = "regex"

    if not (intent_matched and sub_matched):
        try:
            from src.services.api.intent_llm import classify_intent_llm, is_enabled
            if is_enabled():
                llm = classify_intent_llm(message)
                if llm:
                    source = "llm"
                    # Respect an explicit task-mode button for intent; only let
                    # the LLM override the parts the regex was unsure about.
                    if not mode_pinned and not intent_matched:
                        intent = llm["intent"]
                    if not sub_matched:
                        subintent = llm["subintent"]
        except Exception as exc:  # pragma: no cover - defensive
            logger.info("hybrid intent fallback skipped (%s)", exc)

    logger.info(
        "[INTENT] source=%s intent=%s subintent=%s mode=%r "
        "regex_intent_matched=%s regex_sub_matched=%s",
        source, intent, subintent, mode, intent_matched, sub_matched,
    )
    return intent, subintent

