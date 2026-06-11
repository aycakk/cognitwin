"""services/api/student_output_builder.py — Student output composers and builders.

Extracted from student_agent_routes.py.

Public API used by student_agent_routes and tests:
    _build_study_output(...)
    _build_why(...)
    _empty_student_output(intent, subintent) -> dict
    _compose_study_plan(...)
    _compose_exam_prep(...)
    _compose_assignment_help(...)
    _compose_resources(...)
    _compose_course_memory(...)
    _compose_academic_qa(...)
    _compose_email_draft(...)
    _build_student_output(...)
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from src.ingestion.persona_profiler import PersonaProfile

from src.services.api.student_formatter import (
    GATE_LABELS,
    GATE_FAIL_GUIDANCE,
    _RX_COURSE,
    _RX_FOOTPRINT_EVENT,
    _sanitize_str,
    _sanitize_student_output,
    _is_live_footprint_event_source,
)
from src.services.api.student_intent import (
    _detect_subintent,
    _resolve_output_policy,
)

_TOPIC_BLOCKLIST: set[str] = {
    "course", "exam", "result", "vector memory", "ontology", "memory",
    "ontoloji", "sınav", "ders", "sonuç", "blindspot", "person", "agent",
    "role", "footprint",
}
_TR_MONTHS: set[str] = {
    "ocak", "şubat", "mart", "nisan", "mayıs", "haziran",
    "temmuz", "ağustos", "eylül", "ekim", "kasım", "aralık",
}
_RX_DATE_FRAGMENT = re.compile(
    r"^\s*(?:\d{1,2}\s+\S+|\S+\s+\d{1,2}|\d{4}-\d{2}-\d{2}|\d{1,2}[./]\d{1,2}(?:[./]\d{2,4})?)\s*$",
    re.U,
)
_ACADEMIC_KEYWORDS: list[str] = [
    # ── English originals ──────────────────────────────────────────────────
    "Newton", "thermodynamics", "friction", "momentum", "energy",
    "midterm", "final exam", "quiz", "lab", "assignment", "homework",
    "weekly report", "chapter", "problem set", "derivative", "integral",
    "matrix", "algorithm", "complexity",
    # ── Turkish equivalents ────────────────────────────────────────────────
    # Without these, _promote_academic_keywords always returns [] for Turkish
    # LLM answers, triggering the "0 topics grounded" fallback every time.
    "algoritma", "karmaşıklık", "matris", "türev", "integral",
    "ödev", "vize", "sınav", "lab", "haftalık rapor",
    "bölüm", "problem seti", "sürtünme", "momentum", "enerji",
    "termodinamik", "pointer", "döngü", "fonksiyon", "dizi", "liste",
    "sıralama", "arama", "özyineleme", "nesne", "sınıf", "miras",
    "bellek", "yığın", "kuyruk", "grafik", "ağaç", "hash",
    "dinamik programlama", "böl ve fethet", "açgözlü algoritma",
]

# Sentence (or short paragraph) the StudentAgent emits when memory empty.
_NO_MEMORY_PHRASE = "Bunu hafızamda bulamadım."
_FALLBACK_NOTE = "I found related memory records, but some details may be incomplete."
def _is_blocked_topic(token: str) -> bool:
    """True if `token` is a generic word, month, or pure date fragment."""
    if not token:
        return True
    t = token.strip()
    if len(t) < 2:
        return True
    if t.isdigit():
        return True
    low = t.lower()
    if low in _TOPIC_BLOCKLIST:
        return True
    if low in _TR_MONTHS:
        return True
    if _RX_DATE_FRAGMENT.match(t):
        return True
    # Filter "Şubat 09", "09 Mart", etc. (month + number combos).
    parts = [p.lower() for p in re.split(r"\s+", t) if p]
    if any(p in _TR_MONTHS for p in parts):
        return True
    return False


def _promote_academic_keywords(text: str) -> list[str]:
    """Return academic-keyword hits (case-insensitive) in their canonical form."""
    if not text:
        return []
    found: list[str] = []
    seen: set[str] = set()
    for kw in _ACADEMIC_KEYWORDS:
        if re.search(r"\b" + re.escape(kw) + r"\b", text, re.I):
            key = kw.lower()
            if key not in seen:
                seen.add(key)
                found.append(kw)
    return found


def _build_study_output(
    answer: str,
    sources: list[dict[str, Any]],
    ontology: dict[str, Any],
    footprint: dict[str, Any],
    confidence: str,
    persona: Optional["PersonaProfile"] = None,
) -> dict[str, Any]:
    """Rule-based study-output extractor (no extra LLM call).

    Pipeline:
      1. Promote real academic keywords found in the answer / ontology blocks.
      2. Add course codes from source cards (after blocklist filter).
      3. Drop any tokens in `_TOPIC_BLOCKLIST`, Turkish month names, or
         pure date fragments.
      4. Cap at 5; build student-actionable next steps from a phrase template.
    """
    blocks_text = " ".join(ontology.get("blocks", []) or [])
    haystack = "\n".join([answer or "", blocks_text])
    focus_topics: list[str] = []
    seen_low: set[str] = set()

    for kw in _promote_academic_keywords(haystack):
        if kw.lower() not in seen_low:
            seen_low.add(kw.lower())
            focus_topics.append(kw)

    for src in sources[:5]:
        topic = (src.get("course_or_topic") or "").strip()
        if not topic or _is_blocked_topic(topic):
            continue
        if topic.lower() in seen_low:
            continue
        seen_low.add(topic.lower())
        focus_topics.append(topic)

    focus_topics = [t for t in focus_topics if not _is_blocked_topic(t)][:5]

    # ── Next steps: persona-adapted or default templated phrases ────────────
    next_steps: list[str] = []
    _lm = persona and persona.study_behavior == "last_minute"
    if focus_topics:
        if _lm:
            next_steps.append(f"Immediately drill {focus_topics[0]} — skip theory warm-up")
        else:
            next_steps.append(f"Review {focus_topics[0]}")
    if len(focus_topics) > 1:
        next_steps.append(f"Solve practice problems on {focus_topics[1]}")
    elif focus_topics:
        next_steps.append(f"Solve practice problems on {focus_topics[0]}")
    if footprint.get("upcoming_mentions"):
        raw = footprint["upcoming_mentions"][0]
        m_course = _RX_COURSE.search(raw)
        anchor = m_course.group(0) if m_course else "your upcoming items"
        if _lm:
            next_steps.append(f"Urgent: prepare for {anchor} now")
        else:
            next_steps.append(f"Prepare for {anchor}")
    if not next_steps:
        next_steps.append("Re-ask with a more specific course or topic.")

    if persona and persona.preferred_answer_style == "short":
        checklist = [
            "Key formulas / facts reviewed",
            "At least 2 practice problems attempted",
            "Weakest topic identified and flagged",
        ]
    else:
        checklist = [
            "Review class notes",
            "Solve a practice problem set",
            "Skim the relevant textbook chapter",
        ]

    risk_map = {
        "high":   "Answer well-grounded; standard study plan.",
        "medium": "Some grounding concerns; verify key facts before exam day.",
        "low":    "Low grounding; do not rely on the answer without cross-checking.",
    }
    risk_summary = risk_map.get(confidence, "Confidence unknown.")
    return {
        "focus_topics": focus_topics,
        "suggested_next_steps": next_steps[:3],
        "checklist": checklist,
        "risk_summary": risk_summary,
    }


def _build_why(
    answer: str,
    sources: list[dict[str, Any]],
    ontology: dict[str, Any],
    gates: dict[str, Any],
    degraded: bool,
    fallback_mode: Optional[str],
    next_step: Optional[str] = None,
) -> str:
    """One-sentence English explanation of how the answer was assembled."""
    n_src = len(sources)
    n_blocks = len(ontology.get("blocks", []) or []) if ontology.get("available") else 0
    gates_map = gates.get("gates", {}) or {}
    p = sum(1 for g in gates_map.values() if g.get("status") == "PASS")
    w = sum(1 for g in gates_map.values() if g.get("status") == "WARN")
    f = sum(1 for g in gates_map.values() if g.get("status") == "FAIL")
    mode = "degraded" if degraded else "normal"
    next_hint = next_step or gates.get("recommended_user_action") or "—"
    body = (
        f"Used {n_src} memory snippet(s) and {n_blocks} ontology block(s). "
        f"Gates: {p} PASS / {w} WARN / {f} FAIL. "
        f"Mode: {mode}. "
        f"Suggested next: {next_hint}."
    )
    if degraded:
        flagged = [k for k, v in {
            "Chroma":  "chroma" in (fallback_mode or "").lower(),
            "Ontology": "ontology" in (fallback_mode or "").lower(),
            "Gates":   "gates" in (fallback_mode or "").lower(),
            "Ollama":  "ollama" in (fallback_mode or "").lower(),
        }.items() if v]
        if flagged:
            body = f"Working in degraded mode ({', '.join(flagged)}). " + body
    return body


# ─────────────────────────────────────────────────────────────────────────────
#  Topic-sanitization helper
# ─────────────────────────────────────────────────────────────────────────────

def _safe_topic(topic: str, max_len: int = 40) -> str:
    """Return a template-safe English label for a topic name.

    When *topic* is purely non-ASCII (e.g. a raw Turkish keyword extracted
    from the LLM answer), fall back to 'this topic' so template strings
    remain grammatically clean English.  Otherwise strip control/non-ASCII
    runs, collapse whitespace, and cap length.
    """
    t = (topic or "").strip()
    if not t:
        return "this topic"
    # Remove non-ASCII runs; keep punctuation, digits, spaces.
    ascii_part = re.sub(r"[^\x00-\x7F]+", " ", t).strip()
    ascii_part = re.sub(r"\s{2,}", " ", ascii_part)
    if not ascii_part:
        return "this topic"
    return ascii_part[:max_len].rstrip(" -–—")


# ─────────────────────────────────────────────────────────────────────────────
#  Student Output — broader intent-aware composition
# ─────────────────────────────────────────────────────────────────────────────

def _empty_student_output(intent: str, subintent: str = "") -> dict[str, Any]:
    """Skeleton with all keys present — composers fill what they own."""
    return {
        "intent":           intent,
        "subintent":        subintent,
        "title":            "",
        "summary":          "",
        "draft":            "",
        "focus_topics":     [],
        "next_steps":       [],
        "checklist":        [],
        "schedule_blocks":  [],
        "resources":        [],
        "email":            {"subject": "", "body": "", "tone": ""},
        "risks":            [],
        "confidence":       "low",
    }


def _course_anchor(message: str, sources: list[dict[str, Any]],
                   focus_topics: list[str]) -> str:
    """Best guess at the course/topic the student is asking about."""
    m = _RX_COURSE.search(message or "")
    if m:
        return m.group(0)
    for src in sources:
        course = (src.get("course_or_topic") or "").strip()
        if course and not _is_blocked_topic(course):
            return course
    if focus_topics:
        return focus_topics[0]
    return "your course"


# Subintents that are answered from the model's training knowledge, not from
# retrieved memory. For these, "no memory snippets retrieved" is the expected,
# correct path — surfacing it as a risk wrongly implies the answer is unreliable.
_TUTORING_SUBINTENTS_RISK = frozenset({"concept_explanation", "coding_question"})


def _risks_from_gates(gate_report: dict[str, Any], degraded: bool,
                      sources_count: int, subintent: str = "") -> list[str]:
    """Translate gate failures + degraded subsystems into student-facing risks."""
    risks: list[str] = []
    if degraded:
        risks.append("Some subsystems are unavailable — output may be incomplete.")
    if sources_count == 0 and subintent not in _TUTORING_SUBINTENTS_RISK:
        risks.append("No memory snippets retrieved; output is not grounded.")
    for code, g in (gate_report.get("gates") or {}).items():
        if g.get("status") == "FAIL":
            # Never surface a gate's raw evidence string — those carry internal
            # vocabulary (gate codes, "jargon sızıntısı", BLINDSPOT, …) that must
            # not reach the student. Fall back to a neutral, user-safe message.
            warn, _ = GATE_FAIL_GUIDANCE.get(
                code, ("Answer did not fully pass quality checks; verify key facts.", ""),
            )
            risks.append(warn)
    main = gate_report.get("main_warning")
    if main and main not in risks:
        risks.append(main)
    return risks[:5]


# ── Brief-mode wording (used when the user's message is itself the brief) ──
#
# When the agent is operating on a self-contained brief, memory-grounding is
# not the criterion of correctness — the user's message is the source of
# truth. The "no memory" / "answer not grounded" warnings are misleading in
# that mode, so we replace the gate-derived risk list with a brief-aware one.

_BRIEF_MEMORY_RISK_FRAGMENTS = (
    "no memory snippets retrieved",
    "output is not grounded",
    "answer is not grounded in your footprint memory",
    "empty memory but missing blindspot disclosure",
    "low grounding",
    "do not rely on the answer without cross-checking",
    "blindspot disclosure",
)


def _is_memory_grounding_risk(text: str) -> bool:
    if not text:
        return False
    low = text.lower()
    return any(frag in low for frag in _BRIEF_MEMORY_RISK_FRAGMENTS)


def _brief_risks(brief: dict[str, Any], message: str,
                 degraded: bool) -> list[str]:
    """Risk wording for self-contained briefs.

    Memory absence is normal in this mode; surface it as informational
    context, not a failure.
    """
    risks: list[str] = [
        "This output is based on your current brief. Memory was not needed.",
        "Verify missing details against your assignment sheet before submission.",
    ]
    for p in _detect_missing_question_pages(message or ""):
        risks.append(
            f"Page {p} questions are not included. "
            f"Please paste or upload page {p} to answer them accurately."
        )
    if degraded:
        risks.append(
            "Some subsystems are unavailable — Evidence drawer may be incomplete."
        )
    return risks[:5]


def _bump_confidence_for_brief(brief: dict[str, Any], current: str) -> str:
    """Self-contained briefs should not be rated LOW just because memory was
    skipped. Use MEDIUM by default; HIGH when the brief has clear required
    tasks or a goal section."""
    todos = brief.get("todos") or []
    has_goal = bool(brief.get("goal"))
    has_required = bool(brief.get("functions") or brief.get("deliverables"))
    if len(todos) >= 3 or (has_goal and has_required):
        target = "high"
    else:
        target = "medium"
    rank = {"low": 0, "medium": 1, "high": 2}
    return current if rank.get(current, 0) >= rank[target] else target


def _build_study_output_from_brief(
    brief: dict[str, Any], message: str, confidence: str,
) -> dict[str, Any]:
    """A study_output shape derived entirely from the brief.

    Same keys (`focus_topics`, `suggested_next_steps`, `checklist`,
    `risk_summary`) as the legacy `_build_study_output`, but populated
    from the parsed brief so it never echoes unrelated course codes,
    fallback "Prepare for OR701" lines, or memory-grounding warnings.
    """
    todos = brief.get("todos") or []
    functions = brief.get("functions") or []
    goal = brief.get("goal") or []
    deliverables = brief.get("deliverables") or []

    focus = list(todos) + list(functions) + list(goal)
    focus_topics = [t for t in focus if t][:5]

    next_steps: list[str] = []
    for t in (todos or functions or goal)[:3]:
        next_steps.append(t)
    if not next_steps:
        next_steps.append("Re-read your brief and confirm the required scope.")

    checklist: list[str] = list(deliverables)[:6] if deliverables else []
    if brief.get("screenshots_required") and not any(
        "screenshot" in (c or "").lower() or "evidence" in (c or "").lower()
        for c in checklist
    ):
        checklist.append("Screenshots / evidence collected with page references")
    if not checklist:
        checklist = [
            "All required tasks completed",
            "Required deliverables prepared",
            "Submitted before the deadline",
        ]

    risk_summary = (
        "This output is based on your current brief. Memory was not needed."
    )
    return {
        "focus_topics": focus_topics,
        "suggested_next_steps": next_steps[:3],
        "checklist": checklist[:6],
        "risk_summary": risk_summary,
    }


def _build_why_for_brief(brief: dict[str, Any], sources: list[dict[str, Any]],
                         ontology: dict[str, Any], gates: dict[str, Any],
                         degraded: bool, fallback_mode: Optional[str]) -> str:
    """Brief-mode reasoning sentence — never references memory grounding."""
    n_tasks = len(brief.get("todos") or [])
    n_deliv = len(brief.get("deliverables") or [])
    gates_map = gates.get("gates", {}) or {}
    p = sum(1 for g in gates_map.values() if g.get("status") == "PASS")
    w = sum(1 for g in gates_map.values() if g.get("status") == "WARN")
    f = sum(1 for g in gates_map.values() if g.get("status") == "FAIL")
    body = (
        "Built directly from your brief: "
        f"{n_tasks} task(s), {n_deliv} deliverable(s). "
        f"Gates: {p} PASS / {w} WARN / {f} FAIL. "
        "Verify missing details against your assignment sheet before submission."
    )
    if degraded:
        flagged = [k for k, v in {
            "Chroma":   "chroma" in (fallback_mode or "").lower(),
            "Ontology": "ontology" in (fallback_mode or "").lower(),
            "Gates":    "gates" in (fallback_mode or "").lower(),
            "Ollama":   "ollama" in (fallback_mode or "").lower(),
        }.items() if v]
        if flagged:
            body = f"Working in degraded mode ({', '.join(flagged)}). " + body
    return body


def _compose_email_draft(message: str, answer: str,
                         sources: list[dict[str, Any]],
                         course: str, confidence: str,
                         persona: Optional["PersonaProfile"] = None) -> dict[str, Any]:
    """Prepare an email draft (subject + body + tone). Never sends."""
    out = _empty_student_output("email_draft")
    _short = persona and persona.preferred_answer_style == "short"
    out["title"] = f"Email draft for {_safe_topic(course)}".strip()
    out["summary"] = (
        "Drafted an email based on your request and recent course memory. "
        "Review before sending — nothing is sent automatically."
    )
    # Subject heuristic — pull a verb-y phrase, otherwise generic.
    subject_seed = (message or "").strip().splitlines()[0][:80] if message else ""
    if not subject_seed:
        subject_seed = f"Question about {course}"
    out["email"]["subject"] = subject_seed.rstrip(".? ").capitalize()
    # Body: re-use the model answer if present; else build a minimal greeting.
    body_lines = [
        "Dear Instructor,",
        "",
        (answer or "").strip()
            or f"I would like to ask a question about {course}.",
        "",
        "Best regards,",
        "[Your name]",
    ]
    out["email"]["body"] = "\n".join(body_lines).strip()
    out["email"]["tone"] = "polite, formal"
    out["draft"] = out["email"]["body"]
    out["confidence"] = confidence
    out["next_steps"] = [
        "Review the subject line.",
        "Personalize the greeting and signature.",
        "Send the email yourself when ready.",
    ]
    if _short:
        out["checklist"] = [
            "Subject is specific",
            "Body is concise",
            "Ready to send",
        ]
    else:
        out["checklist"] = [
            "Recipient address is correct",
            "Subject is specific",
            "Body is polite and concise",
        ]
    out["risks"] = []  # filled by caller after gate inspection
    return out


# ── Self-contained brief detection, parsing, and memory-relevance gate ──────
#
# A "self-contained brief" is a user message that carries enough structure to
# answer from itself alone — assignment / lab / homework / project / report
# instructions, with at least some combination of section headers, bullet
# lists, imperative task verbs, deliverable language, and length. When such a
# brief is detected, the Student Agent treats the current message as the
# primary source of truth, skips the LLM round-trip (no raw VECTOR MEMORY /
# ONTOLOGY CONTEXT injection), and builds Model Answer + Student Output
# deterministically. Vector memory and live footprint stay in the Evidence
# drawer for audit but never inject new tasks/courses/files into the answer.
#
# All signals below are GENERAL — no example-specific keywords (no MQTT,
# Wireshark, course code, or page-21 hardcodes).

_RX_PAGE_REF = re.compile(
    r"(?:\bp(?:age|\.?)\s*[:\s]\s*(\d+)"     # page 21 / page:21 / page: 21 / p.21
    r"|\bsayfa\s*[:\s]?\s*(\d+)"             # sayfa 21 / sayfa:21
    r"|\b(\d+)\.\s*(?:page|sayfa)\b)",       # 21. page / 21. sayfa
    re.I,
)
_RX_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.\)])\s*")

# Section-header recognisers. Each maps a header token to a canonical section
# key. Headers must end with ":" on their own line to count.
_SECTION_HEADERS: tuple[tuple[str, "re.Pattern[str]"], ...] = (
    ("tasks",        re.compile(r"\b(?:list of\s+)?to-?dos?\b|\btasks?\b"
                                r"|\bsteps?\b|\bg[öo]revler\b", re.I)),
    ("deliverables", re.compile(r"\bdeliverables?\b|\bsubmission\b"
                                r"|\bteslim(?:ler)?\b|\bçıktılar\b", re.I)),
    ("goal",         re.compile(r"\bgoals?\b|\baim\b|\bobjectives?\b"
                                r"|\bhedef\b|\bama[çc]\b|\bdefinition\b"
                                r"|\bdescription\b", re.I)),
    ("inputs",       re.compile(r"\binputs?\b|\bgirdiler?\b", re.I)),
    ("outputs",      re.compile(r"\boutputs?\b|\bçıktı(?:lar)?\b", re.I)),
    ("constraints",  re.compile(r"\bconstraints?\b|\brequirements?\b"
                                r"|\brules?\b|\bk[ıi]s[ıi]tlamalar?\b"
                                r"|\bkurallar?\b", re.I)),
    ("functions",    re.compile(r"\b(?:required\s+)?functions?\b|\bAPI\b"
                                r"|\bfonksiyon(?:lar)?\b", re.I)),
    ("questions",    re.compile(r"\bquestions?\s*(?:&|and)?\s*discussion\b"
                                r"|\bquestions?\b|\bsorular?\b", re.I)),
    ("report",       re.compile(r"\breports?\b|\brapor\b", re.I)),
    ("grading",      re.compile(r"\bgrading\b|\brubric\b|\bnotland[ıi]rma\b",
                                re.I)),
)

# Imperative / task-action phrases that strongly indicate the message *is*
# the assignment instruction itself, not a question about one.
_RX_TASK_ACTION_PHRASE = re.compile(
    r"\b(?:write\s+a?\s*(?:program|function|class|script|report)"
    r"|implement(?:\s+(?:a|the))?"
    r"|build\s+(?:a|the)?"
    r"|create\s+(?:a|the)?"
    r"|design\s+(?:a|the)?"
    r"|develop\s+(?:a|the)?"
    r"|complete\s+the\s+(?:assignment|lab|homework|task)"
    r"|answer\s+(?:the\s+)?questions?"
    r"|submit\s+(?:your|the)"
    r"|deliver\s+(?:the|your)"
    r"|you\s+(?:must|should|are\s+(?:required|expected))"
    # Turkish equivalents
    r"|yaz[ıi]n?\b|uygulay[ıi]n?\b|geli[şs]tir(?:in)?\b|tasarlay[ıi]n?\b"
    r"|teslim\s+ed(?:in|iniz)?\b|cevaplay[ıi]n?\b|tamamlay[ıi]n?\b)",
    re.I,
)

# Domain-agnostic words that flag the message as assignment-shaped.
_RX_ASSIGNMENT_NOUN = re.compile(
    r"\b(?:assignment|homework|lab|project|exam|quiz|exercise|midterm|final"
    r"|essay|paper|report|coursework"
    r"|ödev|sınav|vize|proje|rapor|laboratuvar|deney)\b",
    re.I,
)

_RX_DELIVERABLE_NOUN = re.compile(
    r"\b(?:deliverable|deliverables|requirement|requirements|constraint"
    r"|constraints|rubric|grading"
    r"|teslim|kısıtlama|kural|gereksinim)\b",
    re.I,
)

# Generic evidence keywords (no Wireshark / Netualizer / log-tool names).
_RX_SCREENSHOT_HINT = re.compile(
    r"\b(?:picture|pictures|screenshot|screenshots|image|images|figure"
    r"|figures|log|logs|capture|captures"
    r"|ekran\s*g[öo]r[üu]nt[üu]s[üu]?|kan[ıi]t)\b",
    re.I,
)
_RX_TEXT_FILE_HINT = re.compile(
    r"\b(?:text\s+file|report|readme|markdown|pdf"
    r"|metin\s+dosyas[ıi]|rapor)\b",
    re.I,
)
_RX_QUESTIONS_PAGE = re.compile(
    r"\b(?:answer\s+(?:the\s+)?questions?|questions?\s*(?:&|and)?\s*discussion)\b"
    r"[\s\S]{0,40}?(?:p(?:age|\.?)\s*[:\s]?\s*(\d+)|sayfa\s*[:\s]?\s*(\d+))",
    re.I,
)
_RX_CASUAL_HELP = re.compile(
    r"\b(?:can\s+you\s+help\s+me|please\s+help|help\s+me\s+with"
    r"|bana\s+yard[ıi]m\s+eder\s+misin|yard[ıi]m\s+eder\s+misin"
    r"|yard[ıi]mc[ıi]\s+olur\s+musun)\b",
    re.I,
)

def _page_ref_value(match: "re.Match[str]") -> Optional[int]:
    """Pick the captured group from `_RX_PAGE_REF` and return as int."""
    for g in match.groups():
        if g:
            try:
                return int(g)
            except (ValueError, TypeError):
                return None
    return None


_GENERIC_TOKENS = frozenset({
    "page", "with", "the", "and", "for", "from", "this", "that", "your",
    "have", "been", "into", "must", "will", "show", "list", "todo", "todos",
    "tasks", "task", "deliverable", "deliverables", "picture", "pictures",
    "running", "setup", "file", "enough", "answer", "questions", "discussion",
    "both", "implement", "demo", "exercise", "bonus", "under",
})


def _is_self_contained_brief(message: str) -> bool:
    """Generic, weight-based detector for self-contained student briefs.

    Adds points across orthogonal signal families and triggers when the
    accumulated score is ≥3. No example-specific keywords. Designed to
    catch assignment / lab / homework / project / report briefs in any
    of: heading-and-bullet form, plain-bullet form, prose with imperative
    verbs, or mixed Turkish/English paste.
    """
    if not message or len(message) < 40:
        return False

    score = 0

    # Strong: at least one section-header line.
    if _has_section_headers(message):
        score += 2
    # Strong: 3+ bullet/numbered list items.
    bullet_count = sum(
        1 for ln in message.splitlines() if _RX_BULLET.match(ln)
    )
    if bullet_count >= 3:
        score += 2
    # Strong: imperative task-action phrase.
    if _RX_TASK_ACTION_PHRASE.search(message):
        score += 2
    # Medium: deliverables / requirements vocabulary.
    if _RX_DELIVERABLE_NOUN.search(message):
        score += 1
    # Medium: assignment-shaped noun.
    if _RX_ASSIGNMENT_NOUN.search(message):
        score += 1
    # Medium: page references.
    if _RX_PAGE_REF.search(message):
        score += 1
    # Medium: evidence/screenshot vocabulary.
    if _RX_SCREENSHOT_HINT.search(message):
        score += 1
    # Medium: substantial body of text (likely a paste, not a quick query).
    if len(message) >= 250:
        score += 1
    # Medium: multi-paragraph structure.
    if message.count("\n\n") >= 1 or bullet_count >= 2:
        score += 1

    return score >= 3


def _has_section_headers(message: str) -> bool:
    for raw in message.splitlines():
        ln = raw.strip()
        if not ln.endswith(":"):
            continue
        body = ln[:-1].strip()
        # Header must be short — long sentences ending in ":" are not
        # section markers.
        if len(body) > 60:
            continue
        for _key, rx in _SECTION_HEADERS:
            if rx.search(body):
                return True
    return False


def _section_for_header(header_line: str) -> Optional[str]:
    """Return the canonical section key for a `Foo:` line, or None."""
    body = header_line.strip()
    if not body.endswith(":"):
        return None
    body = body[:-1].strip()
    if len(body) > 60:
        return None
    for key, rx in _SECTION_HEADERS:
        if rx.search(body):
            return key
    return None


# Backward-compatible alias kept for existing callers / tests.
_has_explicit_assignment_brief = _is_self_contained_brief


def _parse_self_contained_task_brief(message: str) -> dict[str, Any]:
    """Generic parser for self-contained task briefs.

    Returns a dict with structured sections plus the legacy fields
    (`todos`, `deliverables`, `pages`, `has_brief`) so callers and tests
    that depend on the old shape continue to work.

    Handles: heading-and-bullet briefs, plain bullet lists, mixed
    English/Turkish, paragraphs with section labels, and prose with
    imperative task verbs.
    """
    empty = {
        "pages": [], "todos": [], "deliverables": [],
        "goal": [], "inputs": [], "outputs": [], "constraints": [],
        "functions": [], "questions": [], "report": [], "grading": [],
        "screenshots_required": False,
        "tags": [],
        "has_brief": False,
    }
    if not message:
        return empty

    # ── pages ──
    pages: list[int] = []
    seen_p: set[int] = set()
    for m in _RX_PAGE_REF.finditer(message):
        p = _page_ref_value(m)
        if p is None:
            continue
        if p not in seen_p:
            seen_p.add(p)
            pages.append(p)

    # ── section walk ──
    sections: dict[str, list[str]] = {
        key: [] for key, _ in _SECTION_HEADERS
    }
    section: Optional[str] = None
    free_lines: list[str] = []

    for raw in message.splitlines():
        ln = raw.strip()
        if not ln:
            continue
        sec = _section_for_header(ln)
        if sec is not None:
            section = sec
            continue
        is_bullet = bool(_RX_BULLET.match(ln))
        clean = _RX_BULLET.sub("", ln).strip(" -*•").rstrip(".")
        if not clean:
            continue
        # Drop casual-help boilerplate everywhere; it is signal noise.
        if _RX_CASUAL_HELP.search(clean):
            continue
        if section is not None:
            sections[section].append(clean)
        elif is_bullet:
            free_lines.append(clean)
        elif _RX_PAGE_REF.search(clean) and len(clean) < 200:
            free_lines.append(clean)

    # ── promote free bullet/page lines to tasks when no explicit section ──
    if free_lines and not sections["tasks"]:
        sections["tasks"].extend(free_lines)

    # ── derive simple flags ──
    screenshots_required = bool(
        _RX_SCREENSHOT_HINT.search(message)
        or any(_RX_SCREENSHOT_HINT.search(d) for d in sections["deliverables"])
    )

    # ── tags: short uppercase / capitalized acronyms appearing in the body ──
    # Captures things like "MQTT", "REST", "TCP" — purely generic, not
    # an example-specific allow-list.
    tags: list[str] = []
    seen_t: set[str] = set()
    for tok in re.findall(r"\b[A-Z]{2,6}\b", message):
        if tok.isupper() and tok not in seen_t and tok not in _ASSIGNMENT_STOPWORDS:
            seen_t.add(tok)
            tags.append(tok)
    tags = tags[:6]

    has_brief = bool(
        pages or any(sections.values()) or _is_self_contained_brief(message)
    )

    return {
        "pages": pages,
        "todos": sections["tasks"],
        "deliverables": sections["deliverables"],
        "goal": sections["goal"],
        "inputs": sections["inputs"],
        "outputs": sections["outputs"],
        "constraints": sections["constraints"],
        "functions": sections["functions"],
        "questions": sections["questions"],
        "report": sections["report"],
        "grading": sections["grading"],
        "screenshots_required": screenshots_required,
        "tags": tags,
        "has_brief": has_brief,
    }


# Stop-list of frequent uppercase tokens that are not subject tags.
_ASSIGNMENT_STOPWORDS = frozenset({
    "TODO", "TODOS", "TASK", "TASKS", "GOAL", "AIM", "INPUT", "INPUTS",
    "OUTPUT", "OUTPUTS", "API", "AND", "OR", "FOR", "IF", "ELSE",
    "MUST", "WILL", "PDF", "URL",
})


# Backward-compatible alias.
_parse_assignment_brief = _parse_self_contained_task_brief


def _memory_is_relevant_to_prompt(memory_item: dict[str, Any], message: str) -> bool:
    """Cheap lexical-overlap test. True only if at least one informative
    token from `message` (≥4 chars, not generic) appears in the memory body."""
    if not memory_item or not message:
        return False
    text = (
        memory_item.get("snippet")
        or memory_item.get("text")
        or memory_item.get("content")
        or ""
    ).lower()
    if not text:
        return False
    msg_l = message.lower()
    tokens = {
        t for t in re.findall(r"[a-z0-9_+/]{4,}", msg_l)
        if t not in _GENERIC_TOKENS
    }
    if not tokens:
        return False
    return any(t in text for t in tokens)


def _filter_irrelevant_memory_for_student_output(
    sources: list[dict[str, Any]], message: str,
) -> list[dict[str, Any]]:
    """Return only the source cards that share informative tokens with the
    user's message. Used to decide whether memory should influence Student
    Output (Evidence drawer keeps the full unfiltered list)."""
    if not sources:
        return []
    return [s for s in sources if _memory_is_relevant_to_prompt(s, message)]


def _detect_missing_question_pages(message: str) -> list[int]:
    """Pages whose questions the brief asks the student to answer but whose
    actual question text isn't pasted into the message (no '?' present)."""
    if not message:
        return []
    pages: list[int] = []
    seen: set[int] = set()
    if "?" in message:
        return []
    for m in _RX_QUESTIONS_PAGE.finditer(message):
        p_str = next((g for g in m.groups() if g), None)
        if p_str is None:
            continue
        try:
            p = int(p_str)
        except (ValueError, TypeError):
            continue
        if p not in seen:
            seen.add(p)
            pages.append(p)
    return pages


def _compose_assignment_help_from_brief(
    message: str, brief: dict[str, Any],
    sources: list[dict[str, Any]], confidence: str,
) -> dict[str, Any]:
    """Build assignment_help output entirely from the pasted brief.

    Vector memory is intentionally ignored for body text and only consulted
    to decide whether to attach the 'memory did not add reliable details'
    risk message. Evidence drawer (response['sources']) is unaffected.

    Source-priority policy: brief content (pages, tasks, goal, inputs,
    outputs, constraints, functions, questions, deliverables) is the only
    body input. No tech-tag allow-lists, no example-specific keywords.
    """
    out = _empty_student_output("assignment_help")

    pages        = brief.get("pages") or []
    todos        = brief.get("todos") or []
    deliverables = brief.get("deliverables") or []
    goal         = brief.get("goal") or []
    inputs       = brief.get("inputs") or []
    outputs      = brief.get("outputs") or []
    constraints  = brief.get("constraints") or []
    functions    = brief.get("functions") or []
    questions    = brief.get("questions") or []
    tags         = brief.get("tags") or []

    out["title"] = "Assignment guidance"
    if tags:
        out["title"] += f" ({', '.join(tags[:3])})"

    summary_parts: list[str] = ["Assignment summary based on your brief."]
    if goal:
        summary_parts.append("Goal: " + " ".join(goal)[:200])
    if pages:
        summary_parts.append(
            "Pages referenced: " + ", ".join(f"page {p}" for p in pages) + "."
        )
    if todos:
        summary_parts.append(f"{len(todos)} required task(s) parsed.")
    if functions:
        summary_parts.append(f"{len(functions)} required function(s) parsed.")
    if deliverables:
        summary_parts.append(f"{len(deliverables)} deliverable(s) parsed.")
    if questions:
        summary_parts.append(f"{len(questions)} question(s) parsed.")
    out["summary"] = " ".join(summary_parts)

    focus = list(todos) + list(functions) + list(goal)
    out["focus_topics"] = focus[:8]

    steps_src = todos or functions or goal or deliverables
    next_steps = [f"Step {i}: {t}" for i, t in enumerate(steps_src, 1)]
    if not next_steps:
        next_steps = [
            "Re-read the assignment brief carefully.",
            "Outline before writing.",
            "Verify each deliverable before submitting.",
        ]
    out["next_steps"] = next_steps[:8]

    outline_src = steps_src[:8] if steps_src else [
        "Setup / environment",
        "Implementation",
        "Validation and report",
    ]
    out["schedule_blocks"] = [
        f"Section {i}: {t}" for i, t in enumerate(outline_src, 1)
    ]

    checklist: list[str] = list(deliverables) if deliverables else []
    for c in constraints:
        checklist.append(f"Constraint: {c}")
    if any(_RX_SCREENSHOT_HINT.search(d or "") for d in deliverables) or \
            brief.get("screenshots_required"):
        checklist.append(
            "Screenshots / evidence collected and labeled with the page reference"
        )
    if any(_RX_TEXT_FILE_HINT.search(d or "") for d in deliverables):
        checklist.append("Text/report file prepared with task summary")
    if not checklist:
        checklist = [
            "All required tasks completed",
            "Required deliverables prepared",
            "Submitted before the deadline",
        ]
    out["checklist"] = checklist[:10]

    risks: list[str] = []
    for p in _detect_missing_question_pages(message):
        risks.append(
            f"Page {p} questions are not included. "
            f"Please paste or upload page {p} to answer them accurately."
        )
    relevant = _filter_irrelevant_memory_for_student_output(sources, message)
    if not relevant:
        risks.append(
            "I used your current assignment brief as the primary source. "
            "Memory did not add reliable extra details."
        )
    out["risks"] = risks[:5]
    out["confidence"] = confidence
    return out


def _compose_answer_from_brief(message: str, brief: dict[str, Any]) -> str:
    """Build a deterministic, English Model Answer from the parsed brief.

    Pure string assembly — no LLM, no vector memory, no ontology. Source
    priority: only fields parsed from the user's message are used.

    Sections (rendered when the corresponding brief field is non-empty):
      • Assignment summary   — pages + generic tags
      • Goal
      • Inputs / Outputs
      • Required tasks
      • Required functions
      • Constraints
      • Deliverables
      • Questions
      • Execution plan        — fixed 4-step skeleton
      • Screenshot / evidence checklist
      • Missing pages note
    """
    pages        = brief.get("pages") or []
    todos        = (brief.get("todos") or [])[:8]
    deliverables = (brief.get("deliverables") or [])[:8]
    goal         = (brief.get("goal") or [])[:6]
    inputs       = (brief.get("inputs") or [])[:6]
    outputs      = (brief.get("outputs") or [])[:6]
    constraints  = (brief.get("constraints") or [])[:8]
    functions    = (brief.get("functions") or [])[:8]
    questions    = (brief.get("questions") or [])[:8]
    tags         = brief.get("tags") or []

    lines: list[str] = []
    title = "Assignment summary"
    if tags:
        title += f" ({', '.join(tags[:3])})"
    lines.append(title)
    if pages:
        lines.append(
            "Pages referenced: " + ", ".join(f"page {p}" for p in pages) + "."
        )
    if todos:
        lines.append(f"{len(todos)} required task(s) parsed from your brief.")
    if deliverables:
        lines.append(f"{len(deliverables)} deliverable(s) parsed.")

    def _block(header: str, items: list[str], bullet: str = "  - "):
        if not items:
            return
        lines.append("")
        lines.append(header + ":")
        for it in items:
            lines.append(f"{bullet}{it}")

    _block("Goal", goal)
    _block("Inputs", inputs)
    _block("Outputs", outputs)
    if todos:
        lines.append("")
        lines.append("Required tasks:")
        for i, t in enumerate(todos, 1):
            lines.append(f"  {i}. {t}")
    _block("Required functions", functions)
    _block("Constraints", constraints)
    _block("Deliverables", deliverables)
    _block("Questions", questions)

    lines.append("")
    lines.append("Execution plan:")
    lines.append("  1. Re-read the brief and confirm the required scope.")
    lines.append("  2. Set up the environment / inputs needed.")
    lines.append("  3. Implement each required task in order.")
    lines.append("  4. Capture evidence and review against deliverables before submission.")

    if any(_RX_SCREENSHOT_HINT.search(d or "") for d in deliverables) or \
            brief.get("screenshots_required") or \
            _RX_SCREENSHOT_HINT.search(message or ""):
        lines.append("")
        lines.append("Screenshot / evidence checklist:")
        lines.append(
            "  - Capture each running component clearly with a page reference."
        )
        lines.append(
            "  - Save logs / outputs in a labeled file alongside the screenshot."
        )

    missing_pages = _detect_missing_question_pages(message or "")
    if missing_pages:
        lines.append("")
        lines.append("Missing pages note:")
        for p in missing_pages:
            lines.append(
                f"  - Page {p} questions are not included in your brief. "
                f"Please paste page {p} so the questions can be answered."
            )

    return "\n".join(lines).strip()


def _compose_assignment_help(message: str, answer: str,
                             sources: list[dict[str, Any]],
                             course: str, focus_topics: list[str],
                             confidence: str,
                             persona: Optional["PersonaProfile"] = None) -> dict[str, Any]:
    # Explicit brief → trust the prompt; persona does not override brief structure.
    if _has_explicit_assignment_brief(message):
        brief = _parse_assignment_brief(message)
        if brief.get("has_brief"):
            return _compose_assignment_help_from_brief(
                message, brief, sources, confidence,
            )

    out = _empty_student_output("assignment_help")
    out["title"] = f"Assignment guidance for {_safe_topic(course)}"
    out["summary"] = (
        (answer or "").strip()[:400]
        or "Outline and steps to approach this assignment, grounded in your course memory."
    )
    out["focus_topics"] = focus_topics[:5]

    _prac  = persona and persona.learning_style        == "practice_focused"
    _lm    = persona and persona.study_behavior        == "last_minute"
    _short = persona and persona.preferred_answer_style == "short"

    if _prac:
        out["next_steps"] = [
            f"Start the implementation / practical work for {_safe_topic(course)} immediately.",
            "Test with concrete examples before polishing.",
            "Review edge cases and confirm each deliverable works.",
        ]
    else:
        out["next_steps"] = [
            f"Re-read the assignment brief for {_safe_topic(course)}",
            "Draft a structured outline before writing.",
            "Cross-check your draft against your class notes.",
        ]

    outline = []
    for i, topic in enumerate(focus_topics[:3], 1):
        outline.append(f"Section {i}: {topic}")
    if not outline:
        if _prac:
            outline = [
                "Step 1: Implement core logic",
                "Step 2: Test with sample inputs",
                "Step 3: Document and submit",
            ]
        else:
            outline = [
                "Section 1: Introduction and goal",
                "Section 2: Method / approach",
                "Section 3: Results and reflection",
            ]
    out["schedule_blocks"] = outline

    if _prac and _short:
        out["checklist"] = [
            "Implementation started",
            "Basic tests passing",
            "Edge cases covered",
            "Submitted before deadline",
        ]
    elif _prac:
        out["checklist"] = [
            "Core implementation complete",
            "Test cases written and passing",
            "Edge cases and error handling checked",
            "Code commented / documented",
            "Submitted before the deadline",
        ]
    elif _lm:
        out["checklist"] = [
            "Required sections covered",
            "Key references cited",
            "Submitted before the deadline",
        ]
    else:
        out["checklist"] = [
            "Title page / header included",
            "All required sections covered",
            "References cited where needed",
            "Spelling and grammar reviewed",
            "Submitted before the deadline",
        ]
    out["confidence"] = confidence
    return out


def _compose_study_plan(message: str, course: str,
                        focus_topics: list[str],
                        upcoming: list[str], confidence: str,
                        persona: Optional["PersonaProfile"] = None) -> dict[str, Any]:
    out = _empty_student_output("study_plan")
    priority = focus_topics[0] if focus_topics else course
    out["focus_topics"] = focus_topics[:5]

    _lm   = persona and persona.study_behavior        == "last_minute"
    _spr  = persona and persona.planning_preference   == "sprint_intensive"
    _short = persona and persona.preferred_answer_style == "short"
    _prac  = persona and persona.learning_style       == "practice_focused"

    sp = _safe_topic(priority)

    if _lm or _spr:
        # ── Sprint / last-minute profile ────────────────────────────────────
        second = _safe_topic(focus_topics[1]) if len(focus_topics) > 1 else "secondary topics"
        out["title"]   = f"Sprint study plan: {sp}"
        out["summary"] = (
            f"High-intensity 2-day sprint on {sp}. "
            "High-yield topics only — no warm-up phase."
        )
        out["schedule_blocks"] = [
            f"Day 1 morning (3 h) — Drill {sp}: key formulas, definitions, worked examples",
            f"Day 1 afternoon (1 h) — {second}: rapid review + 10 practice questions",
            "Day 1 evening (1 h) — Timed mini-test: simulate exam conditions, flag mistakes",
            "Day 2 (2 h) — Weak-topic review only; re-drill flagged mistakes; 1 full past paper",
        ]
        out["next_steps"] = [
            f"Start {sp} drills immediately — skip theory recap.",
            "Solve practice problems under timed conditions.",
            "Rest 8 hours before the exam." if upcoming else "Flag weak topics after Day 1.",
        ]
        if _short:
            out["checklist"] = [
                "High-yield topics covered",
                "Timed practice set done",
                "Ready to go",
            ]
        else:
            out["checklist"] = [
                "Sprint topics identified",
                "Practice set completed",
                "Weak areas flagged for Day 2",
            ]
    else:
        # ── Regular / distributed profile ────────────────────────────────────
        out["title"]   = f"Weekly study plan: {sp}"
        out["summary"] = (
            f"Distributed weekly plan for {sp}. "
            f"{len(focus_topics) or 3} topic(s) identified — most important first."
        )
        # Vary time allocation: first topic gets the most time.
        _times = [60, 45, 45, 30, 30]
        blocks = []
        for i, topic in enumerate(focus_topics[:5], 1):
            t = _times[i - 1]
            label = "practice + review" if _prac else "concept review + notes"
            blocks.append(f"Day {i}: {t} min — {_safe_topic(topic)} ({label})")
        if not blocks:
            blocks = [
                "Day 1: 60 min — Review core concepts and lecture notes",
                "Day 2: 45 min — Identify and flag weak topics",
                "Day 3: 45 min — Solve practice problems",
                "Day 4: 30 min — Self-test and review mistakes",
            ]
        out["schedule_blocks"] = blocks
        out["next_steps"] = [
            f"Start with {sp} on Day 1 — most important topic first.",
            "After each session, write down your 3 weakest points.",
            "Adjust Day 4–5 blocks based on your session notes.",
        ]
        if _short:
            out["checklist"] = [
                "Key topics identified",
                "Practice set attempted",
                "Weak topics flagged",
            ]
        else:
            out["checklist"] = [
                "Class notes reviewed",
                "Practice set attempted",
                "Weak topics revisited",
            ]

    if upcoming:
        out["risks"] = [f"Upcoming item detected: {upcoming[0][:80]}"]
    out["confidence"] = confidence
    return out


def _compose_exam_prep(message: str, course: str,
                       focus_topics: list[str],
                       upcoming: list[str], confidence: str,
                       persona: Optional["PersonaProfile"] = None) -> dict[str, Any]:
    out = _empty_student_output("exam_prep")
    priority = focus_topics[0] if focus_topics else course
    out["focus_topics"] = focus_topics[:5]

    _lm    = persona and persona.study_behavior        == "last_minute"
    _short = persona and persona.preferred_answer_style == "short"
    _prac  = persona and persona.learning_style        == "practice_focused"

    sp = _safe_topic(priority)

    if _lm:
        # ── Last-minute exam cram ─────────────────────────────────────────────
        out["title"]   = f"Last-minute exam cram: {sp}"
        out["summary"] = (
            f"High-intensity cram plan for {sp}. "
            "High-yield topics only — skip proofs and deep theory."
        )
        blocks = [f"Block 1: 90 min — Cram {sp}: key formulas, definitions, typical question types"]
        for i, topic in enumerate(focus_topics[1:3], 2):
            blocks.append(f"Block {i}: 30 min — Quick drill: {_safe_topic(topic)}")
        blocks.append("Final block: 30 min — Past-paper attempt under exam conditions")
        out["schedule_blocks"] = blocks
        out["next_steps"] = [
            f"Focus on {sp} immediately — no deep-theory detours.",
            "One timed past paper before the exam — score it, target your worst block.",
            "Rest at least 7 hours the night before the exam." if upcoming else "Flag every mistake immediately and re-drill it.",
        ]
        out["checklist"] = (
            ["High-yield topics skimmed", "Past paper done", "Alarm set"]
            if _short else
            ["High-yield topics covered", "Practice paper attempted",
             "Key formulas memorized", "Alarm set for exam day"]
        )
    else:
        # ── Regular methodical exam prep ─────────────────────────────────────
        out["title"]   = f"Exam preparation: {sp}"
        out["summary"] = (
            f"Methodical exam prep for {sp}. "
            f"{len(focus_topics)} topic(s) identified; "
            "blocks ordered by estimated difficulty and grounded weakness."
        )
        blocks = []
        verb = "Drill on" if _prac else "Review concepts for"
        for i, topic in enumerate(focus_topics[:4], 1):
            blocks.append(f"Block {i}: 45 min — {verb} {_safe_topic(topic)}")
        if not blocks:
            blocks = [f"Block 1: 45 min — {verb} {sp}"]
        blocks.append("Block 5: 30 min — Past-paper attempt under timed conditions")
        out["schedule_blocks"] = blocks
        out["next_steps"] = [
            f"Drill {sp} first — highest weight topic.",
            "One timed past paper before the exam — score it and target your worst block.",
            "Rest at least 7 hours the night before the exam." if upcoming else "Flag every mistake immediately and re-drill it.",
        ]
        out["checklist"] = (
            ["Formula sheet reviewed", "Past papers attempted", "Sleep before the exam"]
            if _short else
            ["Formula sheet reviewed", "Past papers attempted",
             "Mistakes journal updated", "Sleep before the exam"]
        )

    if upcoming:
        out["risks"] = [f"Upcoming item: {upcoming[0][:80]}"]
    out["confidence"] = confidence
    return out


def _compose_course_memory(message: str, sources: list[dict[str, Any]],
                           footprint: dict[str, Any], focus_topics: list[str],
                           confidence: str,
                           persona: Optional["PersonaProfile"] = None) -> dict[str, Any]:
    out = _empty_student_output("course_memory")
    record_count = footprint.get("record_count", 0)
    _lm = persona and persona.study_behavior == "last_minute"
    out["title"] = "Course memory analysis"
    out["summary"] = (
        f"Analyzed {len(sources)} retrieved snippet(s) from "
        f"{record_count} footprint record(s). "
        "Topics below are inferred from your own course history."
    )
    out["focus_topics"] = focus_topics[:5]
    if _lm:
        out["next_steps"] = [
            "Identify the highest-risk topic immediately.",
            "Schedule urgent review for any upcoming deadline.",
            "Flag topics with thin coverage as highest priority.",
        ]
        out["checklist"] = [
            "Highest-risk topic identified",
            "Upcoming deadlines acknowledged",
            "Weak areas flagged",
        ]
    else:
        out["next_steps"] = [
            "Review the most recent course signals.",
            "Identify topics with thin coverage.",
            "Plan study time for any weak topic.",
        ]
        out["checklist"] = [
            "Recent footprint reviewed",
            "Weak topics noted",
            "Upcoming deadlines acknowledged",
        ]
    out["confidence"] = confidence
    return out


def _compose_resources(message: str, focus_topics: list[str],
                       course: str, confidence: str,
                       persona: Optional["PersonaProfile"] = None) -> dict[str, Any]:
    out = _empty_student_output("resource_recommendation")
    priority = focus_topics[0] if focus_topics else course
    sp = _safe_topic(priority)
    _prac = persona and persona.learning_style == "practice_focused"
    out["title"] = f"Resource suggestions: {sp}"
    out["summary"] = (
        f"{'Practice-first' if _prac else 'Concept-first'} resource list for {sp}. "
        f"{min(len(focus_topics[:3] or [course]) * 3, 9)} resource(s) listed. "
        "Check each against your course syllabus."
    )
    resources: list[dict[str, str]] = []
    for topic in (focus_topics[:3] or [course]):
        st = _safe_topic(topic)
        if _prac:
            # practice_focused: problem sets first, then video, then textbook
            resources.append({"type": "practice set",
                               "label": f"Practice problem set on {st}",
                               "note": "Use past-year sets if available."})
            resources.append({"type": "video",
                               "label": f"Lecture recording or open-courseware on {st}",
                               "note": "Prefer your instructor's recording first."})
            resources.append({"type": "textbook chapter",
                               "label": f"Course textbook: chapter on {st}",
                               "note": "Match against your syllabus."})
        else:
            # concept_focused: textbook first, then lecture, then practice
            resources.append({"type": "textbook chapter",
                               "label": f"Course textbook: chapter on {st}",
                               "note": "Match against your syllabus."})
            resources.append({"type": "video",
                               "label": f"Lecture recording or open-courseware on {st}",
                               "note": "Prefer your instructor's recording first."})
            resources.append({"type": "practice set",
                               "label": f"Practice problem set on {st}",
                               "note": "Use past-year sets if available."})
    out["resources"] = resources[:9]
    out["focus_topics"] = focus_topics[:5]
    if _prac:
        out["next_steps"] = [
            f"Start with the practice set for {sp}.",
            "Attempt one timed drill.",
            "Add useful resources to your notes.",
        ]
    else:
        out["next_steps"] = [
            f"Pick one textbook chapter for {sp}.",
            "Watch the lecture recording first.",
            "Attempt a practice set after conceptual review.",
        ]
    out["confidence"] = confidence
    return out


_RX_CODING_MESSAGE = re.compile(
    r"\b(kod|code|örnek|example|implement|yaz|write|function|method|syntax)\b", re.I
)


def _compose_academic_qa(message: str, answer: str,
                         focus_topics: list[str],
                         confidence: str,
                         persona: Optional["PersonaProfile"] = None) -> dict[str, Any]:
    out = _empty_student_output("academic_qa")
    _short = persona and persona.preferred_answer_style == "short"
    out["title"] = "Answer summary"
    # Keep the raw model answer in response["answer"]; use a clean English
    # sentence here so structured fields are never contaminated with Turkish text.
    if answer and answer.strip():
        if focus_topics:
            _n = len(focus_topics)
            out["summary"] = (
                f"Answer retrieved from memory ({_n} topic(s) grounded). "
                "See the answer field for the full response."
            )
        else:
            # No academic keywords extracted — answer was generated from LLM
            # knowledge (zero retrieval tutoring path) or retrieval was empty.
            out["summary"] = (
                "Answer generated from knowledge. "
                "No stored memory records were matched for this query."
            )
    else:
        out["summary"] = "No grounded answer was produced."
    out["focus_topics"] = focus_topics[:5]
    if focus_topics:
        if _short:
            out["next_steps"] = [
                f"Key point: {focus_topics[0]}",
                "Verify with one practice problem.",
            ]
        else:
            out["next_steps"] = [
                f"Review {focus_topics[0]} in depth.",
                "Cross-check the answer with your class notes.",
                "Solve a practice problem to confirm understanding.",
            ]
    else:
        # Provide message-aware guidance rather than a generic "re-ask" prompt.
        if _RX_CODING_MESSAGE.search(message or ""):
            out["next_steps"] = [
                "Try running the example in your IDE.",
                "Modify the example to test edge cases.",
            ]
        else:
            out["next_steps"] = ["Re-ask with a more specific course or topic."]
    if _short:
        out["checklist"] = [
            "Key fact noted",
            "Source verified",
        ]
    else:
        out["checklist"] = [
            "Class notes reviewed",
            "Source memory verified",
            "Practice problem attempted",
        ]
    out["confidence"] = confidence
    return out


# ── Output-string sanitization ───────────────────────────────────────────────
# Final-mile sweep across every student-facing string to strip pipeline-leak
# artifacts (raw retrieval markers, kv pairs, BlindSpot box characters). Runs
# right before _build_student_output returns; the rules here mirror the cleanup
# already performed on individual snippets in `_clean_snippet`, but applied to
# whatever text composers may have spliced in from the model draft.
def _build_student_output(intent: str, message: str, answer: str,
                          sources: list[dict[str, Any]],
                          ontology: dict[str, Any],
                          footprint: dict[str, Any],
                          gate_report: dict[str, Any],
                          degraded: bool,
                          brief: Optional[dict[str, Any]] = None,
                          persona: Optional["PersonaProfile"] = None,
                          subintent: str = "") -> dict[str, Any]:
    """Compose the canonical ``student_output`` block.

    ``intent`` (the workspace) tells us *what the student is working toward*.
    ``subintent`` tells us *what they are asking right now*.  The output
    policy is resolved from the (intent, subintent) pair so that a conceptual
    question inside Exam Prep returns an explanation, not a planner.

    When ``brief`` is supplied, the message is a self-contained task brief
    and serves as the primary source of truth: memory-grounding risks are
    suppressed and replaced with brief-aware wording.
    """
    confidence = gate_report.get("overall_confidence", "low")
    if degraded and confidence == "high":
        confidence = "medium"
    # Strip live-footprint event records from the sources used by the
    # composer. Evidence drawer keeps the full list; Student Output must
    # not inherit "Student created … output: <prior title>" phrasing.
    sources = [s for s in sources if not _is_live_footprint_event_source(s)]
    # Reuse the focus_topics logic from study_output for consistency.
    blocks_text = " ".join(ontology.get("blocks", []) or [])
    haystack = "\n".join([answer or "", blocks_text])
    focus_topics: list[str] = []
    seen: set[str] = set()
    for kw in _promote_academic_keywords(haystack):
        if kw.lower() not in seen:
            seen.add(kw.lower())
            focus_topics.append(kw)
    for src in sources[:5]:
        topic = (src.get("course_or_topic") or "").strip()
        if topic and not _is_blocked_topic(topic) and topic.lower() not in seen:
            seen.add(topic.lower())
            focus_topics.append(topic)
    focus_topics = [t for t in focus_topics if not _is_blocked_topic(t)][:5]

    course = _course_anchor(message, sources, focus_topics)
    upcoming = footprint.get("upcoming_mentions") or []

    # Auto-derive subintent when not explicitly supplied so that direct calls
    # to this function (e.g. from tests or brief-mode paths) still route
    # correctly without requiring callers to pass a subintent.
    effective_subintent = subintent or _detect_subintent(message)

    # Workspaces that bypass subintent routing entirely (their content is
    # structurally fixed regardless of message phrasing).
    _policy_applied = False
    if intent == "email_draft":
        out = _compose_email_draft(message, answer, sources, course, confidence,
                                   persona=persona)
    elif intent == "course_memory":
        out = _compose_course_memory(message, sources, footprint, focus_topics, confidence,
                                     persona=persona)
    else:
        # For all other intents, resolve output policy from (intent, subintent)
        # so that the message content governs the response format, not the mode
        # alone.  This lets a conceptual question inside Exam Prep return an
        # explanation instead of schedule blocks and checklists.
        _policy_applied = True
        policy = _resolve_output_policy(intent, effective_subintent)

        if policy == "planner":
            out = _compose_exam_prep(message, course, focus_topics, upcoming, confidence,
                                     persona=persona) if intent == "exam_prep" else \
                  _compose_study_plan(message, course, focus_topics, upcoming, confidence,
                                      persona=persona)
        elif policy == "strategy":
            # Exam strategy: topic list + priority, no schedule blocks.
            out = _compose_academic_qa(message, answer, focus_topics, confidence,
                                       persona=persona)
            out["title"] = out.get("title") or "Exam Strategy"
        elif policy == "coding":
            out = _compose_academic_qa(message, answer, focus_topics, confidence,
                                       persona=persona)
        elif policy == "resources":
            out = _compose_resources(message, focus_topics, course, confidence,
                                     persona=persona)
        else:  # "explanation" (default) — and original assignment_help
            if intent == "assignment_help":
                out = _compose_assignment_help(message, answer, sources, course,
                                               focus_topics, confidence, persona=persona)
            else:
                out = _compose_academic_qa(message, answer, focus_topics, confidence,
                                           persona=persona)

    # Composers call _empty_student_output with their own intent label; restore
    # the workspace intent so callers always see the mode the student is in.
    out["intent"] = intent
    out["subintent"] = effective_subintent

    # Enforce output contract: schedule_blocks and checklist are planner-only
    # fields.  Non-planner composers (academic_qa, etc.) may populate checklist
    # with generic study steps — clear them so the UI never shows planning
    # scaffolding for a conceptual or coding answer.
    # Only applies to intents that went through policy dispatch; email_draft and
    # course_memory manage their own output structure.
    if _policy_applied:
        _resolved = _resolve_output_policy(intent, effective_subintent)
        if _resolved not in ("planner",):
            out["schedule_blocks"] = []
            out["checklist"] = []

    # Risks: brief mode replaces memory-grounding warnings with brief-aware
    # wording; non-brief mode merges intent-specific risks with gate-derived
    # ones as before.
    if brief is not None:
        existing = [
            r for r in (out.get("risks") or [])
            if isinstance(r, str) and not _is_memory_grounding_risk(r)
        ]
        brief_risks = _brief_risks(brief, message, degraded)
        out["risks"] = list(dict.fromkeys(existing + brief_risks))[:5]
    else:
        gate_risks = _risks_from_gates(gate_report, degraded, len(sources), effective_subintent)
        out["risks"] = list(dict.fromkeys((out.get("risks") or []) + gate_risks))[:5]
    return _sanitize_student_output(out)


# ─────────────────────────────────────────────────────────────────────────────
#  Workspace history (lightweight JSON persistence)
# ─────────────────────────────────────────────────────────────────────────────
#
# Single-user assumption matches the rest of the app — there is no auth and no
# per-user partitioning. A simple JSON file at ``data/student_agent_history.json``
# stores the most recent 20 chat responses (newest first). The store is
# deliberately defensive: missing file, malformed JSON, or write failures
# never raise out of the route handler — at worst the UI shows an empty list.

