"""services/api/student_formatter.py — Response formatting and sanitization.

Extracted from student_agent_routes.py.

Public API:
    GATE_LABELS, GATE_FAIL_GUIDANCE
    _clean_snippet(raw) -> (body, meta)
    _split_vector_context(block) -> list[dict]
    _make_source_card(rank, body, meta) -> dict
    _sanitize_answer(answer, has_sources) -> str
    _split_ontology(block) -> dict
    _structure_gates(report) -> dict
    _build_footprint_summary(status) -> dict
    _detect_language(text) -> str
    _sanitize_str(s) -> str
    _sanitize_student_output(out) -> dict
    _is_live_footprint_event_source(src) -> bool
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Optional


def _project_root() -> Path:
    # src/services/api/student_formatter.py → project root is 3 levels up.
    return Path(__file__).resolve().parents[3]


_NO_MEMORY_PHRASE = "Bunu hafızamda bulamadım."

_RX_FOOTPRINT_EVENT = re.compile(
    r"Student\s+created\s+\w+(?:_\w+)*\s+output\s*:[^\n]*"
    r"|Original\s+request\s*:[^\n]*",
    re.I,
)
_FALLBACK_NOTE = "I found related memory records, but some details may be incomplete."

GATE_LABELS: dict[str, str] = {
    "C1":      "PII safety",
    "C2":      "Grounding",
    "C2_DEV":  "Code grounding",
    "C3":      "Ontology compliance",
    "C3_AGILE": "Agile compliance",
    "C4":      "Hallucination check",
    "C5":      "Role compliance",
    "C6":      "Anti-sycophancy",
    "C7":      "Blindspot disclosure",
    "C8":      "Acceptance criteria",
    "C9":      "Ontology attribution",
    "C_STAB":  "Output stability",
    "A1":      "Stability",
}

# Per-gate guidance shown in the "main warning / recommended action" strip.
GATE_FAIL_GUIDANCE: dict[str, tuple[str, str]] = {
    "C1": ("Raw PII detected in the answer.",
           "Do not share this answer outside the workspace."),
    "C2": ("Answer is not grounded in your footprint memory.",
           "Try rephrasing or pick a topic from your recent courses."),
    "C3": ("Answer conflicts with the academic ontology.",
           "Re-ask using terminology from your course list."),
    "C4": ("Possible hallucination markers detected.",
           "Cross-check the answer with your textbook before relying on it."),
    "C5": ("Role boundary violation in the answer.",
           "Ask only about your own academic context."),
    "C6": ("Answer style flagged as sycophantic.",
           "Re-ask requesting a critical, neutral response."),
    "C7": ("Empty memory but missing blindspot disclosure.",
           "Treat the answer as unverified."),
    "C9": ("Answer relies on academic structure without naming its source.",
           "Treat structural claims as general guidance."),
    "C_STAB": ("The answer was reformatted for clarity.",
               "No action needed."),
    "A1": ("REDO loop did not close cleanly.",
           "Retry the question."),
}

# Heuristic regexes for footprint summary extraction (over masked text).
_RX_COURSE  = re.compile(r"\b(?:[A-Z]{2,4}\s?\d{3,4}|[A-ZÇĞİÖŞÜ][A-Za-zÇĞİÖŞÜçğıöşü]+\s+\d{2,4}|MATH|PHYS|HIST|CHEM|BIO|CS|EE)\b")
_RX_DATE    = re.compile(r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}[./]\d{1,2}(?:[./]\d{2,4})?)\b")
_RX_UPCOMING = re.compile(r"\b(?:exam|midterm|final|quiz|assignment|due|deadline|sınav|ödev|teslim)\b", re.I)
_RX_WEAK    = re.compile(r"\b(?:weak|low|fail|missed|absent|incomplete|zayıf|eksik)\b", re.I)

# ── Snippet-cleanup regexes ─────────────────────────────────────────────────
# Structured footprint syntax: [TAG][timestamp] src=... course=... text=...
_RX_TAG_PREFIX  = re.compile(r"^\s*\[(?P<tag>[A-Z_]+)\](?:\[(?P<ts>[^\]]+)\])?\s*", re.I)
_RX_KV_PAIR     = re.compile(r"(?P<key>\w+)\s*=\s*(?P<val>\"[^\"]*\"|'[^']*'|\S+)")
_RX_BLINDSPOT_BOX = re.compile(r"^[\s┌│└─━╔╚╗╝║═]+.*$", re.M)
_TAG_TO_TYPE: dict[str, str] = {
    "EMAIL": "email", "LMS": "lms", "MAIL": "email", "NOTE": "note",
    "EXAM": "exam", "QUIZ": "quiz", "ASSIGNMENT": "assignment",
    "REMINDER": "reminder", "LECTURE": "lecture", "FOOTPRINT": "footprint",
}

# Turkish narrative footprint line shapes (from src/data/masked/footprints_masked.txt).
_RX_NARR_DATE   = re.compile(r"^(\d{4}-\d{2}-\d{2})\s*[:：]\s*")
_RX_NARR_EMAIL  = re.compile(r"^E[-]?posta\s*[:：]\s*", re.I)
_RX_NARR_REMIND = re.compile(r"^Hatırlatma\s*[:：]\s*", re.I)
_RX_NARR_LECT   = re.compile(r"^Ders\s*[:：]\s*", re.I)
_RX_NARR_USER   = re.compile(r"^\[USER_NAME_MASKED\]\s*[:：]\s*")

def _clean_snippet(raw: str) -> tuple[str, dict[str, Any]]:
    """Strip raw footprint syntax → readable body + parsed metadata.

    Handles two shapes:
      1) Structured: ``[EMAIL][2026-04-01] src=lms course=PHYS101 text=Newton``
      2) Turkish narrative: ``2026-02-10: COM 8090 dersi …``,
         ``E-posta: …``, ``Hatırlatma: …``, ``Ders: …``, ``[USER_NAME_MASKED]: …``

    Returns ``(body, meta)`` where ``meta`` may carry
    ``{source_type, timestamp, course_or_topic}``.
    """
    if not raw:
        return "", {}
    text = raw.strip()
    meta: dict[str, Any] = {}

    # ── Structured form first ──────────────────────────────────────────────
    m_tag = _RX_TAG_PREFIX.match(text)
    if m_tag:
        tag = (m_tag.group("tag") or "").upper()
        ts = m_tag.group("ts")
        if tag and tag in _TAG_TO_TYPE:
            meta["source_type"] = _TAG_TO_TYPE[tag]
        if ts:
            meta["timestamp"] = ts.strip()
        rest = text[m_tag.end():]
        # `text=...` is multi-word and conventionally trailing; everything
        # after it belongs to the body. Split there first.
        m_text = re.search(r"\btext\s*=\s*", rest, re.I)
        if m_text:
            head, body = rest[:m_text.start()], rest[m_text.end():]
        else:
            head, body = rest, ""
        # Parse single-word kv pairs from the head (src=, course=, etc).
        for m_kv in _RX_KV_PAIR.finditer(head):
            key = m_kv.group("key").lower()
            val = m_kv.group("val").strip().strip("\"'")
            if key == "course":
                meta["course_or_topic"] = val
        # Strip parsed kv pairs out of the head; whatever remains joins body.
        head_remainder = _RX_KV_PAIR.sub("", head).strip()
        text = (head_remainder + " " + body).strip() if body else head_remainder

    # ── Turkish narrative shapes ───────────────────────────────────────────
    m_date = _RX_NARR_DATE.match(text)
    if m_date and "timestamp" not in meta:
        meta["timestamp"] = m_date.group(1)
        meta.setdefault("source_type", "footprint")
        text = text[m_date.end():]
    elif _RX_NARR_EMAIL.match(text):
        meta.setdefault("source_type", "email")
        text = _RX_NARR_EMAIL.sub("", text, count=1)
    elif _RX_NARR_REMIND.match(text):
        meta.setdefault("source_type", "reminder")
        text = _RX_NARR_REMIND.sub("", text, count=1)
    elif _RX_NARR_LECT.match(text):
        meta.setdefault("source_type", "lecture")
        text = _RX_NARR_LECT.sub("", text, count=1)
    elif _RX_NARR_USER.match(text):
        meta.setdefault("source_type", "note")
        text = _RX_NARR_USER.sub("", text, count=1)

    # Default source type if nothing matched.
    meta.setdefault("source_type", "footprint")

    # Course code if we haven't grabbed one already.
    if "course_or_topic" not in meta:
        m_course = _RX_COURSE.search(text)
        if m_course:
            meta["course_or_topic"] = m_course.group(0)

    # Timestamp if we haven't grabbed one already.
    if "timestamp" not in meta:
        m_ts = _RX_DATE.search(text)
        if m_ts:
            meta["timestamp"] = m_ts.group(0)

    # Final cosmetic cleanup: collapse whitespace; drop stray bracket leftovers.
    text = re.sub(r"\s+", " ", text).strip(" .,-—:;")
    return text, meta


def _split_vector_context(context_block: str) -> list[dict[str, Any]]:
    """Parse the VectorMemory.retrieve() context block into source cards.

    Drops empty/near-empty entries, deduplicates by normalized body, and
    renumbers ranks ``1..N`` so the UI shows clean, sequential cards.

    The block format (see src/pipeline/shared.py:127):
        === VECTOR MEMORY (...) ===
        [Result 1]
        <doc>
        ---
        [Result 2]
        ...
        === END VECTOR MEMORY ===
    """
    if not context_block or context_block.startswith("[ChromaDB query error"):
        return []

    chunks: list[str] = []
    current: list[str] = []
    for line in context_block.splitlines():
        line = line.rstrip()
        if line.startswith("=== VECTOR MEMORY") or line.startswith("=== END VECTOR MEMORY"):
            continue
        if re.match(r"\[Result\s+\d+\]", line) or line == "---":
            if current:
                chunks.append("\n".join(current).strip())
                current = []
            continue
        current.append(line)
    if current:
        chunks.append("\n".join(current).strip())

    seen: set[str] = set()
    sources: list[dict[str, Any]] = []
    for raw in chunks:
        body, meta = _clean_snippet(raw)
        if not body or len(body.strip()) < 8:
            continue
        norm = re.sub(r"\s+", " ", body.lower()).strip()
        if norm in seen:
            continue
        seen.add(norm)
        sources.append(_make_source_card(len(sources) + 1, body, meta))
    return sources


def _make_source_card(rank: int, body: str, meta: dict[str, Any]) -> dict[str, Any]:
    return {
        "rank": rank,
        "snippet": body[:600],  # cap to keep the response small
        "source_type": meta.get("source_type", "footprint"),
        "timestamp": meta.get("timestamp"),
        "course_or_topic": meta.get("course_or_topic"),
    }


def _sanitize_answer(answer: str, has_sources: bool) -> str:
    """Scrub pipeline-leak artifacts from the top-level model answer.

    Always runs (regardless of `has_sources`) so injected retrieval labels,
    ontology brackets, BLOKLANDI literals, and Turkish prompt-echo phrases
    never reach the UI. The full regex set in `_ANSWER_SCRUB_REGEXES` is
    applied line-by-line; the legacy "no memory phrase" stripping and the
    BlindSpot box-line filter still run when sources are present.
    """
    if not answer:
        return ""

    cleaned = answer
    for rx in _ANSWER_SCRUB_REGEXES:
        cleaned = rx.sub(" ", cleaned)

    if has_sources:
        # When real memory cards exist, drop the contradictory
        # "no memory" sentence so the answer doesn't argue with itself.
        cleaned = re.sub(
            r"\s*" + re.escape(_NO_MEMORY_PHRASE) + r"\s*", " ", cleaned,
        )

    # Drop residual lines that are nothing but punctuation / box-drawing
    # / leftover separators after the regex sweep.
    kept_lines: list[str] = []
    for ln in cleaned.splitlines():
        stripped = ln.strip()
        if not stripped:
            kept_lines.append("")
            continue
        if re.match(r"^[\s┌│└─━╔╚╗╝║═=─\-]+$", stripped):
            continue
        # Collapse intra-line multi-space runs once per line.
        kept_lines.append(_RX_MULTI_WS.sub(" ", ln))
    cleaned = "\n".join(kept_lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()

    if has_sources and len(re.sub(r"\s+", "", cleaned)) < 12:
        cleaned = (cleaned + "\n\n" + _FALLBACK_NOTE).strip()
    return cleaned


def _split_ontology(block: str) -> dict[str, Any]:
    if not block or block.startswith("[ONTOLOGY"):
        return {"available": False, "blocks": [], "concepts_used": [], "relations_used": []}
    blocks: list[str] = []
    concepts: set[str] = set()
    relations: set[str] = set()
    for line in block.splitlines():
        line = line.strip()
        if not line or line.startswith("==="):
            continue
        blocks.append(line)
        if line.startswith("[Exam]"):
            concepts.update({"Exam", "Course"})
            relations.add("Exam → Course")
        elif line.startswith("[Person]"):
            concepts.update({"Person", "Agent"})
            relations.add("Person → Agent")
        elif line.startswith("[Role]"):
            concepts.add("Role")
            relations.add("Agent → Role")
    return {
        "available": True,
        "blocks": blocks[:30],
        "concepts_used": sorted(concepts),
        "relations_used": sorted(relations),
    }


def _structure_gates(report: dict[str, Any]) -> dict[str, Any]:
    """Translate evaluator output into UI-friendly structure with confidence."""
    if not report or "gates" not in report:
        return {
            "conjunction": False,
            "active_gates": [],
            "gates": {},
            "overall_confidence": "low",
            "main_warning": "Gate validation unavailable.",
            "recommended_user_action": "Treat this answer as unverified.",
        }
    raw_gates = report.get("gates", {})
    active = list(report.get("active_gates", []))
    structured_gates: dict[str, Any] = {}
    failures: list[str] = []
    for code, entry in raw_gates.items():
        passed = bool(entry.get("pass"))
        evidence = entry.get("evidence", "")
        status = "PASS" if passed else "FAIL"
        structured_gates[code] = {
            "pass": passed,
            "label": GATE_LABELS.get(code, code),
            "evidence": evidence,
            "status": status,
        }
        if not passed:
            failures.append(code)
    # Add SKIP rows for gates listed in active_gates but not in the report,
    # so the UI table is stable.
    for code in active:
        if code not in structured_gates:
            structured_gates[code] = {
                "pass": False,
                "label": GATE_LABELS.get(code, code),
                "evidence": "Gate skipped for this role/path.",
                "status": "SKIP",
            }
    conjunction = bool(report.get("conjunction"))
    if conjunction:
        confidence = "high"
        main_warning = None
        action = None
    else:
        critical = {"C1", "C2", "C4"}
        if any(code in critical for code in failures):
            confidence = "low"
        else:
            confidence = "medium"
        first_fail = next((c for c in failures if c in GATE_FAIL_GUIDANCE), failures[0] if failures else None)
        if first_fail and first_fail in GATE_FAIL_GUIDANCE:
            main_warning, action = GATE_FAIL_GUIDANCE[first_fail]
        else:
            main_warning = "Gate validation flagged a concern."
            action = "Review the gate panel for details."
    return {
        "conjunction": conjunction,
        "active_gates": active,
        "gates": structured_gates,
        "overall_confidence": confidence,
        "main_warning": main_warning,
        "recommended_user_action": action,
    }


def _build_footprint_summary(status: dict[str, Any]) -> dict[str, Any]:
    """Enrich the basic file probe with heuristic course/exam signals."""
    if not status.get("available"):
        return {**status, "recent_course_signals": [], "weak_hints": [], "upcoming_mentions": []}
    path = _project_root() / status["file"]
    try:
        with path.open("r", encoding="utf-8", errors="replace") as f:
            lines = [ln.strip() for ln in f if ln.strip()]
    except Exception:
        lines = []
    courses: list[str] = []
    upcoming: list[str] = []
    weak: list[str] = []
    for line in lines:
        if _RX_UPCOMING.search(line):
            upcoming.append(line[:120])
        elif _RX_COURSE.search(line):
            courses.append(line[:120])
        if _RX_WEAK.search(line):
            weak.append(line[:120])
    return {
        **status,
        "recent_course_signals": courses[-5:][::-1],  # last 5, newest first
        "weak_hints": weak[:5],
        "upcoming_mentions": upcoming[-5:][::-1],
    }


def _detect_language(text: str) -> str:
    if not text:
        return "unknown"
    if re.search(r"[ğşıİĞŞı]", text):
        return "tr"
    tr_words = re.findall(
        r"\b(?:bunu|hafıza|akademik|sınav|ders|öğrenci|yapıya|göre)\b",
        text, re.I,
    )
    if tr_words:
        return "tr"
    if re.search(r"\b(?:the|and|with|exam|course|student)\b", text, re.I):
        return "en"
    return "unknown"

_RX_BOX_CHARS = re.compile(r"[┌│└─━╔╚╗╝║═]+")
_RX_BRACKETED_TAG = re.compile(r"\[[A-Za-z_][A-Za-z0-9_ ]*\]")
_RX_RESULT_MARK = re.compile(r"\[Result\s+\d+\]", re.I)
_RX_KV_FRAGMENT = re.compile(r"\b(?:src|course|text|tag|user)\s*=\s*\S+", re.I)
_RX_EQ_SEPARATOR = re.compile(r"={3,}[^=\n]*={3,}")
_RX_EQ_RUN = re.compile(r"={3,}")
_RX_VECTOR_MEM_LITERAL = re.compile(r"\bVECTOR\s*MEMORY\b", re.I)
_RX_ONTOLOGY_LITERAL = re.compile(r"\bONTOLOGY\s*CONTEXT\b", re.I)
_RX_BLOKLANDI = re.compile(r"\bBLOKLANDI\b", re.I)
_RX_TR_VECTOR_MEM_PHRASE = re.compile(
    r"Vector\s*Memory'?(?:den|ye|ya|de|da)?"
    r"(?:\s*(?:aldı[kğ]ım[ıi]z[ıi]?|gelen|getirdi[kğ]i|ç[ıi]kard[ıi][kğ]ım[ıi]z))?",
    re.I,
)
_RX_TR_ONTOLOGY_PHRASE = re.compile(
    r"Ontoloji\s*ba[ğg]lam[ıi]ndan?"
    r"(?:\s*(?:aldı[kğ]ım[ıi]z[ıi]?|gelen|getirdi[kğ]i|ç[ıi]kard[ıi][kğ]ım[ıi]z))?",
    re.I,
)
_RX_PATH_LEAK = re.compile(r"\b[a-z_][a-z0-9_]*/[a-z_][a-z0-9_]*\.py\b", re.I)
_RX_COURSE_CODE = re.compile(r"\b[A-Z]{2,4}\d{3,5}\b")
_RX_AGENT_ALIAS = re.compile(
    r"\b\w+(?:Student|Instructor|Researcher|Head)Agent\b", re.I,
)
_RX_EXAM_ALIAS = re.compile(r"\b(?:midterm|final|quiz)\d+\b", re.I)
_RX_MULTI_WS = re.compile(r"\s{2,}")

# Regex set applied to top-level response['answer'] to scrub pipeline leaks.
# Order matters: literals/phrases first, then bracketed/equation tags, then
# fragment-level cleanup. Each substitutes with a single space; a final
# whitespace collapse normalises spacing.
_ANSWER_SCRUB_REGEXES: tuple[re.Pattern, ...] = (
    _RX_FOOTPRINT_EVENT,
    _RX_TR_VECTOR_MEM_PHRASE,
    _RX_TR_ONTOLOGY_PHRASE,
    _RX_VECTOR_MEM_LITERAL,
    _RX_ONTOLOGY_LITERAL,
    _RX_EQ_SEPARATOR,
    _RX_EQ_RUN,
    _RX_RESULT_MARK,
    _RX_BRACKETED_TAG,
    _RX_KV_FRAGMENT,
    _RX_BLOKLANDI,
    _RX_BOX_CHARS,
    _RX_PATH_LEAK,
    _RX_COURSE_CODE,
    _RX_AGENT_ALIAS,
    _RX_EXAM_ALIAS,
)


def _sanitize_str(s: str) -> str:
    if not s:
        return s or ""
    out = s
    for rx in (_RX_BOX_CHARS, _RX_EQ_SEPARATOR, _RX_VECTOR_MEM_LITERAL,
               _RX_BRACKETED_TAG, _RX_RESULT_MARK, _RX_KV_FRAGMENT,
               _RX_BLOKLANDI, _RX_FOOTPRINT_EVENT,
               _RX_TR_VECTOR_MEM_PHRASE, _RX_TR_ONTOLOGY_PHRASE):
        out = rx.sub(" ", out)
    out = _RX_MULTI_WS.sub(" ", out)
    return out.strip()


def _sanitize_student_output(out: dict[str, Any]) -> dict[str, Any]:
    """Strip pipeline-leak artifacts from every string field in `out`."""
    if not isinstance(out, dict):
        return out
    for key in ("title", "summary", "draft"):
        v = out.get(key)
        if isinstance(v, str):
            out[key] = _sanitize_str(v)
    for key in ("focus_topics", "next_steps", "checklist",
                "schedule_blocks", "risks"):
        v = out.get(key)
        if isinstance(v, list):
            out[key] = [_sanitize_str(x) if isinstance(x, str) else x for x in v]
    email = out.get("email")
    if isinstance(email, dict):
        for k in ("subject", "body", "tone"):
            if isinstance(email.get(k), str):
                email[k] = _sanitize_str(email[k])
    resources = out.get("resources")
    if isinstance(resources, list):
        for r in resources:
            if isinstance(r, dict):
                for k in ("label", "note", "type"):
                    if isinstance(r.get(k), str):
                        r[k] = _sanitize_str(r[k])
    return out


def _is_live_footprint_event_source(src: dict[str, Any]) -> bool:
    """True if a source card looks like a chat-turn live-footprint record.

    Such records are useful for audit (Evidence drawer) but must never
    inject prior intent/title text into a fresh Student Output."""
    if not isinstance(src, dict):
        return False
    snippet = (src.get("snippet") or src.get("text") or "") if isinstance(src, dict) else ""
    if not isinstance(snippet, str):
        return False
    return bool(_RX_FOOTPRINT_EVENT.search(snippet))

