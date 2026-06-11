"""services/api/student_agenda.py — deadline-aware agenda from structured profile.

Why this exists
---------------
The chat path answers via semantic vector retrieval, which is the right tool for
"when is the Blockchain presentation?" but the WRONG tool for the question a
student actually asks most: "what's coming up / what should I work on?" That
needs AGGREGATION across every deadline, sorted by date — not a top-k similarity
match. So those queries used to fall through to "Bunu hafızamda bulamadım."

This module answers them deterministically from the structured Lumi profile
(assignments + exams, each carrying a `days_offset` relative to today), producing
a complete, correctly-ordered, prioritised digest. No LLM, no vector search — so
the most useful answer is also the most reliable one.
"""

from __future__ import annotations

import re
from datetime import date, timedelta
from typing import Any, Optional

# Queries that ask the student to look across ALL their upcoming work, rather
# than naming one specific course/exam (which the retrieval path handles well).
_DEADLINE_QUERY_RX = re.compile(
    r"\byaklaşan\b"
    r"|teslimler(im|in)?|ödevler(im|in)?|sınavlar(ım|ın)?|ödevlerim|sınavlarım"
    r"|bu\s+hafta|bu\s+ay|önümüzdeki|gelecek\s+hafta"
    r"|en\s+yakın\s+(teslim|ödev|sınav|son\s+tarih)"
    r"|neye\s+(öncelik|odaklan)|hangi\s+(ödev|sınav).*(öncelik|önce)"
    r"|öncelik\s+ver|önceliklendir"
    r"|ajanda|yapılacaklar|to-?do|neler\s+var"
    r"|what'?s?\s+due|upcoming\s+(assignment|exam|deadline|task)"
    r"|my\s+(assignments|exams|deadlines|tasks)|due\s+dates?",
    re.I,
)

# Narrowers within a deadline query.
_EXAM_ONLY_RX = re.compile(r"sınav|exam|quiz|vize|final|midterm", re.I)
_ASSIGN_ONLY_RX = re.compile(r"ödev|teslim|assignment|homework|lab|rapor|proje|sunum", re.I)
_THIS_WEEK_RX = re.compile(r"bu\s+hafta|this\s+week|önümüzdeki\s+(7|yedi)|gelecek\s+hafta", re.I)
_NEAREST_RX = re.compile(r"en\s+yakın|nearest|next\s+(deadline|due|assignment|exam)", re.I)


def is_deadline_query(message: str, mode: Optional[str] = None) -> bool:
    """True when the message asks for an aggregate view of upcoming work."""
    return bool(_DEADLINE_QUERY_RX.search(message or ""))


def _course_name(course_id: str, courses: list[dict]) -> str:
    for c in courses:
        if c.get("id") == course_id:
            return c.get("name") or course_id or ""
    return course_id or ""


def _human_when(days: int) -> str:
    if days < 0:
        return f"{abs(days)} gün geçti"
    if days == 0:
        return "bugün"
    if days == 1:
        return "yarın"
    return f"{days} gün sonra"


def build_deadline_digest(
    profile: dict[str, Any],
    message: str = "",
    today: Optional[date] = None,
) -> dict[str, Any]:
    """Return upcoming assignments + exams, dated and sorted by nearest first.

    Honours the query flavour: exam-only / assignment-only, "this week", and
    "nearest". Past-due items (days_offset < 0) and completed assignments are
    excluded.
    """
    today = today or date.today()
    courses = profile.get("courses", []) or []

    want_exam = bool(_EXAM_ONLY_RX.search(message)) and not _ASSIGN_ONLY_RX.search(message)
    want_assign = bool(_ASSIGN_ONLY_RX.search(message)) and not _EXAM_ONLY_RX.search(message)
    this_week = bool(_THIS_WEEK_RX.search(message))
    nearest_only = bool(_NEAREST_RX.search(message))

    items: list[dict[str, Any]] = []

    if not want_exam:
        for a in profile.get("assignments", []) or []:
            off = a.get("days_offset")
            if off is None or off < 0:
                continue
            if str(a.get("status", "")).lower() in {"done", "completed", "submitted"}:
                continue
            items.append({
                "kind": "assignment",
                "title": a.get("title", "Ödev"),
                "course": _course_name(a.get("course_id", ""), courses),
                "days": off,
                "date": (today + timedelta(days=off)).isoformat(),
                "when": _human_when(off),
                "priority": a.get("priority", ""),
                "topics": [],
            })

    if not want_assign:
        for e in profile.get("exams", []) or []:
            off = e.get("days_offset")
            if off is None or off < 0:
                continue
            items.append({
                "kind": "exam",
                "title": e.get("title", "Sınav"),
                "course": _course_name(e.get("course_id", ""), courses),
                "days": off,
                "date": (today + timedelta(days=off)).isoformat(),
                "when": _human_when(off),
                "priority": "high",
                "topics": e.get("topics", []) or [],
            })

    items.sort(key=lambda it: it["days"])

    if this_week:
        items = [it for it in items if it["days"] <= 7]
    if nearest_only:
        items = items[:1]

    return {
        "items": items,
        "scope": "exam" if want_exam else "assignment" if want_assign else "all",
        "this_week": this_week,
        "nearest_only": nearest_only,
    }


def compose_deadline_answer(digest: dict[str, Any]) -> str:
    """Render a clean, student-facing Turkish answer from the digest."""
    items = digest.get("items", [])
    if not items:
        scope = digest.get("scope")
        what = "sınav" if scope == "exam" else "ödev/teslim" if scope == "assignment" else "yaklaşan teslim ya da sınav"
        if digest.get("this_week"):
            return f"Bu hafta için kayıtlı {what} görünmüyor. 🎉"
        return f"Kayıtlarında yaklaşan {what} görünmüyor. 🎉"

    header = "📅 Yaklaşan teslim ve sınavların (tarihe göre):"
    if digest.get("scope") == "exam":
        header = "📅 Yaklaşan sınavların (tarihe göre):"
    elif digest.get("scope") == "assignment":
        header = "📅 Yaklaşan teslimlerin (tarihe göre):"
    if digest.get("nearest_only"):
        header = "⏰ En yakın olan:"

    lines = [header, ""]
    for i, it in enumerate(items, 1):
        tag = "📝" if it["kind"] == "assignment" else "📚"
        prio = " · ⚠️ yüksek öncelik" if str(it.get("priority", "")).lower() == "high" else ""
        course = f" — {it['course']}" if it.get("course") else ""
        line = f"{i}. {tag} {it['title']}{course} — {it['when']} ({it['date']}){prio}"
        if it.get("topics"):
            line += f"\n   Konular: {', '.join(it['topics'])}"
        lines.append(line)

    # A short, useful nudge based on the nearest item.
    nearest = items[0]
    if nearest["days"] <= 1:
        lines.append(f"\n👉 En acil: **{nearest['title']}** — {nearest['when']}. Bugün buna başlamanı öneririm.")
    elif nearest["days"] <= 3:
        lines.append(f"\n👉 En yakın teslim **{nearest['title']}** ({nearest['when']}). Planını buna göre yap.")

    return "\n".join(lines)


def deadline_sources(digest: dict[str, Any]) -> list[dict[str, Any]]:
    """Build evidence-drawer source cards from the digest items (grounding proof)."""
    cards: list[dict[str, Any]] = []
    for i, it in enumerate(digest.get("items", []), 1):
        body = f"{it['title']} ({it['course']}) — {it['kind']} due {it['date']}"
        cards.append({
            "rank": i,
            "body": body,
            "meta": {"source_type": "academic_profile", "kind": it["kind"], "date": it["date"]},
        })
    return cards
