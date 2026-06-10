"""shared/academic_patterns.py — academic keyword + date detection (single source).

Consolidates the academic-signal regexes that were previously scattered across
student_agent_routes.py (_RX_UPCOMING, _RX_COURSE, _INTENT_KEYWORDS) and
pipeline/shared.py (_COURSE_SIGNAL_RE) so the email extractor and the existing
routes can share one definition.

Two responsibilities:
  1. classify_academic_kind(text) — assignment | homework | exam | quiz |
     deadline | submission | None  (deterministic prefilter)
  2. parse_due_date(text, ref) — best-effort absolute date (YYYY-MM-DD) from
     TR/EN absolute, ISO, numeric, and relative ("tomorrow", "next Friday",
     "23 Mayıs", "yarın") expressions. Dependency-free (stdlib only).
"""

from __future__ import annotations

import re
from datetime import date, timedelta
from typing import Optional

# ─────────────────────────────────────────────────────────────────────────────
#  Academic kind detection  (ordered: specific → generic)
# ─────────────────────────────────────────────────────────────────────────────

# Maps an academic task kind to its detection pattern (TR + EN). Order matters:
# exam/quiz before the generic deadline/submission so "final exam deadline"
# classifies as exam, not deadline.
ACADEMIC_KIND_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("exam", re.compile(
        r"\b(exam|midterm|final|vize|final\s*s[ıi]nav[ıi]?|ara\s*s[ıi]nav|s[ıi]nav)\b", re.I)),
    ("quiz", re.compile(r"\b(quiz|k[ıi]sa\s*s[ıi]nav|test)\b", re.I)),
    ("homework", re.compile(r"\b(homework|ev\s*[öo]devi)\b", re.I)),
    ("assignment", re.compile(r"\b(assignment|[öo]dev|proje|project|lab\s*report|rapor)\b", re.I)),
    ("submission", re.compile(r"\b(submission|submit|teslim|y[üu]kle|upload|hand\s*in)\b", re.I)),
    ("deadline", re.compile(r"\b(deadline|due\s*date|due\b|son\s*tarih|son\s*g[üu]n|teslim\s*tarihi)\b", re.I)),
]

# Course-code / academic-signal detector reused from pipeline/shared._COURSE_SIGNAL_RE,
# widened with the department prefixes that footprint summary already recognises.
COURSE_SIGNAL_RE = re.compile(
    r"\b(COM|OR|DM|CS|MAT|FIZ|KIM|EE|ME|IE|SE|CE|MATH|PHYS|HIST|CHEM|BIO|ENG)\s?\d{2,5}\b"
    r"|s[ıi]nav|exam|final|midterm|vize|[öo]dev|assignment|homework|quiz"
    r"|d[öo]nem|course|\bders\b|deadline|teslim",
    re.IGNORECASE,
)


def has_academic_signal(text: str) -> bool:
    """True if the text contains any academic keyword or course code."""
    return bool(COURSE_SIGNAL_RE.search(text or ""))


def classify_academic_kind(text: str) -> Optional[str]:
    """Return the academic task kind for `text`, or None if no signal.

    One of: exam | quiz | homework | assignment | submission | deadline.
    """
    t = text or ""
    for kind, rx in ACADEMIC_KIND_PATTERNS:
        if rx.search(t):
            return kind
    return None


# ─────────────────────────────────────────────────────────────────────────────
#  Date parsing  (stdlib only — no dateutil dependency)
# ─────────────────────────────────────────────────────────────────────────────

_TR_MONTHS = {
    "ocak": 1, "şubat": 2, "subat": 2, "mart": 3, "nisan": 4, "mayıs": 5, "mayis": 5,
    "haziran": 6, "temmuz": 7, "ağustos": 8, "agustos": 8, "eylül": 9, "eylul": 9,
    "ekim": 10, "kasım": 11, "kasim": 11, "aralık": 12, "aralik": 12,
}
_EN_MONTHS = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7, "aug": 8,
    "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12,
}
_MONTHS = {**_TR_MONTHS, **_EN_MONTHS}

_WEEKDAYS = {
    "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3, "friday": 4,
    "saturday": 5, "sunday": 6,
    "pazartesi": 0, "salı": 1, "sali": 1, "çarşamba": 2, "carsamba": 2,
    "perşembe": 3, "persembe": 3, "cuma": 4, "cumartesi": 5, "pazar": 6,
}

_RX_ISO = re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b")
# Day-first numeric date; accepts . / - separators (e.g. 18/05/2026, 18-05-2026,
# 18.5.26). ISO (YYYY-MM-DD) is matched earlier so the 4-digit year never lands
# in the first group here.
_RX_NUMERIC = re.compile(r"\b(\d{1,2})[./-](\d{1,2})(?:[./-](\d{2,4}))?\b")
# "23 Mayıs 2026" / "23 May" / "May 23" / "May 23, 2026"
_RX_DAY_MONTH = re.compile(
    r"\b(\d{1,2})\s+([A-Za-zçğıöşüÇĞİÖŞÜ]+)(?:\s+(\d{4}))?\b")
_RX_MONTH_DAY = re.compile(
    r"\b([A-Za-zçğıöşüÇĞİÖŞÜ]+)\s+(\d{1,2})(?:,?\s+(\d{4}))?\b")


def _safe_date(y: int, m: int, d: int) -> Optional[date]:
    try:
        return date(y, m, d)
    except ValueError:
        return None


def _parse_relative(text: str, ref: date) -> Optional[str]:
    """Resolve relative date expressions (today/tomorrow/in N days/weekday)."""
    low = text.lower()
    if re.search(r"\b(today|bug[üu]n)\b", low):
        return ref.isoformat()
    if re.search(r"\b(tomorrow|yar[ıi]n)\b", low):
        return (ref + timedelta(days=1)).isoformat()
    m = re.search(r"\bin\s+(\d{1,2})\s+days?\b", low) or re.search(r"\b(\d{1,2})\s+g[üu]n\s+i[çc]inde\b", low)
    if m:
        return (ref + timedelta(days=int(m.group(1)))).isoformat()
    wd = re.search(
        r"\b(next\s+|gelecek\s+|[öo]n[üu]m[üu]zdeki\s+)?"
        r"(monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
        r"pazartesi|salı|sali|çarşamba|carsamba|perşembe|persembe|cuma|cumartesi|pazar)\b",
        low,
    )
    if wd:
        target = _WEEKDAYS[wd.group(2)]
        delta = (target - ref.weekday()) % 7
        if delta == 0 or wd.group(1):  # "next" or same-day → push at least a week
            delta = delta or 7
            if wd.group(1):
                delta = ((target - ref.weekday()) % 7) or 7
        return (ref + timedelta(days=delta)).isoformat()
    return None


def _parse_explicit(text: str, ref: date) -> Optional[str]:
    """Resolve explicit calendar dates (ISO, '23 Mayıs', 'May 23', 18-05-2026)."""
    # ── ISO  YYYY-MM-DD ─────────────────────────────────────────────────────
    m = _RX_ISO.search(text)
    if m:
        d = _safe_date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        if d:
            return d.isoformat()
    # ── "23 Mayıs 2026" / "23 May" ──────────────────────────────────────────
    for mm in _RX_DAY_MONTH.finditer(text):
        month = _MONTHS.get(mm.group(2).lower())
        if month:
            # No year → assume the reference year. We do NOT bump past dates to
            # next year: academic mail archives are mostly about past deadlines,
            # so bumping would invent future dates (e.g. "26 Mart" → 2027).
            year = int(mm.group(3)) if mm.group(3) else ref.year
            d = _safe_date(year, month, int(mm.group(1)))
            if d:
                return d.isoformat()
    # ── "May 23, 2026" / "May 23" ───────────────────────────────────────────
    for mm in _RX_MONTH_DAY.finditer(text):
        month = _MONTHS.get(mm.group(1).lower())
        if month:
            year = int(mm.group(3)) if mm.group(3) else ref.year
            d = _safe_date(year, month, int(mm.group(2)))
            if d:
                return d.isoformat()
    # ── Numeric  DD/MM[/YYYY]  (day-first; . / - separators) ─────────────────
    m = _RX_NUMERIC.search(text)
    if m:
        day, month = int(m.group(1)), int(m.group(2))
        year_raw = m.group(3)
        if year_raw:
            year = int(year_raw)
            if year < 100:
                year += 2000
        else:
            year = ref.year
        d = _safe_date(year, month, day)
        if d:
            return d.isoformat()
    return None


def parse_due_date(text: str, ref: Optional[date] = None) -> Optional[str]:
    """Best-effort extract an absolute date from `text` (relative, then explicit).

    Returns an ISO date string (YYYY-MM-DD) or None. `ref` is "today" for
    resolving relative expressions (defaults to date.today()).
    """
    if not text:
        return None
    ref = ref or date.today()
    return _parse_relative(text, ref) or _parse_explicit(text, ref)


# Keywords that typically precede the actual deadline in academic mail (TR+EN).
DEADLINE_KEYWORDS: tuple[str, ...] = (
    "deadline", "due date", "due:", "due ", "submit by", "submission deadline",
    "last day", "by ", "until ",
    "son tarih", "son g[üu]n", "teslim tarihi", "teslim:", "teslim ",
    "kadar", "en geç", "bitiş",
)


def extract_deadline(text: str, ref: Optional[date] = None) -> Optional[str]:
    """Find the DEADLINE date in free-form email text (keyword-aware).

    Strategy, most reliable first:
      1. A date that appears NEAR a deadline keyword (due/deadline/teslim/…) —
         semantically the actual due date.
      2. Any explicit calendar date (ISO/numeric/month-name) — explicit dates in
         academic mail are usually the deadline; preferred over relative noise.
      3. A relative expression (today/tomorrow/…) — last resort only.

    This avoids the common failure where a stray 'today'/'bugün' in the body
    out-ranks the real explicit deadline date.
    """
    if not text:
        return None
    ref = ref or date.today()
    low = text.lower()

    # 1) Date in a window right after a deadline keyword.
    for kw in DEADLINE_KEYWORDS:
        for m in re.finditer(kw, low):
            window = text[m.start(): m.start() + 60]
            hit = _parse_explicit(window, ref) or _parse_relative(window, ref)
            if hit:
                return hit

    # 2) Explicit date anywhere (real calendar date beats relative noise).
    hit = _parse_explicit(text, ref)
    if hit:
        return hit

    # 3) Relative expression as a last resort.
    return _parse_relative(text, ref)
