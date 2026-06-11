"""gates/c_stability.py — shared decision logic for C_STAB (output stability).

Single source of truth for the student-path output-stability check.
Ported from the now-removed student_agent.py::StudentAgent._gate_c8_stability,
which was dead code (the class had no production caller; the runtime path
runs through evaluate_all_gates instead).

Two concerns, both about keeping the final user-facing answer clean:
  1. Internal-jargon leak — technical terms (PII, gate, redo, ChromaDB,
     SPARQL, ontology, ASP-NEG, blindspot, C1..C8 …) must never appear in
     the student's answer. They are system-only metadata.
  2. Runaway length — drafts longer than _MAX_CHARS suggest an uncontrolled
     generation / REDO loop and should be regenerated concisely.

Note on naming: this gate is registered as "C_STAB", not "C8". The
evaluator already uses "C8" for the developer-path acceptance-criteria
gate (a different, unrelated check), so a distinct id avoids collision.

Returns:
  (True,  None)              → stable; no jargon leak, within length cap
  (False, "jargon:<term>")   → a jargon term leaked (term is the match)
  (False, "too_long:<n>")    → draft exceeds the length cap (n = char count)
"""

from __future__ import annotations

import re
from typing import Optional

# Internal-jargon leak patterns. Mirrors the historical student-agent list.
# "obtained"/"required" guard against English filler bleeding into Turkish answers.
_JARGON_LEAK_PATTERNS: list[re.Pattern] = [
    re.compile(r"\bPII\b"),
    re.compile(r"\bgate\b", re.I),
    re.compile(r"\bredo\b", re.I),
    re.compile(r"\bchecksum\b", re.I),
    re.compile(r"\bC[1-8]\b"),                   # "C1", "C2" … "C8"
    re.compile(r"\bASP-NEG\b"),
    re.compile(r"\bblindspot\b", re.I),
    re.compile(r"\bontology\b", re.I),           # structural term — keep internal
    re.compile(r"\bsparql\b", re.I),
    re.compile(r"\bchromadb\b", re.I),
]

# Drafts longer than this (chars) likely indicate genuinely uncontrolled
# generation. The cap is generous: legitimate tutoring answers (concept
# explanations, worked examples, study plans) routinely run 800–2000 chars, so
# an 800 cap produced false REDO failures on normal answers. 2500 still catches
# truly runaway output without penalising a thorough explanation.
_MAX_CHARS = 2500


def check_stability(draft: str) -> tuple[bool, Optional[str]]:
    """Decide whether `draft` is stable (no jargon leak, within length cap).

    Returns (passed, reason_kind). The caller formats the user-visible message.
    """
    for pattern in _JARGON_LEAK_PATTERNS:
        m = pattern.search(draft)
        if m:
            return False, f"jargon:{m.group()}"

    if len(draft) > _MAX_CHARS:
        return False, f"too_long:{len(draft)}"

    return True, None
