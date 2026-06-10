"""gates/c9_ontology_attribution.py — shared decision logic for C9.

Single source of truth for the ontology-attribution prefix rule.
Ported from the now-removed student_agent.py::StudentAgent._gate_c9_ontology_attribution,
which was dead code (no production caller; runtime runs through evaluate_all_gates).

Policy: when the answer is derived ONLY from ontology structure (SOURCE B)
rather than from concrete memory records (SOURCE A), it must start with the
prefix "Akademik yapıya göre…" so the student knows the fact comes from the
academic structure graph, not from a retrieved record.

Heuristic (intentionally conservative — only fires on a confident signal):
  • Ontology context is non-empty, AND
  • The draft mentions an ontology individual label (course/exam/person), AND
  • The draft contains no concrete date pattern (a date strongly implies the
    answer came from a memory record, i.e. SOURCE A, which is prefix-exempt).
Then the prefix is required.

Returns:
  (True,  None)              → rule satisfied or not applicable
  (False, "missing_prefix")  → ontology-only inference without the prefix
"""

from __future__ import annotations

import re
from typing import Optional

_ONTOLOGY_PREFIX = "Akademik yapıya göre"

# Pull short labels out of the ontology context block, e.g. ":  midterm1",
# "[Exam] OR701", "[Role] InstructorAgent".
_LABEL_COLON_RE = re.compile(r":\s+(\w+)")
_LABEL_TAG_RE = re.compile(r"\[(?:Exam|Role|Person)\]\s+(\w+)")
# A concrete date (12.05.2026, 5/6/26 …) — signals a memory-record answer.
_DATE_RE = re.compile(r"\d{1,2}[./]\d{1,2}[./]\d{2,4}")


def check_ontology_attribution(
    draft: str,
    ontology_context: str,
) -> tuple[bool, Optional[str]]:
    """Decide whether `draft` carries the ontology-attribution prefix when required.

    Returns (passed, reason_kind). The caller formats the user-visible message.
    """
    if not ontology_context.strip():
        return True, None  # no ontology source → prefix not applicable

    labels = _LABEL_COLON_RE.findall(ontology_context)
    labels += _LABEL_TAG_RE.findall(ontology_context)

    draft_lower = draft.lower()
    onto_match = any(lbl.lower() in draft_lower for lbl in labels if len(lbl) > 2)
    date_present = bool(_DATE_RE.search(draft))

    if onto_match and not date_present:
        if _ONTOLOGY_PREFIX.lower() not in draft_lower:
            return False, "missing_prefix"

    return True, None
