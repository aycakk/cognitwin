"""pipeline/hr/interview_package_generator.py — Interview Question Package generator.

Generates a structured, persistable "Interview Question Package" for a single
candidate by reusing the existing, isolated CV-interview prompt
(`HRAgent.build_cv_interview_prompt`) and gate (`_gate_pass_interview`) from
`hr_runner` — the same path already used by the `cv_interview_questions`
chat sub-intent. No new prompt, gate, or scoring logic is introduced here.

The five markdown sections produced by the existing prompt
(# Teknik Sorular, # Proje ve Deneyim Soruları, # Problem Çözme Soruları,
# Davranışsal Sorular, # Takip Soruları) are folded into the four
recruiter-facing categories requested for the Interview Package:

  technical_questions  ← Teknik Sorular + Proje ve Deneyim Soruları
  behavioral_questions ← Problem Çözme Soruları
  star_questions       ← Davranışsal Sorular (already STAR-formatted)
  follow_up_questions  ← Takip Soruları

This module is purely additive: it does not touch ATS scoring, ranking,
Recruiter Weight Learning, or Twin Fidelity.
"""
from __future__ import annotations

import logging
import re
import uuid
from datetime import datetime, timezone
from typing import Optional

logger = logging.getLogger(__name__)

# Map normalised section headings (as emitted by _format_interview_pack) to
# the four recruiter-facing Interview Package categories.
_CATEGORY_MAP: dict[str, str] = {
    "teknik sorular":               "technical_questions",
    "proje ve deneyim soruları":    "technical_questions",
    "problem çözme soruları":       "behavioral_questions",
    "davranışsal sorular":          "star_questions",
    "takip soruları":               "follow_up_questions",
}

_CATEGORY_KEYS = (
    "technical_questions",
    "behavioral_questions",
    "star_questions",
    "follow_up_questions",
)

_SECTION_HEADING_RE = re.compile(r"^#\s+(.+?)\s*$", re.MULTILINE)
_NUMBERED_ITEM_RE   = re.compile(r"^\s*\d+[.\)]\s*(.+?)\s*$")


def _parse_sections(markdown: str) -> dict[str, list[str]]:
    """Split gated interview-pack markdown into the 4 category buckets."""
    categories: dict[str, list[str]] = {k: [] for k in _CATEGORY_KEYS}

    headings = list(_SECTION_HEADING_RE.finditer(markdown))
    for idx, m in enumerate(headings):
        heading = m.group(1).strip().lower()
        category = _CATEGORY_MAP.get(heading)
        if not category:
            continue
        start = m.end()
        end = headings[idx + 1].start() if idx + 1 < len(headings) else len(markdown)
        body = markdown[start:end]
        for line in body.splitlines():
            item = _NUMBERED_ITEM_RE.match(line)
            if item:
                categories[category].append(item.group(1).strip())

    return categories


def generate_interview_package(
    *,
    candidate_id:     str,
    cv_text:          str,
    job_id:           str = "",
    job_title:        str = "",
    profile_summary:  str = "",
) -> dict:
    """Generate a structured Interview Question Package for one candidate.

    Reuses HRAgent.build_cv_interview_prompt + hr_runner._gate_pass_interview
    (same isolated path as the cv_interview_questions chat sub-intent).
    Returns a dict ready to persist on the ATS candidate record under
    `interview_package`. Never raises — on LLM/gate failure the fallback
    question pack (from _gate_pass_interview) is used, so a package is
    always produced.
    """
    from src.pipeline.hr_runner import _agent, _llm, _gate_pass_interview  # noqa: PLC0415

    cv_and_question = cv_text
    if job_title:
        cv_and_question = f"{cv_text}\n\n=== HEDEF POZİSYON ===\n{job_title}"

    messages = _agent.build_cv_interview_prompt(
        cv_and_question=cv_and_question,
        profile_summary=profile_summary,
        budget_block="",
    )
    raw = _llm(messages, temperature=0.3)
    draft, _gates = _gate_pass_interview(raw)

    categories = _parse_sections(draft)

    return {
        "package_id":           str(uuid.uuid4()),
        "candidate_id":         candidate_id,
        "job_id":               job_id,
        "generated_at":         datetime.now(timezone.utc).isoformat(),
        "technical_questions":  categories["technical_questions"],
        "behavioral_questions": categories["behavioral_questions"],
        "star_questions":       categories["star_questions"],
        "follow_up_questions":  categories["follow_up_questions"],
        "raw_markdown":         draft,
    }
