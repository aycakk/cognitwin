"""ingestion/persona_profiler.py — lightweight keyword-based persona extraction.

Takes a list of retrieved personal footprint snippets and infers a
4-dimension behavioral profile used to steer the Student Agent's response style.

Dimensions
----------
preferred_answer_style : "short"              | "detailed"
study_behavior         : "last_minute"        | "regular"
planning_preference    : "sprint_intensive"   | "weekly_distributed"
learning_style         : "practice_focused"   | "concept_focused"

All inference is heuristic (keyword scoring, no ML).  Default values are chosen
to be safe/neutral when evidence is weak or balanced.

Default table (when no signal is detected for a dimension):
  preferred_answer_style → "short"            (concise is always safe)
  study_behavior         → "last_minute"      (conservative; plans for urgency)
  planning_preference    → "sprint_intensive" (assumes limited time available)
  learning_style         → "practice_focused" (exam-prep oriented)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


# ---------------------------------------------------------------------------
# Keyword signal sets  (all lowercase, Turkish + English)
# A "signal" is a substring — matching uses simple `in` on lowercased text.
# ---------------------------------------------------------------------------

_SHORT_SIGNALS: tuple[str, ...] = (
    "kısa", "özet", "özlü", "brief", "short",
    "bullet", "madde", "öz", "kısaca",
)
_DETAILED_SIGNALS: tuple[str, ...] = (
    "detaylı", "ayrıntılı", "kapsamlı", "detailed",
    "extensive", "derinlemesine", "her şeyi",
)

_LAST_MINUTE_SIGNALS: tuple[str, ...] = (
    "son dakika", "last minute", "gece çalış", "bir gecelik",
    "son gün", "sınav gecesi", "önceki gece", "sabaha kadar",
    "erteledim", "erteleme", "son anda", "son dakikacı",
    "geceden", "bırakt",        # "bıraktım" / "bırakma"
)
_REGULAR_SIGNALS: tuple[str, ...] = (
    "düzenli", "regular", "her gün", "her hafta", "haftalık",
    "haftada", "planlı", "sistematik", "program", "takvim",
    "düzenli çalış", "zamanında",
)

_SPRINT_SIGNALS: tuple[str, ...] = (
    "yoğun", "intensive", "sprint", "kısa süre", "acil",
    "2 gün", "3 gün", "yoğun çalışma", "yoğun tempo",
)
_WEEKLY_SIGNALS: tuple[str, ...] = (
    "haftalık plan", "haftalık çalışma", "weekly",
    "dağıtılmış", "distributed",
    "uzun vadeli", "hafta hafta",
    "3 hafta", "2 hafta", "aylık",
    "haftalık program",           # "haftalık program vardır"
    "her hafta",                  # "her hafta düzenli"
)

_PRACTICE_SIGNALS: tuple[str, ...] = (
    "pratik", "uygulama", "soru çöz", "örnek soru",
    "alıştırma", "practice", "problem", "test çöz",
    "soru bank", "çalışma sorusu",
)
_CONCEPT_SIGNALS: tuple[str, ...] = (
    "kavram", "concept", "teori", "theory", "anlama",
    "anlamak", "kavramsal", "teorik", "principle",
    "prensip", "açıklama", "temeli", "kök nedenler",
)


# ---------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------

def _score(text: str, signals: tuple[str, ...]) -> int:
    """Count how many distinct signal phrases appear in *text* (case-insensitive)."""
    lower = text.lower()
    return sum(1 for sig in signals if sig in lower)


# ---------------------------------------------------------------------------
# Profile dataclass + prompt rendering
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PersonaProfile:
    """Immutable 4-dimension behavioral profile for one student."""

    preferred_answer_style: str   # "short" | "detailed"
    study_behavior: str           # "last_minute" | "regular"
    planning_preference: str      # "sprint_intensive" | "weekly_distributed"
    learning_style: str           # "practice_focused" | "concept_focused"

    # ------------------------------------------------------------------
    # Prompt rendering
    # ------------------------------------------------------------------

    def to_profile_block(self) -> str:
        """Render the structured PERSONA PROFILE block for the LLM prompt."""
        return (
            "=== PERSONA PROFILE (inferred from personal study history) ===\n"
            f"- preferred_answer_style: {self.preferred_answer_style}\n"
            f"- study_behavior:         {self.study_behavior}\n"
            f"- planning_preference:    {self.planning_preference}\n"
            f"- learning_style:         {self.learning_style}\n"
            "=== END PERSONA PROFILE ==="
        )

    def to_instruction_block(self) -> str:
        """Render explicit adaptation instructions for the LLM."""
        hints: list[str] = []

        if self.preferred_answer_style == "short":
            hints.append(
                "Use bullet points and concise sentences; avoid long paragraphs."
            )
        else:
            hints.append(
                "Provide thorough explanations with context and reasoning."
            )

        if self.study_behavior == "last_minute":
            hints.append(
                "Student has limited time — prioritize high-yield, "
                "exam-critical content first."
            )
        else:
            hints.append(
                "Student studies regularly — distribute content evenly "
                "across sessions."
            )

        if self.planning_preference == "sprint_intensive":
            hints.append(
                "Suggest a concentrated 1–3 day intensive plan, "
                "NOT a multi-week schedule."
            )
        else:
            hints.append(
                "Structure a weekly plan with daily goals spread "
                "over 2–4 weeks."
            )

        if self.learning_style == "practice_focused":
            hints.append(
                "Emphasize practice questions, worked examples, and "
                "problem-solving over theory."
            )
        else:
            hints.append(
                "Emphasize understanding of core concepts and "
                "theoretical foundations."
            )

        lines = [
            "PROFILE INSTRUCTION — Adapt this response to the student profile above:"
        ]
        for i, h in enumerate(hints, 1):
            lines.append(f"  {i}. {h}")
        return "\n".join(lines)

    def to_full_block(self) -> str:
        """Profile block + instruction block, ready to drop into a prompt."""
        return self.to_profile_block() + "\n\n" + self.to_instruction_block()


# ---------------------------------------------------------------------------
# Main extraction function
# ---------------------------------------------------------------------------

def extract_persona_profile(snippets: list[str]) -> Optional[PersonaProfile]:
    """Infer a PersonaProfile from retrieved footprint *snippets*.

    Args:
        snippets: Raw text chunks from ChromaDB query (persona_student namespace).

    Returns:
        PersonaProfile if snippets is non-empty, else None.

    Each dimension is scored independently.  When both sides of a dimension
    score 0 (no evidence), the default value for that dimension is chosen
    (see module docstring).
    """
    if not snippets:
        return None

    combined = " ".join(snippets)

    # ── preferred_answer_style ───────────────────────────────────────────────
    short_score    = _score(combined, _SHORT_SIGNALS)
    detailed_score = _score(combined, _DETAILED_SIGNALS)
    answer_style = "detailed" if detailed_score > short_score else "short"

    # ── study_behavior ───────────────────────────────────────────────────────
    last_minute_score = _score(combined, _LAST_MINUTE_SIGNALS)
    regular_score     = _score(combined, _REGULAR_SIGNALS)
    study_behavior = "regular" if regular_score > last_minute_score else "last_minute"

    # ── planning_preference ──────────────────────────────────────────────────
    sprint_score = _score(combined, _SPRINT_SIGNALS)
    weekly_score = _score(combined, _WEEKLY_SIGNALS)
    planning = "weekly_distributed" if weekly_score > sprint_score else "sprint_intensive"

    # ── learning_style ───────────────────────────────────────────────────────
    practice_score = _score(combined, _PRACTICE_SIGNALS)
    concept_score  = _score(combined, _CONCEPT_SIGNALS)
    learning = "concept_focused" if concept_score > practice_score else "practice_focused"

    return PersonaProfile(
        preferred_answer_style=answer_style,
        study_behavior=study_behavior,
        planning_preference=planning,
        learning_style=learning,
    )
