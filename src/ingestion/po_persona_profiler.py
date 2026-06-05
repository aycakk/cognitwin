"""ingestion/po_persona_profiler.py — keyword-based persona extraction for Personal PO Agent.

Takes a list of retrieved product footprint snippets and infers a
4-dimension behavioral profile used to steer the Personal PO Agent's response style.

Dimensions
----------
decision_style      : "autonomous"   | "consensus"
planning_horizon    : "long_term"    | "sprint_focused"
communication_style : "detailed"     | "concise"
risk_appetite       : "risk_taking"  | "risk_averse"

All inference is heuristic (keyword scoring, no ML). Default values are chosen
to be safe/neutral when evidence is weak or balanced.

Default table (when no signal is detected for a dimension):
  decision_style      → "autonomous"    (PO has authority to decide alone)
  planning_horizon    → "sprint_focused" (conservative; most POs think sprint-by-sprint)
  communication_style → "concise"       (stakeholder comms are usually brief)
  risk_appetite       → "risk_averse"   (safe default for product decisions)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


# ---------------------------------------------------------------------------
# Keyword signal sets  (all lowercase, Turkish + English)
# ---------------------------------------------------------------------------

_AUTONOMOUS_SIGNALS: tuple[str, ...] = (
    "bağımsız karar", "kendi kararım", "ben karar", "tek başıma",
    "unilateral", "autonomous", "benim kararım", "doğrudan karar",
    "onay beklemeden", "direkt karar",
)
_CONSENSUS_SIGNALS: tuple[str, ...] = (
    "ekiple karar", "birlikte karar", "konsensüs", "consensus",
    "stakeholder onayı", "paydaş onayı", "toplantıda karar",
    "birlikte değerlendirdik", "ortak karar", "oylama",
)

_LONG_TERM_SIGNALS: tuple[str, ...] = (
    "uzun vadeli", "long-term", "long term", "strateji", "strategy",
    "roadmap", "yol haritası", "çeyrek", "quarterly", "yıllık", "annual",
    "3 ay", "6 ay", "çeyreklik hedef", "ürün vizyonu", "product vision",
)
_SPRINT_SIGNALS: tuple[str, ...] = (
    "sprint", "iteration", "iterasyon", "2 hafta", "iki hafta",
    "bu sprint", "gelecek sprint", "sprint hedefi", "sprint backlog",
    "kısa vadeli", "short-term", "hızlı teslimat", "bu hafta",
)

_DETAILED_SIGNALS: tuple[str, ...] = (
    "detaylı", "ayrıntılı", "kapsamlı", "detailed", "extensive",
    "her şeyi açıkla", "gerekçesiyle", "neden açıkla",
    "stakeholder raporu", "uzun açıklama",
)
_CONCISE_SIGNALS: tuple[str, ...] = (
    "kısa", "özet", "brief", "concise", "özlü", "madde madde",
    "bullet", "executive summary", "özet sunum", "tek cümle",
    "kısaca", "tl;dr",
)

_RISK_TAKING_SIGNALS: tuple[str, ...] = (
    "risk al", "take risk", "cesur", "bold", "agresif", "aggressive",
    "hızlı dene", "fail fast", "experiment", "deneme", "pivot",
    "inovasyon", "innovation", "yeni şeyler dene",
)
_RISK_AVERSE_SIGNALS: tuple[str, ...] = (
    "güvenli", "safe", "dikkatli", "careful", "risk azalt",
    "risk mitigation", "kanıtlanmış", "proven", "test edilmiş",
    "validate", "doğrula", "emin ol", "garantili",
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
class POPersonaProfile:
    """Immutable 4-dimension behavioral profile for a Personal Product Owner."""

    decision_style: str       # "autonomous" | "consensus"
    planning_horizon: str     # "long_term"  | "sprint_focused"
    communication_style: str  # "detailed"   | "concise"
    risk_appetite: str        # "risk_taking" | "risk_averse"

    def to_profile_block(self) -> str:
        """Render the structured PERSONA PROFILE block for the LLM prompt."""
        return (
            "=== PO PERSONA PROFILE (inferred from personal product notes) ===\n"
            f"- decision_style:      {self.decision_style}\n"
            f"- planning_horizon:    {self.planning_horizon}\n"
            f"- communication_style: {self.communication_style}\n"
            f"- risk_appetite:       {self.risk_appetite}\n"
            "=== END PO PERSONA PROFILE ==="
        )

    def to_instruction_block(self) -> str:
        """Render explicit adaptation instructions for the LLM."""
        hints: list[str] = []

        if self.decision_style == "autonomous":
            hints.append(
                "This PO makes decisions independently. Give direct recommendations "
                "without excessive stakeholder consultation suggestions."
            )
        else:
            hints.append(
                "This PO prefers consensus-driven decisions. Include stakeholder "
                "alignment steps and collaborative framing in outputs."
            )

        if self.planning_horizon == "long_term":
            hints.append(
                "Focus on strategic, multi-quarter framing. Connect sprint-level "
                "details to the broader roadmap and product vision."
            )
        else:
            hints.append(
                "Keep outputs sprint-focused and immediately actionable. "
                "Avoid long-horizon planning unless explicitly asked."
            )

        if self.communication_style == "concise":
            hints.append(
                "Be brief. Use bullet points and short sentences. "
                "Lead with the conclusion, then optionally add context."
            )
        else:
            hints.append(
                "Provide thorough reasoning with context. Stakeholders will "
                "expect a detailed rationale alongside the recommendation."
            )

        if self.risk_appetite == "risk_taking":
            hints.append(
                "Lean toward bold recommendations. Frame uncertainty as "
                "an opportunity to experiment and learn quickly."
            )
        else:
            hints.append(
                "Favor proven, validated approaches. Highlight risk mitigation "
                "steps and seek evidence before recommending changes."
            )

        lines = [
            "PROFILE INSTRUCTION — Adapt this response to the PO persona profile above:"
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

def extract_po_persona_profile(snippets: list[str]) -> Optional[POPersonaProfile]:
    """Infer a POPersonaProfile from retrieved product footprint *snippets*.

    Args:
        snippets: Raw text chunks from ChromaDB query (persona_product_owner namespace).

    Returns:
        POPersonaProfile if snippets is non-empty, else None.
    """
    # Filter out any None values that may arrive from a ChromaDB fallback query
    snippets = [s for s in snippets if s is not None]
    if not snippets:
        return None

    combined = " ".join(snippets)

    # ── decision_style ────────────────────────────────────────────────────────
    autonomous_score = _score(combined, _AUTONOMOUS_SIGNALS)
    consensus_score  = _score(combined, _CONSENSUS_SIGNALS)
    decision_style = "consensus" if consensus_score > autonomous_score else "autonomous"

    # ── planning_horizon ──────────────────────────────────────────────────────
    long_term_score    = _score(combined, _LONG_TERM_SIGNALS)
    sprint_score       = _score(combined, _SPRINT_SIGNALS)
    planning_horizon = "long_term" if long_term_score > sprint_score else "sprint_focused"

    # ── communication_style ───────────────────────────────────────────────────
    detailed_score = _score(combined, _DETAILED_SIGNALS)
    concise_score  = _score(combined, _CONCISE_SIGNALS)
    communication_style = "detailed" if detailed_score > concise_score else "concise"

    # ── risk_appetite ─────────────────────────────────────────────────────────
    risk_taking_score = _score(combined, _RISK_TAKING_SIGNALS)
    risk_averse_score = _score(combined, _RISK_AVERSE_SIGNALS)
    risk_appetite = "risk_taking" if risk_taking_score > risk_averse_score else "risk_averse"

    return POPersonaProfile(
        decision_style=decision_style,
        planning_horizon=planning_horizon,
        communication_style=communication_style,
        risk_appetite=risk_appetite,
    )
