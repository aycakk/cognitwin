"""pipeline/hr/recruiter_weight_learning.py — Recruiter Digital Twin: Weight
Learning (Phase 1 foundation).

Computes a per-recruiter set of *suggested* ATS dimension weights from the
recruiter's own recruiter_feedback history (score_breakdown + decision),
using Cohen's d effect sizes to measure how strongly each scoring dimension
distinguishes the candidates this recruiter accepted from the candidates
they rejected.

OUT OF SCOPE FOR THIS PHASE (do not implement here):
  - Temporal learning / recency weighting
  - Job-family-specific personas
  - Counterfactual engine
  - Explainability engine
  - Threshold learning
  - Any change to ats_scoring.score_candidate() or RecruiterDecisionEngine

This module NEVER imports from or writes to ats_scoring.py / ats_store.py.
The ATS weights below are MIRRORED CONSTANTS copied from
src/pipeline/hr/ats_scoring.py (weights 0.30/0.25/0.20/0.15/0.05/0.05), kept
in sync with the same mirror already used by recruiter_twin_fidelity.py. The
output of this module (`learned_weights` / `weight_overrides`) is currently
informational only — it is surfaced via the Recruiter Persona API/UI and is
NOT consulted anywhere in the production scoring path.

Pure Python stdlib only. No numpy/pandas. All calculations deterministic —
the only inputs are previously recorded recruiter_feedback events.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

from src.pipeline.hr.audit_logger import read_recruiter_feedback_events
from src.pipeline.hr.hr_schemas import RecruiterPersona
from src.pipeline.hr.recruiter_persona_store import save_persona

# ── Mirrored ATS constants (see module docstring) ────────────────────────────

_DEFAULT_WEIGHTS: dict[str, float] = {
    "technical_score":     0.30,
    "experience_score":    0.25,
    "role_fit_score":      0.20,
    "project_score":       0.15,
    "github_score":        0.05,
    "communication_score": 0.05,
}

_MIN_SAMPLE_SIZE      = 5     # below this: no learning, defaults returned
_HIGH_CONFIDENCE_SIZE = 30    # sample size at which confidence_level reaches 1.0
_MAX_ALPHA            = 0.5   # max blend weight given to the learned signal


# ── Schema ────────────────────────────────────────────────────────────────────

@dataclass
class DimensionExplanation:
    """Per-dimension explanation of how the learned weight was derived."""
    dimension:       str
    default_weight:  float
    learned_weight:  float
    weight_delta:    float
    cohens_d:        Optional[float]
    accepted_n:      int
    rejected_n:      int
    accepted_mean:   Optional[float]
    rejected_mean:   Optional[float]
    explanation:     str


@dataclass
class WeightLearningResult:
    """Result of learning a recruiter's implicit dimension-weight preferences
    from their recorded recruiter_feedback history.

    `learned_weights` is a full set of weights (sums to ~1.0) blended between
    the ATS defaults and the recruiter's empirical accept/reject signal,
    proportional to `confidence_level`. With insufficient data,
    `learned_weights == default_weights`.
    """
    recruiter_id:      str
    sample_size:       int
    accepted_n:        int
    rejected_n:        int
    confidence_level:  float
    confidence_label:  str
    alpha:             float
    learned_weights:   dict[str, float]
    default_weights:   dict[str, float]
    explanations:      list[DimensionExplanation]
    generated_at:      str
    notes:             list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ── Statistics helpers ────────────────────────────────────────────────────────

def _cohens_d(group_a: list[float], group_b: list[float]) -> Optional[float]:
    """Cohen's d effect size between two independent samples.

    d = (mean(a) - mean(b)) / pooled_standard_deviation

    Returns None if either group has fewer than 2 samples, or the pooled
    variance is zero (no spread to compute an effect size against).
    """
    n_a, n_b = len(group_a), len(group_b)
    if n_a < 2 or n_b < 2:
        return None

    mean_a = sum(group_a) / n_a
    mean_b = sum(group_b) / n_b

    var_a = sum((x - mean_a) ** 2 for x in group_a) / (n_a - 1)
    var_b = sum((x - mean_b) ** 2 for x in group_b) / (n_b - 1)

    pooled_var = ((n_a - 1) * var_a + (n_b - 1) * var_b) / (n_a + n_b - 2)
    if pooled_var <= 0:
        return None

    return round((mean_a - mean_b) / math.sqrt(pooled_var), 3)


def _confidence_and_alpha(sample_size: int) -> tuple[float, str, float]:
    """Map a sample size to (confidence_level, confidence_label, alpha).

    confidence_level: 0.0-1.0, scales linearly to _HIGH_CONFIDENCE_SIZE.
    confidence_label: insufficient_data / low / medium / high.
    alpha: blend weight given to the learned signal when mixing with the
           ATS default weights (0.0 = pure defaults, _MAX_ALPHA = max
           learned influence). alpha == confidence_level * _MAX_ALPHA.

    Below _MIN_SAMPLE_SIZE, confidence_level and alpha are both 0.0 and the
    label is "insufficient_data" — learned_weights will equal default_weights.
    """
    if sample_size < _MIN_SAMPLE_SIZE:
        return 0.0, "insufficient_data", 0.0

    confidence_level = round(min(1.0, sample_size / _HIGH_CONFIDENCE_SIZE), 3)
    if confidence_level < 0.34:
        label = "low"
    elif confidence_level < 0.67:
        label = "medium"
    else:
        label = "high"

    alpha = round(confidence_level * _MAX_ALPHA, 3)
    return confidence_level, label, alpha


def _renormalize(weights: dict[str, float]) -> dict[str, float]:
    """Scale a weight dict so its values sum to 1.0.

    If the total is zero or negative (degenerate input), returns a copy of
    the ATS default weights instead.
    """
    total = sum(weights.values())
    if total <= 0:
        return dict(_DEFAULT_WEIGHTS)
    return {dim: round(w / total, 4) for dim, w in weights.items()}


# ── Decision-class mapping ─────────────────────────────────────────────────────

def _decision_class(decision: str) -> Optional[str]:
    """Map a recruiter-confirmed decision to "accepted" / "rejected" / None.

    Mirrors the accepted/shortlisted -> positive, rejected -> negative
    collapsing used by recruiter_twin_fidelity._actual_label(), but kept as
    its own local mapping so this module has no import dependency on the
    Twin Fidelity engine. "review" and any other value are excluded from
    the learning signal (neither clearly accepted nor rejected).
    """
    d = (decision or "").strip().lower()
    if d in ("accepted", "shortlisted"):
        return "accepted"
    if d == "rejected":
        return "rejected"
    return None


# ── Top-level entry point ────────────────────────────────────────────────────

def learn_recruiter_weights(
    recruiter_id: str,
    tenant_id: str = "demo-company",
) -> WeightLearningResult:
    """Learn per-dimension weight adjustments from a recruiter's recorded
    recruiter_feedback events.

    Pure function of on-disk state for `recruiter_id` — no LLM calls, no
    randomness, no writes (this function alone). Reads only
    recruiter_feedback events with a populated score_breakdown.
    """
    events = read_recruiter_feedback_events(recruiter_id, n=500)
    events_with_breakdown = [e for e in events if e.get("score_breakdown")]
    sample_size = len(events_with_breakdown)

    notes: list[str] = []
    if events and not events_with_breakdown:
        notes.append(
            "Recorded recruiter_feedback events exist, but none include "
            "score_breakdown (added after this engine was deployed). "
            "Weight learning will use ATS default weights until new "
            "feedback events accrue."
        )

    accepted_events = [
        e for e in events_with_breakdown
        if _decision_class(e.get("decision", "")) == "accepted"
    ]
    rejected_events = [
        e for e in events_with_breakdown
        if _decision_class(e.get("decision", "")) == "rejected"
    ]

    confidence_level, confidence_label, alpha = _confidence_and_alpha(sample_size)

    # Per-dimension stats (computed once, reused for both the weight-mixing
    # step and the explanations).
    dim_stats: dict[str, dict[str, Any]] = {}
    for dim in _DEFAULT_WEIGHTS:
        acc_vals = [
            float(e["score_breakdown"][dim]) for e in accepted_events
            if isinstance(e["score_breakdown"].get(dim), (int, float))
        ]
        rej_vals = [
            float(e["score_breakdown"][dim]) for e in rejected_events
            if isinstance(e["score_breakdown"].get(dim), (int, float))
        ]
        d = _cohens_d(acc_vals, rej_vals)
        dim_stats[dim] = {
            "cohens_d":      d,
            "accepted_n":    len(acc_vals),
            "rejected_n":    len(rej_vals),
            "accepted_mean": round(sum(acc_vals) / len(acc_vals), 2) if acc_vals else None,
            "rejected_mean": round(sum(rej_vals) / len(rej_vals), 2) if rej_vals else None,
            # Only a positive Cohen's d (accepted candidates score higher on
            # this dimension than rejected ones) is treated as a signal that
            # this dimension should carry MORE weight for this recruiter.
            # Negative/undefined d contributes no signal (never decreases a
            # dimension below its renormalized share).
            "signal":        max(d, 0.0) if d is not None else 0.0,
        }

    signal_total = sum(s["signal"] for s in dim_stats.values())

    if alpha <= 0.0 or signal_total <= 0.0:
        learned_weights = dict(_DEFAULT_WEIGHTS)
        if sample_size < _MIN_SAMPLE_SIZE:
            notes.append(
                f"Sample size ({sample_size}) is below the minimum "
                f"({_MIN_SAMPLE_SIZE}) required for weight learning; "
                "using ATS default weights."
            )
        elif signal_total <= 0.0:
            notes.append(
                "No scoring dimension showed a positive accepted-vs-rejected "
                "effect size; using ATS default weights."
            )
    else:
        target_weights = {
            dim: dim_stats[dim]["signal"] / signal_total
            for dim in _DEFAULT_WEIGHTS
        }
        blended = {
            dim: (1 - alpha) * _DEFAULT_WEIGHTS[dim] + alpha * target_weights[dim]
            for dim in _DEFAULT_WEIGHTS
        }
        learned_weights = _renormalize(blended)

    explanations: list[DimensionExplanation] = []
    for dim, default_weight in _DEFAULT_WEIGHTS.items():
        stats = dim_stats[dim]
        learned_weight = learned_weights[dim]
        delta = round(learned_weight - default_weight, 4)
        d = stats["cohens_d"]

        if delta > 0.0001:
            text = (
                f"{dim}: accepted candidates score higher than rejected "
                f"candidates on this dimension (Cohen's d = {d}); weight "
                f"increased from {default_weight} to {learned_weight}."
            )
        elif delta < -0.0001:
            reason = (
                f"no usable accepted-vs-rejected effect size (Cohen's d = {d})"
                if d is None else
                f"a weaker accepted-vs-rejected signal than other dimensions "
                f"(Cohen's d = {d})"
            )
            text = (
                f"{dim}: weight reduced from {default_weight} to "
                f"{learned_weight} after renormalizing to make room for "
                f"dimensions with stronger signal — this dimension had {reason}."
            )
        elif d is None:
            text = (
                f"{dim}: insufficient accepted/rejected samples to compute "
                f"an effect size; weight unchanged from default "
                f"({default_weight})."
            )
        else:
            text = (
                f"{dim}: no meaningful accepted-vs-rejected signal "
                f"(Cohen's d = {d}); weight unchanged from default "
                f"({default_weight})."
            )

        explanations.append(DimensionExplanation(
            dimension=dim,
            default_weight=default_weight,
            learned_weight=learned_weight,
            weight_delta=delta,
            cohens_d=d,
            accepted_n=stats["accepted_n"],
            rejected_n=stats["rejected_n"],
            accepted_mean=stats["accepted_mean"],
            rejected_mean=stats["rejected_mean"],
            explanation=text,
        ))

    return WeightLearningResult(
        recruiter_id=recruiter_id,
        sample_size=sample_size,
        accepted_n=len(accepted_events),
        rejected_n=len(rejected_events),
        confidence_level=confidence_level,
        confidence_label=confidence_label,
        alpha=alpha,
        learned_weights=learned_weights,
        default_weights=dict(_DEFAULT_WEIGHTS),
        explanations=explanations,
        generated_at=datetime.now(timezone.utc).isoformat(),
        notes=notes,
    )


def compute_recruiter_persona(
    recruiter_id: str,
    tenant_id: str = "demo-company",
) -> RecruiterPersona:
    """Build (and persist) a RecruiterPersona from the recruiter's weight
    learning result.

    This is the only function in this module that writes anything: it
    persists the resulting RecruiterPersona via recruiter_persona_store
    (a store entirely separate from RecruiterProfile / twin_fidelity).
    Nothing here is read by ats_scoring, ats_store, or
    recruiter_twin_fidelity.
    """
    result = learn_recruiter_weights(recruiter_id, tenant_id=tenant_id)

    persona = RecruiterPersona(
        recruiter_id=recruiter_id,
        tenant_id=tenant_id,
        weight_overrides=result.learned_weights,
        weight_learning_confidence={
            "confidence_level": result.confidence_level,
            "confidence_label": result.confidence_label,
            "sample_size":      result.sample_size,
            "accepted_n":       result.accepted_n,
            "rejected_n":       result.rejected_n,
            "alpha":            result.alpha,
        },
        weight_learning_explanations=[asdict(e) for e in result.explanations],
        sample_size=result.sample_size,
        generated_at=result.generated_at,
        notes=result.notes,
    )
    save_persona(persona)
    return persona
