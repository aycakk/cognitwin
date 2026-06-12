"""pipeline/hr/twin_decision_engine.py — Recruiter Digital Twin: Decision Engine.

Produces a single recommendation (REJECT / SHORTLIST / INTERVIEW / ACCEPT)
with a confidence score and human-readable reasoning, for a candidate that
has already been scored by ats_scoring.score_candidate().

Inputs (all already computed/stored elsewhere — nothing new is collected):
  - ATS score + decision (candidate_data["scores"], candidate_data["decision"])
  - Recruiter Persona learned weights (recruiter_persona_store.load_persona)
  - Recruiter feedback history (audit_logger.read_recruiter_feedback_events)

The ATS weights/thresholds below are MIRRORED CONSTANTS copied from
src/pipeline/hr/ats_scoring.py, kept in sync with the same mirrors already
used by recruiter_twin_fidelity.py and recruiter_weight_learning.py. This
module never imports from or writes to ats_scoring.py / ats_store.py.

With fewer than _MIN_SAMPLE_SIZE recorded recruiter_feedback events, all
thresholds fall back to the ATS defaults (>=80 -> ACCEPT-band,
50-79 -> INTERVIEW-band, <50 -> REJECT-band, with a small SHORTLIST band
just below the REVIEW threshold) and confidence is capped low — the engine
produces a sensible recommendation for the very first candidate a recruiter
ever reviews, and sharpens as feedback accumulates.

Pure Python stdlib only. No numpy/pandas. Deterministic given its inputs
(reasoning bullets are template-based, no LLM call).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

from src.pipeline.hr.audit_logger import read_recruiter_feedback_events
from src.pipeline.hr.recruiter_persona_store import load_persona

# ── Mirrored ATS constants (see module docstring) ────────────────────────────

_DEFAULT_WEIGHTS: dict[str, float] = {
    "technical_score":     0.30,
    "experience_score":    0.25,
    "role_fit_score":      0.20,
    "project_score":       0.15,
    "github_score":        0.05,
    "communication_score": 0.05,
}

_ATS_POSITIVE_THRESHOLD = 80.0
_ATS_REVIEW_THRESHOLD   = 50.0
_ATS_SHORTLIST_FLOOR    = 35.0   # below REVIEW but not hopeless — fallback SHORTLIST band

_MIN_SAMPLE_SIZE   = 5    # below this: pure ATS-default thresholds, low confidence
_HISTORY_MATCH_TOL = 10.0 # +/- score range to count a "similar" past candidate

RECOMMENDATIONS = ("REJECT", "SHORTLIST", "INTERVIEW", "ACCEPT")

TWIN_DECISION_DISCLAIMER = (
    "Bu öneri, ATS puanlaması ve geçmiş işe alım kararlarınızdan öğrenilen "
    "tercihler temel alınarak üretilmiştir. Nihai karar size aittir."
)


# ── Schema ────────────────────────────────────────────────────────────────────

@dataclass
class TwinDecision:
    """A single Twin recommendation for one candidate."""
    recommendation: str                 # REJECT | SHORTLIST | INTERVIEW | ACCEPT
    confidence:     float               # 0-100
    reasoning:      list[str]           = field(default_factory=list)
    based_on:       dict[str, Any]      = field(default_factory=dict)
    disclaimer:     str                 = TWIN_DECISION_DISCLAIMER
    generated_at:   str                 = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _twin_predicted_score(
    score_breakdown: Optional[dict[str, float]],
    weights: dict[str, float],
) -> Optional[float]:
    """Recompute a weighted score from a per-dimension breakdown using
    `weights`. Renormalizes over whatever dimensions are present.

    Mirrors recruiter_twin_fidelity._twin_predicted_score (kept local to
    avoid an import dependency on the validation-only fidelity module).
    """
    if not score_breakdown:
        return None
    weighted_sum = 0.0
    total_weight = 0.0
    for dim, weight in weights.items():
        value = score_breakdown.get(dim)
        if isinstance(value, (int, float)):
            weighted_sum += float(value) * weight
            total_weight += weight
    if total_weight <= 0:
        return None
    return round(weighted_sum / total_weight, 1)


def _decision_class(decision: str) -> Optional[str]:
    """Map a recorded recruiter_feedback decision to accepted/shortlisted/rejected."""
    d = (decision or "").strip().lower()
    if d in ("accepted", "shortlisted", "rejected"):
        return d
    return None


def _median(values: list[float]) -> Optional[float]:
    if not values:
        return None
    s = sorted(values)
    n = len(s)
    mid = n // 2
    if n % 2:
        return s[mid]
    return (s[mid - 1] + s[mid]) / 2.0


# ── Threshold derivation ──────────────────────────────────────────────────────

def _derive_thresholds(events: list[dict]) -> tuple[float, float, float, int, dict[str, list[float]]]:
    """Return (accept_threshold, interview_threshold, shortlist_threshold,
    sample_size, score_buckets) derived from a recruiter's recorded feedback
    history, falling back to ATS defaults when there isn't enough history.
    """
    buckets: dict[str, list[float]] = {"accepted": [], "shortlisted": [], "rejected": []}
    for e in events:
        cls = _decision_class(e.get("decision", ""))
        score = e.get("score")
        if cls and isinstance(score, (int, float)):
            buckets[cls].append(float(score))

    sample_size = sum(len(v) for v in buckets.values())

    if sample_size < _MIN_SAMPLE_SIZE:
        return (
            _ATS_POSITIVE_THRESHOLD,
            _ATS_REVIEW_THRESHOLD,
            _ATS_SHORTLIST_FLOOR,
            sample_size,
            buckets,
        )

    accepted_or_shortlisted = buckets["accepted"] + buckets["shortlisted"]

    interview_threshold = _median(accepted_or_shortlisted) or _ATS_REVIEW_THRESHOLD
    accept_threshold = _median(buckets["accepted"]) or _ATS_POSITIVE_THRESHOLD
    shortlist_threshold = _median(buckets["shortlisted"])
    if shortlist_threshold is None:
        shortlist_threshold = interview_threshold - 15.0

    # Keep the bands sane/ordered even with sparse per-bucket history.
    accept_threshold = max(accept_threshold, interview_threshold)
    shortlist_threshold = min(shortlist_threshold, interview_threshold)

    return accept_threshold, interview_threshold, shortlist_threshold, sample_size, buckets


# ── Top-level entry point ────────────────────────────────────────────────────

def evaluate_candidate(
    candidate_data: dict,
    recruiter_id:   str,
    tenant_id:      str = "demo-company",
) -> TwinDecision:
    """Compute a Twin recommendation for one ATS candidate record.

    Pure function of `candidate_data` plus on-disk recruiter state
    (persona + feedback history) for `recruiter_id`. No LLM calls.
    """
    scores      = candidate_data.get("scores") or {}
    final_score = float(scores.get("final_score", 0.0))
    ats_decision = (candidate_data.get("decision") or "").upper()

    persona = load_persona(recruiter_id, tenant_id)
    confidence_meta = persona.weight_learning_confidence or {}
    confidence_label = confidence_meta.get("confidence_label", "insufficient_data")
    persona_confidence_level = float(confidence_meta.get("confidence_level", 0.0) or 0.0)

    twin_score = final_score
    reweighted = False
    if confidence_label != "insufficient_data" and persona.weight_overrides:
        predicted = _twin_predicted_score(scores, persona.weight_overrides)
        if predicted is not None:
            twin_score = predicted
            reweighted = True

    events = read_recruiter_feedback_events(recruiter_id, n=500)
    accept_threshold, interview_threshold, shortlist_threshold, sample_size, buckets = _derive_thresholds(events)

    if twin_score >= accept_threshold:
        recommendation = "ACCEPT"
        nearest_gap = twin_score - accept_threshold
    elif twin_score >= interview_threshold:
        recommendation = "INTERVIEW"
        nearest_gap = min(twin_score - interview_threshold, accept_threshold - twin_score)
    elif twin_score >= shortlist_threshold:
        recommendation = "SHORTLIST"
        nearest_gap = min(twin_score - shortlist_threshold, interview_threshold - twin_score)
    else:
        recommendation = "REJECT"
        nearest_gap = shortlist_threshold - twin_score

    # History similarity: how many previously accepted/shortlisted candidates
    # scored close to this one.
    similar_scores = buckets["accepted"] + buckets["shortlisted"]
    history_match_count = sum(
        1 for s in similar_scores if abs(s - twin_score) <= _HISTORY_MATCH_TOL
    )

    # ── Confidence ──────────────────────────────────────────────────────────
    # Base: 40 (no recruiter history at all) up to 70 (fully confident persona).
    base_confidence = 40.0 + persona_confidence_level * 30.0
    # Distance from the decision boundary: further away => more confident,
    # capped at +20.
    distance_bonus = min(max(nearest_gap, 0.0), 20.0)
    # Up to +10 for finding similar past candidates.
    history_bonus = min(history_match_count * 3.0, 10.0)

    confidence = round(min(base_confidence + distance_bonus + history_bonus, 99.0), 1)

    # ── Reasoning ───────────────────────────────────────────────────────────
    reasoning: list[str] = [f"ATS score {final_score:.1f}/100 ({ats_decision or 'N/A'})"]

    if reweighted:
        reasoning.append(
            f"Re-weighted using your decision history (confidence: {confidence_label})"
        )
    else:
        reasoning.append(
            "Using default ATS weighting — not enough decision history yet "
            "to personalize this recommendation"
        )

    if history_match_count > 0:
        verb = "shortlisted or accepted"
        reasoning.append(
            f"Similar to {history_match_count} candidate(s) you previously {verb}"
        )

    _RECOMMENDATION_NOTES = {
        "ACCEPT":    "Twin score is at or above your typical acceptance level",
        "INTERVIEW": "Twin score meets your typical interview threshold",
        "SHORTLIST": "Twin score is in the shortlist range — worth a closer look",
        "REJECT":    "Twin score is below your typical screening threshold",
    }
    reasoning.append(_RECOMMENDATION_NOTES[recommendation])

    based_on = {
        "ats_decision":          ats_decision,
        "ats_final_score":       final_score,
        "twin_score":            twin_score,
        "reweighted":            reweighted,
        "persona_confidence":    confidence_label,
        "history_sample_size":   sample_size,
        "history_match_count":   history_match_count,
        "accept_threshold":      round(accept_threshold, 1),
        "interview_threshold":   round(interview_threshold, 1),
        "shortlist_threshold":   round(shortlist_threshold, 1),
    }

    return TwinDecision(
        recommendation=recommendation,
        confidence=confidence,
        reasoning=reasoning,
        based_on=based_on,
    )
