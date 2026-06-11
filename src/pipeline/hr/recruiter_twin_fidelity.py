"""pipeline/hr/recruiter_twin_fidelity.py — Recruiter Digital Twin Fidelity Engine.

STRICTLY READ-ONLY VALIDATION LAYER.

This module never writes to, imports from, or otherwise influences:
  - ats_scoring.score_candidate() / ATS weights / ATS thresholds
  - candidate ranking, stage transitions, or recommendations
  - any "production" decision shown to a recruiter as an ATS result

It answers one question only: "If we built a deterministic 'twin' that
re-scores and re-classifies a candidate using a fixed weight/threshold
model, how closely would that twin's output have matched (a) the ATS
score actually shown and (b) the recruiter's own confirmed decision?"

The ATS weights/thresholds below are MIRRORED CONSTANTS copied from
src/pipeline/hr/ats_scoring.py (score_candidate(), as of this writing:
weights 0.30/0.25/0.20/0.15/0.05/0.05, thresholds >=80 POSITIVE,
50-79 REVIEW, <50 NEGATIVE). They are NOT imported from ats_scoring.py —
this keeps the validation layer fully decoupled from the production
scoring module (which must never be modified for this engine). If
ats_scoring.py's weights/thresholds change, update the mirrors here so
the fidelity comparison stays meaningful.

Data sources (all read-only):
  - audit_logger.read_recruiter_feedback_events()  (decision, score,
    job_title, score_breakdown, timestamp)
  - audit_logger.read_evaluation_events()          (strengths, weaknesses,
    recommendation)
  - recruiter_profile_store.load_profile()         (decision_history)

Pure Python stdlib only. No numpy/pandas. All calculations deterministic.
"""
from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

from src.pipeline.hr.audit_logger import (
    read_evaluation_events,
    read_recruiter_feedback_events,
)
from src.pipeline.hr.recruiter_profile_store import load_profile, save_profile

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

_MIN_SAMPLE_SIZE = 5    # below this: fidelity_level 0 (insufficient_data)
_DRIFT_MIN_HALF  = 5    # min events per half needed to evaluate drift
_DRIFT_THRESHOLD = 0.15 # |accuracy delta| >= this is "drifting"

_STOPWORDS = {
    "the", "a", "an", "and", "or", "for", "with", "this", "that", "have",
    "been", "from", "ve", "bir", "bu", "ile", "icin", "için", "için", "de",
    "da", "ama", "fakat", "gibi", "daha", "cok", "çok", "olan", "olarak",
}

_FIDELITY_LABELS: dict[int, str] = {
    0: "insufficient_data",
    1: "low_fidelity",
    2: "emerging_fidelity",
    3: "moderate_fidelity",
    4: "good_fidelity",
    5: "high_fidelity",
    6: "validated_digital_twin",
}


# ── Schema ────────────────────────────────────────────────────────────────────

@dataclass
class TwinFidelityReport:
    """Validation-only report: how well a deterministic 'twin' predicts
    ATS scores and recruiter decisions from already-recorded events.

    Never consumed by production scoring/ranking code.
    """
    recruiter_id: str
    tenant_id:    str

    sample_size:    int
    fidelity_level: int
    fidelity_label: str

    # Decision fidelity (twin-predicted ATS-style decision vs recruiter's
    # confirmed decision, collapsed to a POSITIVE/not-POSITIVE binary).
    decision_accuracy: Optional[float]      = None
    precision:         Optional[float]      = None
    recall:            Optional[float]      = None
    confusion_matrix:  Optional[dict[str, int]] = None

    # Score fidelity (twin-predicted weighted score vs the ATS final_score
    # actually recorded for the event).
    score_mae:  Optional[float] = None
    score_rmse: Optional[float] = None

    # Ranking fidelity (Spearman correlation between actual and
    # twin-predicted scores, computed per job_title and averaged).
    ranking_correlation: Optional[float] = None
    ranking_sample_size: int             = 0

    # Threshold fidelity (how close the recruiter's empirical
    # accept/reject midpoint is to the twin's POSITIVE threshold).
    threshold_alignment: Optional[float] = None

    # Explanation fidelity (keyword overlap between recruiter decision
    # reasons and recorded evaluation strengths/weaknesses for the same
    # job_title).
    explanation_alignment:   Optional[float] = None
    explanation_sample_size: int             = 0

    # Temporal drift (decision-accuracy comparison between the older and
    # newer halves of the available event history).
    drift_status: str                   = "insufficient_data"
    drift_detail: Optional[dict[str, Any]] = None

    weights_used:   dict[str, float] = field(default_factory=dict)
    threshold_used: float            = _ATS_POSITIVE_THRESHOLD

    evidence_sources: list[str] = field(default_factory=list)
    generated_at:     str       = ""
    notes:            list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ── Label mapping helpers ─────────────────────────────────────────────────────

def _actual_label(decision: str) -> str:
    """Map a recruiter-confirmed decision to ATS-style vocabulary.

    Recruiter vocabulary (accepted/rejected/shortlisted/review) is distinct
    from the AI-generated ATS decision (POSITIVE/REVIEW/NEGATIVE) — see
    hr_router.recruiter_feedback(). For fidelity comparison we collapse the
    recruiter vocabulary onto the ATS vocabulary: accepted/shortlisted ->
    POSITIVE, rejected -> NEGATIVE, anything else -> REVIEW.
    """
    d = (decision or "").strip().lower()
    if d in ("accepted", "shortlisted"):
        return "POSITIVE"
    if d == "rejected":
        return "NEGATIVE"
    return "REVIEW"


def _predicted_label(
    score: Optional[float],
    positive_threshold: float = _ATS_POSITIVE_THRESHOLD,
    review_threshold: float = _ATS_REVIEW_THRESHOLD,
) -> str:
    if score is None:
        return "REVIEW"
    if score >= positive_threshold:
        return "POSITIVE"
    if score >= review_threshold:
        return "REVIEW"
    return "NEGATIVE"


# ── Twin score prediction ─────────────────────────────────────────────────────

def _twin_predicted_score(
    score_breakdown: Optional[dict[str, float]],
    weights: dict[str, float],
) -> Optional[float]:
    """Recompute a weighted score from a recorded per-dimension breakdown.

    Returns None if score_breakdown is empty/missing or contains none of
    the known dimensions. Weights are renormalized over whatever dimensions
    are actually present, so a partial breakdown still yields a value.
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


# ── Confusion matrix / decision fidelity ──────────────────────────────────────

def _confusion_matrix(
    actual: list[str],
    predicted: list[str],
    positive_label: str = "POSITIVE",
) -> dict[str, int]:
    """Binary confusion matrix: `positive_label` is the positive class,
    every other label value is treated as the negative class.
    """
    tp = fp = tn = fn = 0
    for a, p in zip(actual, predicted):
        a_pos = a == positive_label
        p_pos = p == positive_label
        if a_pos and p_pos:
            tp += 1
        elif a_pos and not p_pos:
            fn += 1
        elif not a_pos and p_pos:
            fp += 1
        else:
            tn += 1
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn}


def _score_errors(
    events: list[dict],
    weights: dict[str, float],
) -> tuple[Optional[float], Optional[float]]:
    """Mean absolute error and root-mean-square error between the twin's
    predicted score and the ATS final_score recorded on each event.
    """
    errors: list[float] = []
    for e in events:
        sb = e.get("score_breakdown")
        predicted = _twin_predicted_score(sb, weights)
        actual = e.get("score")
        if predicted is None or not isinstance(actual, (int, float)):
            continue
        errors.append(float(actual) - predicted)

    if not errors:
        return None, None
    mae = sum(abs(err) for err in errors) / len(errors)
    rmse = math.sqrt(sum(err * err for err in errors) / len(errors))
    return round(mae, 2), round(rmse, 2)


# ── Spearman rank correlation ─────────────────────────────────────────────────

def _rank(values: list[float]) -> list[float]:
    """1-based ranks with ties resolved to the average rank of the group."""
    n = len(values)
    order = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks


def _spearman(x: list[float], y: list[float]) -> Optional[float]:
    """Spearman rank correlation coefficient with average-rank tie handling.

    Returns None for fewer than 2 paired values, mismatched lengths, or
    when either series has zero variance (correlation undefined).
    """
    n = len(x)
    if n < 2 or len(y) != n:
        return None

    rx = _rank(x)
    ry = _rank(y)
    mean_rx = sum(rx) / n
    mean_ry = sum(ry) / n

    num = sum((a - mean_rx) * (b - mean_ry) for a, b in zip(rx, ry))
    den_x = math.sqrt(sum((a - mean_rx) ** 2 for a in rx))
    den_y = math.sqrt(sum((b - mean_ry) ** 2 for b in ry))

    if den_x == 0 or den_y == 0:
        return None
    return round(num / (den_x * den_y), 3)


# ── Ranking fidelity ───────────────────────────────────────────────────────────

def _compute_ranking_fidelity(
    events: list[dict],
    weights: dict[str, float],
) -> tuple[Optional[float], int]:
    """Average Spearman correlation between actual and twin-predicted
    scores, computed separately per job_title (so cross-role score
    differences don't masquerade as ranking signal) and averaged.

    Jobs with fewer than 3 events are skipped (Spearman is uninformative
    on tiny samples). Returns (avg_correlation_or_None, total_events_used).
    """
    by_job: dict[str, list[dict]] = {}
    for e in events:
        if not e.get("score_breakdown"):
            continue
        job = e.get("job_title") or "—"
        by_job.setdefault(job, []).append(e)

    correlations: list[float] = []
    total_n = 0
    for job_events in by_job.values():
        if len(job_events) < 3:
            continue
        actual    = [float(e.get("score", 0.0)) for e in job_events]
        predicted = [_twin_predicted_score(e["score_breakdown"], weights) for e in job_events]
        if any(p is None for p in predicted):
            continue
        corr = _spearman(actual, predicted)
        if corr is not None:
            correlations.append(corr)
            total_n += len(job_events)

    if not correlations:
        return None, 0
    return round(sum(correlations) / len(correlations), 3), total_n


# ── Threshold fidelity ─────────────────────────────────────────────────────────

def _compute_threshold_alignment(
    events: list[dict],
    positive_threshold: float,
) -> Optional[float]:
    """How close the recruiter's empirical accept/reject midpoint is to the
    twin's POSITIVE threshold, expressed as 1 - |diff| / 100 (clamped to
    [0, 1]). Returns None unless both accepted and rejected scores exist.
    """
    accepted = [
        float(e["score"]) for e in events
        if _actual_label(e.get("decision", "")) == "POSITIVE"
        and isinstance(e.get("score"), (int, float))
    ]
    rejected = [
        float(e["score"]) for e in events
        if _actual_label(e.get("decision", "")) == "NEGATIVE"
        and isinstance(e.get("score"), (int, float))
    ]
    if not accepted or not rejected:
        return None

    estimated_threshold = (sum(accepted) / len(accepted) + sum(rejected) / len(rejected)) / 2.0
    diff = abs(estimated_threshold - positive_threshold)
    return round(max(0.0, 1.0 - diff / 100.0), 3)


# ── Explanation alignment ──────────────────────────────────────────────────────

def _tokenize(text: str) -> set[str]:
    words = re.findall(r"[A-Za-zÇĞİÖŞÜçğıöşü]{4,}", (text or "").lower())
    return {w for w in words if w not in _STOPWORDS}


def _compute_explanation_alignment(recruiter_id: str) -> tuple[Optional[float], int]:
    """Keyword-overlap (Jaccard) between a recruiter's free-text decision
    reasons (RecruiterProfile.decision_history[].reason) and the
    strengths/weaknesses/recommendation recorded in evaluation_events for
    the same job_title.

    This substitutes for the not-yet-implemented transparency_report /
    counterfactual_report fields: it uses the real text already captured
    by the existing feedback and evaluation-event flows.
    """
    profile = load_profile(recruiter_id)
    history = profile.decision_history or []
    eval_events = read_evaluation_events(recruiter_id, n=500)

    eval_words_by_job: dict[str, set[str]] = {}
    for ev in eval_events:
        job = ev.get("job_title", "")
        words: set[str] = set()
        for s in (ev.get("strengths") or []):
            words |= _tokenize(s)
        for s in (ev.get("weaknesses") or []):
            words |= _tokenize(s)
        if ev.get("recommendation"):
            words |= _tokenize(ev["recommendation"])
        if words:
            eval_words_by_job.setdefault(job, set()).update(words)

    scores: list[float] = []
    for entry in history:
        reason_words = _tokenize(entry.get("reason", ""))
        eval_words = eval_words_by_job.get(entry.get("req_title", ""))
        if not reason_words or not eval_words:
            continue
        union = reason_words | eval_words
        if not union:
            continue
        scores.append(len(reason_words & eval_words) / len(union))

    if not scores:
        return None, 0
    return round(sum(scores) / len(scores), 3), len(scores)


# ── Drift fidelity ──────────────────────────────────────────────────────────────

def _drift_fidelity(
    events: list[dict],
    weights: dict[str, float],
    positive_threshold: float = _ATS_POSITIVE_THRESHOLD,
) -> tuple[str, Optional[dict[str, Any]]]:
    """Compare twin decision-accuracy on the older vs newer half of the
    event history (events are assumed chronologically ordered, oldest
    first, as returned by read_recruiter_feedback_events).

    Returns ("insufficient_data", None) unless both halves have at least
    _DRIFT_MIN_HALF events with a usable score_breakdown and a defined
    accuracy. Otherwise returns ("stable" | "drifting", detail_dict).
    """
    usable = [e for e in events if e.get("score_breakdown")]
    n = len(usable)
    if n < _DRIFT_MIN_HALF * 2:
        return "insufficient_data", None

    mid = n // 2
    older, newer = usable[:mid], usable[mid:]

    def _accuracy(batch: list[dict]) -> Optional[float]:
        actual = [_actual_label(e.get("decision", "")) for e in batch]
        predicted = [
            _predicted_label(_twin_predicted_score(e["score_breakdown"], weights), positive_threshold)
            for e in batch
        ]
        cm = _confusion_matrix(actual, predicted, positive_label="POSITIVE")
        total = cm["tp"] + cm["tn"] + cm["fp"] + cm["fn"]
        if total == 0:
            return None
        return (cm["tp"] + cm["tn"]) / total

    acc_older = _accuracy(older)
    acc_newer = _accuracy(newer)
    if acc_older is None or acc_newer is None:
        return "insufficient_data", None

    delta = round(acc_newer - acc_older, 3)
    status = "drifting" if abs(delta) >= _DRIFT_THRESHOLD else "stable"
    return status, {
        "older_sample_size": len(older),
        "newer_sample_size": len(newer),
        "older_accuracy":    round(acc_older, 3),
        "newer_accuracy":    round(acc_newer, 3),
        "accuracy_delta":    delta,
    }


# ── Fidelity level ─────────────────────────────────────────────────────────────

def _fidelity_level(
    *,
    sample_size: int,
    decision_accuracy: Optional[float],
    score_mae: Optional[float],
    ranking_correlation: Optional[float],
    threshold_alignment: Optional[float],
    explanation_alignment: Optional[float],
    drift_status: str,
) -> tuple[int, str]:
    """Map the computed metrics onto a 0-6 fidelity level.

      0 insufficient_data      - too few events / no decision_accuracy
      1 low_fidelity            - decision_accuracy < 0.5
      2 emerging_fidelity       - decision_accuracy < 0.7 (or no MAE)
      3 moderate_fidelity       - decision_accuracy < 0.8 or MAE > 15
      4 good_fidelity           - decision_accuracy < 0.9 or MAE > 10
                                   or ranking_correlation < 0.5
      5 high_fidelity           - MAE > 5 or ranking_correlation < 0.7
                                   or threshold_alignment < 0.8
      6 validated_digital_twin  - all of the above thresholds met AND
                                   drift is stable AND explanation_alignment
                                   >= 0.3 AND sample_size >= 20
    """
    if sample_size < _MIN_SAMPLE_SIZE or decision_accuracy is None:
        return 0, _FIDELITY_LABELS[0]

    if decision_accuracy < 0.5:
        return 1, _FIDELITY_LABELS[1]

    if decision_accuracy < 0.7 or score_mae is None:
        return 2, _FIDELITY_LABELS[2]

    if decision_accuracy < 0.8 or score_mae > 15:
        return 3, _FIDELITY_LABELS[3]

    if (
        decision_accuracy < 0.9
        or score_mae > 10
        or ranking_correlation is None
        or ranking_correlation < 0.5
    ):
        return 4, _FIDELITY_LABELS[4]

    if (
        score_mae > 5
        or ranking_correlation < 0.7
        or threshold_alignment is None
        or threshold_alignment < 0.8
    ):
        return 5, _FIDELITY_LABELS[5]

    if (
        drift_status != "stable"
        or sample_size < 20
        or explanation_alignment is None
        or explanation_alignment < 0.3
    ):
        return 5, _FIDELITY_LABELS[5]

    return 6, _FIDELITY_LABELS[6]


# ── Top-level entry point ────────────────────────────────────────────────────

def compute_twin_fidelity(
    recruiter_id: str,
    tenant_id: str = "demo-company",
    weight_overrides: Optional[dict[str, float]] = None,
    threshold_override: Optional[float] = None,
) -> TwinFidelityReport:
    """Compute a TwinFidelityReport from already-recorded recruiter events.

    Pure function of on-disk state for `recruiter_id` — no LLM calls, no
    randomness, no writes. `weight_overrides` / `threshold_override` are
    optional knobs for future personalization layers; they default to the
    mirrored ATS production weights/threshold (see module docstring) so
    today's report reflects the actual ATS twin.
    """
    weights = dict(_DEFAULT_WEIGHTS)
    if weight_overrides:
        for dim, value in weight_overrides.items():
            if dim in weights and isinstance(value, (int, float)):
                weights[dim] = float(value)

    positive_threshold = (
        float(threshold_override) if threshold_override is not None else _ATS_POSITIVE_THRESHOLD
    )

    events = read_recruiter_feedback_events(recruiter_id, n=500)
    events_with_breakdown = [e for e in events if e.get("score_breakdown")]

    notes: list[str] = []
    if events and not events_with_breakdown:
        notes.append(
            "Recorded recruiter_feedback events exist, but none include "
            "score_breakdown (added after this engine was deployed). "
            "Fidelity will remain insufficient_data until new feedback "
            "events accrue."
        )

    actual_labels: list[str] = []
    predicted_labels: list[str] = []
    for e in events_with_breakdown:
        actual_labels.append(_actual_label(e.get("decision", "")))
        predicted_labels.append(
            _predicted_label(
                _twin_predicted_score(e["score_breakdown"], weights),
                positive_threshold,
            )
        )

    confusion: Optional[dict[str, int]] = None
    decision_accuracy = precision = recall = None
    if actual_labels:
        confusion = _confusion_matrix(actual_labels, predicted_labels, positive_label="POSITIVE")
        total = confusion["tp"] + confusion["tn"] + confusion["fp"] + confusion["fn"]
        if total:
            decision_accuracy = round((confusion["tp"] + confusion["tn"]) / total, 3)
        if (confusion["tp"] + confusion["fp"]) > 0:
            precision = round(confusion["tp"] / (confusion["tp"] + confusion["fp"]), 3)
        if (confusion["tp"] + confusion["fn"]) > 0:
            recall = round(confusion["tp"] / (confusion["tp"] + confusion["fn"]), 3)

    score_mae, score_rmse = _score_errors(events_with_breakdown, weights)
    ranking_correlation, ranking_n = _compute_ranking_fidelity(events_with_breakdown, weights)
    threshold_alignment = _compute_threshold_alignment(events_with_breakdown, positive_threshold)
    explanation_alignment, explanation_n = _compute_explanation_alignment(recruiter_id)
    drift_status, drift_detail = _drift_fidelity(events_with_breakdown, weights, positive_threshold)

    level, label = _fidelity_level(
        sample_size=len(events_with_breakdown),
        decision_accuracy=decision_accuracy,
        score_mae=score_mae,
        ranking_correlation=ranking_correlation,
        threshold_alignment=threshold_alignment,
        explanation_alignment=explanation_alignment,
        drift_status=drift_status,
    )

    return TwinFidelityReport(
        recruiter_id=recruiter_id,
        tenant_id=tenant_id,
        sample_size=len(events_with_breakdown),
        fidelity_level=level,
        fidelity_label=label,
        decision_accuracy=decision_accuracy,
        precision=precision,
        recall=recall,
        confusion_matrix=confusion,
        score_mae=score_mae,
        score_rmse=score_rmse,
        ranking_correlation=ranking_correlation,
        ranking_sample_size=ranking_n,
        threshold_alignment=threshold_alignment,
        explanation_alignment=explanation_alignment,
        explanation_sample_size=explanation_n,
        drift_status=drift_status,
        drift_detail=drift_detail,
        weights_used=weights,
        threshold_used=positive_threshold,
        evidence_sources=[
            "audit_logger recruiter_feedback events (candidates.jsonl, action_type=recruiter_feedback)",
            "audit_logger evaluation_events.jsonl",
            "recruiter_profile_store.decision_history",
        ],
        generated_at=datetime.now(timezone.utc).isoformat(),
        notes=notes,
    )


def recompute_and_store_fidelity(
    recruiter_id: str,
    tenant_id: str = "demo-company",
    weight_overrides: Optional[dict[str, float]] = None,
    threshold_override: Optional[float] = None,
) -> TwinFidelityReport:
    """Recompute the fidelity report and persist it on the recruiter's
    profile (RecruiterProfile.twin_fidelity), then return it.

    This is the validation-layer's only write: it stores a diagnostic
    report on the recruiter's own profile. It never modifies
    decision_history, shortlist_feedback, or any other field used by
    production scoring/personalization.
    """
    report = compute_twin_fidelity(
        recruiter_id,
        tenant_id=tenant_id,
        weight_overrides=weight_overrides,
        threshold_override=threshold_override,
    )
    profile = load_profile(recruiter_id)
    profile.twin_fidelity = report.to_dict()
    save_profile(profile)
    return report
