"""tests/pipeline/hr/test_recruiter_twin_fidelity.py — Recruiter Digital Twin
Fidelity Engine (validation-only).

Covers:
  - confusion matrix correctness
  - decision-accuracy / precision / recall edge cases (incl. zero-division -> None)
  - Spearman rank correlation, including tie handling
  - fidelity-level boundaries (0-6)
  - drift-status threshold boundaries (stable vs drifting vs insufficient_data)
  - empty-data handling end to end via compute_twin_fidelity()

This module is STRICTLY READ-ONLY / validation-only: these tests assert it
never touches ATS scoring and only ever writes RecruiterProfile.twin_fidelity.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest

from src.pipeline.hr import audit_logger
from src.pipeline.hr import recruiter_profile_store as profile_store
from src.pipeline.hr.recruiter_twin_fidelity import (
    _DEFAULT_WEIGHTS,
    _actual_label,
    _confusion_matrix,
    _drift_fidelity,
    _fidelity_level,
    _predicted_label,
    _spearman,
    _twin_predicted_score,
    compute_twin_fidelity,
    recompute_and_store_fidelity,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def isolated_stores(tmp_path, monkeypatch):
    monkeypatch.setattr(audit_logger, "_DATA_DIR", tmp_path / "hr_profiles")
    monkeypatch.setattr(profile_store, "_DATA_DIR", tmp_path / "hr_profiles")
    return tmp_path


def _full_breakdown(value: float) -> dict[str, float]:
    """A score_breakdown where every dimension equals `value`, so the
    twin's weighted prediction (weights sum to 1.0) is also `value`."""
    return {dim: value for dim in _DEFAULT_WEIGHTS}


def _seed_event(recruiter_id, *, decision, score, breakdown_value, job_title="Backend Developer"):
    audit_logger.log_candidate_event(
        recruiter_id,
        candidate_name="Aday",
        job_title=job_title,
        decision=decision,
        score=score,
        action_type="recruiter_feedback",
        score_breakdown=_full_breakdown(breakdown_value),
    )


# ── 1. Confusion matrix correctness ──────────────────────────────────────────

def test_confusion_matrix_basic():
    actual    = ["POSITIVE", "POSITIVE", "NEGATIVE", "NEGATIVE"]
    predicted = ["POSITIVE", "NEGATIVE", "NEGATIVE", "POSITIVE"]
    cm = _confusion_matrix(actual, predicted, positive_label="POSITIVE")
    assert cm == {"tp": 1, "fp": 1, "tn": 1, "fn": 1}


def test_confusion_matrix_all_correct():
    actual    = ["POSITIVE", "NEGATIVE", "POSITIVE"]
    predicted = ["POSITIVE", "NEGATIVE", "POSITIVE"]
    cm = _confusion_matrix(actual, predicted, positive_label="POSITIVE")
    assert cm == {"tp": 2, "fp": 0, "tn": 1, "fn": 0}


def test_confusion_matrix_treats_review_as_negative_class():
    # REVIEW is not the positive_label, so it is bucketed with NEGATIVE.
    actual    = ["POSITIVE", "REVIEW"]
    predicted = ["POSITIVE", "POSITIVE"]
    cm = _confusion_matrix(actual, predicted, positive_label="POSITIVE")
    assert cm == {"tp": 1, "fp": 1, "tn": 0, "fn": 0}


def test_confusion_matrix_empty():
    cm = _confusion_matrix([], [], positive_label="POSITIVE")
    assert cm == {"tp": 0, "fp": 0, "tn": 0, "fn": 0}


# ── 2. Label mapping helpers ─────────────────────────────────────────────────

def test_actual_label_mapping():
    assert _actual_label("accepted") == "POSITIVE"
    assert _actual_label("shortlisted") == "POSITIVE"
    assert _actual_label("rejected") == "NEGATIVE"
    assert _actual_label("review") == "REVIEW"
    assert _actual_label("") == "REVIEW"


def test_predicted_label_thresholds():
    assert _predicted_label(85.0) == "POSITIVE"
    assert _predicted_label(80.0) == "POSITIVE"   # boundary, inclusive
    assert _predicted_label(79.9) == "REVIEW"
    assert _predicted_label(50.0) == "REVIEW"     # boundary, inclusive
    assert _predicted_label(49.9) == "NEGATIVE"
    assert _predicted_label(None) == "REVIEW"


def test_twin_predicted_score_full_breakdown():
    breakdown = {
        "technical_score": 100, "experience_score": 100, "role_fit_score": 100,
        "project_score": 100, "github_score": 100, "communication_score": 100,
    }
    assert _twin_predicted_score(breakdown, _DEFAULT_WEIGHTS) == 100.0


def test_twin_predicted_score_empty_returns_none():
    assert _twin_predicted_score(None, _DEFAULT_WEIGHTS) is None
    assert _twin_predicted_score({}, _DEFAULT_WEIGHTS) is None


# ── 3. Spearman rank correlation, including ties ─────────────────────────────

def test_spearman_perfect_positive():
    assert _spearman([1, 2, 3, 4], [10, 20, 30, 40]) == 1.0


def test_spearman_perfect_negative():
    assert _spearman([1, 2, 3, 4], [40, 30, 20, 10]) == -1.0


def test_spearman_with_ties():
    # x has a tie (2, 2) -> average rank 2.5 for both
    result = _spearman([1, 2, 2, 3], [1, 2, 3, 4])
    assert result == pytest.approx(0.949, abs=0.005)


def test_spearman_insufficient_data():
    assert _spearman([1], [2]) is None
    assert _spearman([1, 2], [1]) is None


def test_spearman_zero_variance_returns_none():
    # All values identical -> denominator is zero -> undefined correlation
    assert _spearman([5, 5, 5], [1, 2, 3]) is None


# ── 4. Fidelity level boundaries ─────────────────────────────────────────────

def test_fidelity_level_insufficient_data_low_sample():
    level, label = _fidelity_level(
        sample_size=4, decision_accuracy=1.0, score_mae=0.0,
        ranking_correlation=1.0, threshold_alignment=1.0,
        explanation_alignment=1.0, drift_status="stable",
    )
    assert (level, label) == (0, "insufficient_data")


def test_fidelity_level_insufficient_data_no_accuracy():
    level, label = _fidelity_level(
        sample_size=10, decision_accuracy=None, score_mae=None,
        ranking_correlation=None, threshold_alignment=None,
        explanation_alignment=None, drift_status="insufficient_data",
    )
    assert (level, label) == (0, "insufficient_data")


def test_fidelity_level_1_low_accuracy():
    level, label = _fidelity_level(
        sample_size=10, decision_accuracy=0.4, score_mae=20,
        ranking_correlation=0.0, threshold_alignment=0.0,
        explanation_alignment=0.0, drift_status="stable",
    )
    assert (level, label) == (1, "low_fidelity")


def test_fidelity_level_2_emerging_no_mae():
    level, label = _fidelity_level(
        sample_size=10, decision_accuracy=0.6, score_mae=None,
        ranking_correlation=None, threshold_alignment=None,
        explanation_alignment=None, drift_status="insufficient_data",
    )
    assert (level, label) == (2, "emerging_fidelity")


def test_fidelity_level_3_moderate_high_mae():
    level, label = _fidelity_level(
        sample_size=10, decision_accuracy=0.75, score_mae=20,
        ranking_correlation=0.0, threshold_alignment=0.0,
        explanation_alignment=0.0, drift_status="stable",
    )
    assert (level, label) == (3, "moderate_fidelity")


def test_fidelity_level_4_good_low_ranking_correlation():
    level, label = _fidelity_level(
        sample_size=10, decision_accuracy=0.85, score_mae=8,
        ranking_correlation=0.3, threshold_alignment=0.9,
        explanation_alignment=0.9, drift_status="stable",
    )
    assert (level, label) == (4, "good_fidelity")


def test_fidelity_level_5_high_mae_above_5():
    level, label = _fidelity_level(
        sample_size=10, decision_accuracy=0.95, score_mae=8,
        ranking_correlation=0.75, threshold_alignment=0.9,
        explanation_alignment=0.9, drift_status="stable",
    )
    assert (level, label) == (5, "high_fidelity")


def test_fidelity_level_5_small_sample_blocks_level_6():
    level, label = _fidelity_level(
        sample_size=10, decision_accuracy=0.95, score_mae=4,
        ranking_correlation=0.75, threshold_alignment=0.9,
        explanation_alignment=0.5, drift_status="stable",
    )
    assert (level, label) == (5, "high_fidelity")


def test_fidelity_level_6_validated():
    level, label = _fidelity_level(
        sample_size=20, decision_accuracy=0.95, score_mae=4,
        ranking_correlation=0.75, threshold_alignment=0.9,
        explanation_alignment=0.5, drift_status="stable",
    )
    assert (level, label) == (6, "validated_digital_twin")


def test_fidelity_level_6_blocked_by_drift():
    level, label = _fidelity_level(
        sample_size=20, decision_accuracy=0.95, score_mae=4,
        ranking_correlation=0.75, threshold_alignment=0.9,
        explanation_alignment=0.5, drift_status="drifting",
    )
    assert (level, label) == (5, "high_fidelity")


# ── 5. Drift threshold boundaries ─────────────────────────────────────────────

def test_drift_insufficient_data_below_min_sample():
    events = [
        {"decision": "accepted", "score": 85, "score_breakdown": _full_breakdown(85)}
        for _ in range(8)  # < _DRIFT_MIN_HALF * 2 == 10
    ]
    status, detail = _drift_fidelity(events, _DEFAULT_WEIGHTS)
    assert status == "insufficient_data"
    assert detail is None


def test_drift_stable_within_threshold():
    # Older half: 10/10 correct (accuracy 1.0).
    older = [
        {"decision": "accepted", "score": 85, "score_breakdown": _full_breakdown(85)}
        for _ in range(10)
    ]
    # Newer half: 9/10 correct (accuracy 0.9) -> delta = -0.1 (< 0.15) -> stable.
    newer = [
        {"decision": "accepted", "score": 85, "score_breakdown": _full_breakdown(85)}
        for _ in range(9)
    ] + [
        {"decision": "rejected", "score": 85, "score_breakdown": _full_breakdown(85)}
    ]
    status, detail = _drift_fidelity(older + newer, _DEFAULT_WEIGHTS)
    assert status == "stable"
    assert detail["older_accuracy"] == 1.0
    assert detail["newer_accuracy"] == 0.9
    assert detail["accuracy_delta"] == pytest.approx(-0.1)


def test_drift_drifting_beyond_threshold():
    # Older half: 5/5 correct (accuracy 1.0).
    older = [
        {"decision": "accepted", "score": 85, "score_breakdown": _full_breakdown(85)}
        for _ in range(5)
    ]
    # Newer half: 4/5 correct (accuracy 0.8) -> delta = -0.2 (>= 0.15) -> drifting.
    newer = [
        {"decision": "accepted", "score": 85, "score_breakdown": _full_breakdown(85)}
        for _ in range(4)
    ] + [
        {"decision": "rejected", "score": 85, "score_breakdown": _full_breakdown(85)}
    ]
    status, detail = _drift_fidelity(older + newer, _DEFAULT_WEIGHTS)
    assert status == "drifting"
    assert detail["accuracy_delta"] == pytest.approx(-0.2)


# ── 6. End-to-end via compute_twin_fidelity() — empty data handling ─────────

def test_compute_twin_fidelity_no_events_is_insufficient_data(isolated_stores):
    report = compute_twin_fidelity("rec-empty")
    assert report.sample_size == 0
    assert report.fidelity_level == 0
    assert report.fidelity_label == "insufficient_data"
    assert report.decision_accuracy is None
    assert report.confusion_matrix is None
    assert report.drift_status == "insufficient_data"


def test_compute_twin_fidelity_events_without_breakdown_is_insufficient_data(isolated_stores):
    # Simulate pre-existing events logged before score_breakdown existed.
    audit_logger.log_candidate_event(
        "rec-legacy", candidate_name="Aday", job_title="Backend Developer",
        decision="accepted", score=85.0, action_type="recruiter_feedback",
    )
    report = compute_twin_fidelity("rec-legacy")
    assert report.sample_size == 0
    assert report.fidelity_level == 0
    assert report.notes  # explains why fidelity is insufficient_data


# ── 7. End-to-end — precision/recall edge cases (zero division -> None) ─────

def test_compute_twin_fidelity_precision_recall_none_when_no_predicted_positives(isolated_stores):
    # All events: recruiter rejected (actual NEGATIVE), twin also predicts
    # NEGATIVE (breakdown well below the 50 REVIEW threshold) -> tp=fp=fn=0.
    for _ in range(6):
        _seed_event("rec-allneg", decision="rejected", score=20.0, breakdown_value=20.0)

    report = compute_twin_fidelity("rec-allneg")
    assert report.sample_size == 6
    assert report.confusion_matrix == {"tp": 0, "fp": 0, "tn": 6, "fn": 0}
    assert report.decision_accuracy == 1.0
    assert report.precision is None
    assert report.recall is None


def test_compute_twin_fidelity_perfect_alignment(isolated_stores):
    # 6 accepted candidates all scored 90 (twin predicts POSITIVE, matches).
    for _ in range(6):
        _seed_event("rec-allpos", decision="accepted", score=90.0, breakdown_value=90.0)

    report = compute_twin_fidelity("rec-allpos")
    assert report.sample_size == 6
    assert report.confusion_matrix == {"tp": 6, "fp": 0, "tn": 0, "fn": 0}
    assert report.decision_accuracy == 1.0
    assert report.precision == 1.0
    assert report.recall == 1.0
    assert report.score_mae == 0.0
    assert report.score_rmse == 0.0


# ── 8. recompute_and_store_fidelity() persists on RecruiterProfile only ─────

def test_recompute_and_store_fidelity_persists_on_profile(isolated_stores):
    for _ in range(6):
        _seed_event("rec-store", decision="accepted", score=90.0, breakdown_value=90.0)

    report = recompute_and_store_fidelity("rec-store")
    profile = profile_store.load_profile("rec-store")

    assert profile.twin_fidelity is not None
    assert profile.twin_fidelity["fidelity_level"] == report.fidelity_level
    assert profile.twin_fidelity["recruiter_id"] == "rec-store"
    # No production fields were touched by the validation layer.
    assert profile.decision_history == []
    assert profile.shortlist_feedback == []
