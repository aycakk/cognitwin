"""tests/pipeline/hr/test_recruiter_weight_learning.py — Recruiter Digital
Twin Phase-1 (Weight Learning + Persona Foundation).

Covers:
  - Cohen's d effect size (incl. edge cases -> None)
  - confidence/alpha bands
  - weight renormalization
  - insufficient-data handling (defaults returned, confidence_label =
    "insufficient_data")
  - persona generation + separate persistence (RecruiterPersona, stored
    apart from RecruiterProfile)

This module is informational only: these tests assert it never touches
ats_scoring/ats_store and only ever writes RecruiterPersona via
recruiter_persona_store.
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
from src.pipeline.hr import recruiter_persona_store as persona_store
from src.pipeline.hr.recruiter_weight_learning import (
    _DEFAULT_WEIGHTS,
    _MIN_SAMPLE_SIZE,
    _cohens_d,
    _confidence_and_alpha,
    _renormalize,
    compute_recruiter_persona,
    learn_recruiter_weights,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def isolated_stores(tmp_path, monkeypatch):
    monkeypatch.setattr(audit_logger, "_DATA_DIR", tmp_path / "hr_profiles")
    monkeypatch.setattr(profile_store, "_DATA_DIR", tmp_path / "hr_profiles")
    monkeypatch.setattr(persona_store, "_DATA_DIR", tmp_path / "hr_profiles")
    return tmp_path


def _breakdown(**overrides) -> dict[str, float]:
    """A score_breakdown where every dimension defaults to 50, with overrides."""
    bd = {dim: 50.0 for dim in _DEFAULT_WEIGHTS}
    bd.update(overrides)
    return bd


def _seed_event(recruiter_id, *, decision, score, breakdown, job_title="Backend Developer"):
    audit_logger.log_candidate_event(
        recruiter_id,
        candidate_name="Aday",
        job_title=job_title,
        decision=decision,
        score=score,
        action_type="recruiter_feedback",
        score_breakdown=breakdown,
    )


# ── 1. Cohen's d ──────────────────────────────────────────────────────────────

def test_cohens_d_basic():
    a = [10.0, 12.0, 14.0]
    b = [4.0, 6.0, 8.0]
    d = _cohens_d(a, b)
    assert d == pytest.approx(3.0, abs=0.01)


def test_cohens_d_negative_when_b_higher():
    a = [4.0, 6.0, 8.0]
    b = [10.0, 12.0, 14.0]
    d = _cohens_d(a, b)
    assert d == pytest.approx(-3.0, abs=0.01)


def test_cohens_d_insufficient_samples_returns_none():
    assert _cohens_d([1.0], [1.0, 2.0]) is None
    assert _cohens_d([1.0, 2.0], [1.0]) is None
    assert _cohens_d([], []) is None


def test_cohens_d_zero_pooled_variance_returns_none():
    # All values identical in both groups -> pooled variance is 0.
    assert _cohens_d([5.0, 5.0], [5.0, 5.0]) is None


# ── 2. Confidence / alpha bands ────────────────────────────────────────────────

def test_confidence_insufficient_below_minimum():
    level, label, alpha = _confidence_and_alpha(_MIN_SAMPLE_SIZE - 1)
    assert (level, label, alpha) == (0.0, "insufficient_data", 0.0)


def test_confidence_low_band():
    level, label, alpha = _confidence_and_alpha(_MIN_SAMPLE_SIZE)
    assert label == "low"
    assert 0.0 < level < 0.34
    assert alpha == pytest.approx(level * 0.5, abs=0.001)


def test_confidence_medium_band():
    level, label, alpha = _confidence_and_alpha(15)
    assert label == "medium"
    assert 0.34 <= level < 0.67


def test_confidence_high_band():
    level, label, alpha = _confidence_and_alpha(30)
    assert label == "high"
    assert level == 1.0
    assert alpha == pytest.approx(0.5)


def test_confidence_caps_at_high_sample_size():
    # Larger than _HIGH_CONFIDENCE_SIZE still caps at 1.0 / alpha 0.5.
    level, label, alpha = _confidence_and_alpha(1000)
    assert level == 1.0
    assert label == "high"
    assert alpha == pytest.approx(0.5)


# ── 3. Renormalization ─────────────────────────────────────────────────────────

def test_renormalize_sums_to_one():
    weights = {"a": 0.6, "b": 0.6}
    result = _renormalize(weights)
    assert sum(result.values()) == pytest.approx(1.0)
    assert result["a"] == pytest.approx(0.5)
    assert result["b"] == pytest.approx(0.5)


def test_renormalize_zero_total_returns_defaults():
    weights = {dim: 0.0 for dim in _DEFAULT_WEIGHTS}
    result = _renormalize(weights)
    assert result == _DEFAULT_WEIGHTS


def test_renormalize_negative_total_returns_defaults():
    weights = {"a": -1.0, "b": -1.0}
    result = _renormalize(weights)
    assert result == _DEFAULT_WEIGHTS


# ── 4. learn_recruiter_weights — insufficient data ────────────────────────────

def test_learn_weights_no_events_returns_defaults(isolated_stores):
    result = learn_recruiter_weights("rec-empty")
    assert result.sample_size == 0
    assert result.confidence_level == 0.0
    assert result.confidence_label == "insufficient_data"
    assert result.alpha == 0.0
    assert result.learned_weights == _DEFAULT_WEIGHTS
    assert result.notes  # explains insufficient data


def test_learn_weights_below_minimum_sample_returns_defaults(isolated_stores):
    for _ in range(_MIN_SAMPLE_SIZE - 1):
        _seed_event(
            "rec-small",
            decision="accepted",
            score=80.0,
            breakdown=_breakdown(technical_score=90.0),
        )
    result = learn_recruiter_weights("rec-small")
    assert result.sample_size == _MIN_SAMPLE_SIZE - 1
    assert result.confidence_label == "insufficient_data"
    assert result.learned_weights == _DEFAULT_WEIGHTS


def test_learn_weights_events_without_breakdown_returns_defaults(isolated_stores):
    # Simulate pre-existing events logged before score_breakdown existed.
    audit_logger.log_candidate_event(
        "rec-legacy", candidate_name="Aday", job_title="Backend Developer",
        decision="accepted", score=85.0, action_type="recruiter_feedback",
    )
    result = learn_recruiter_weights("rec-legacy")
    assert result.sample_size == 0
    assert result.learned_weights == _DEFAULT_WEIGHTS
    assert result.notes


# ── 5. learn_recruiter_weights — strong signal in one dimension ───────────────

def test_learn_weights_strong_technical_signal_increases_weight(isolated_stores):
    # Accepted candidates score very high on technical_score (with some
    # spread); rejected candidates score very low (with some spread). All
    # other dimensions are flat at 50 for everyone (zero variance -> Cohen's
    # d undefined -> no signal from those dimensions).
    accepted_tech = [90.0, 95.0, 100.0]
    rejected_tech = [10.0, 15.0, 20.0]
    for i in range(15):
        _seed_event(
            "rec-tech",
            decision="accepted",
            score=85.0,
            breakdown=_breakdown(technical_score=accepted_tech[i % 3]),
        )
    for i in range(15):
        _seed_event(
            "rec-tech",
            decision="rejected",
            score=40.0,
            breakdown=_breakdown(technical_score=rejected_tech[i % 3]),
        )

    result = learn_recruiter_weights("rec-tech")
    assert result.sample_size == 30
    assert result.accepted_n == 15
    assert result.rejected_n == 15
    assert result.confidence_label == "high"
    assert result.alpha == pytest.approx(0.5)

    # technical_score weight should increase above the ATS default (0.30),
    # since it's the only dimension with a positive accepted-vs-rejected
    # effect size.
    assert result.learned_weights["technical_score"] > _DEFAULT_WEIGHTS["technical_score"]
    assert sum(result.learned_weights.values()) == pytest.approx(1.0, abs=0.01)

    tech_expl = next(e for e in result.explanations if e.dimension == "technical_score")
    assert tech_expl.cohens_d is not None
    assert tech_expl.cohens_d > 0
    assert tech_expl.weight_delta > 0
    assert "increased" in tech_expl.explanation


def test_learn_weights_no_positive_signal_returns_defaults(isolated_stores):
    # No dimension differs between accepted and rejected -> zero signal.
    for _ in range(10):
        _seed_event("rec-flat", decision="accepted", score=70.0, breakdown=_breakdown())
    for _ in range(10):
        _seed_event("rec-flat", decision="rejected", score=70.0, breakdown=_breakdown())

    result = learn_recruiter_weights("rec-flat")
    assert result.sample_size == 20
    assert result.learned_weights == _DEFAULT_WEIGHTS
    assert any("positive accepted-vs-rejected effect" in n for n in result.notes)


# ── 6. compute_recruiter_persona — separate persistence ───────────────────────

def test_compute_recruiter_persona_persists_separately(isolated_stores):
    accepted_tech = [90.0, 95.0, 100.0]
    rejected_tech = [10.0, 15.0, 20.0]
    for i in range(15):
        _seed_event(
            "rec-persona",
            decision="accepted",
            score=85.0,
            breakdown=_breakdown(technical_score=accepted_tech[i % 3]),
        )
    for i in range(15):
        _seed_event(
            "rec-persona",
            decision="rejected",
            score=40.0,
            breakdown=_breakdown(technical_score=rejected_tech[i % 3]),
        )

    persona = compute_recruiter_persona("rec-persona")

    assert persona.recruiter_id == "rec-persona"
    assert persona.sample_size == 30
    assert persona.weight_overrides["technical_score"] > _DEFAULT_WEIGHTS["technical_score"]
    assert persona.weight_learning_confidence["confidence_label"] == "high"
    assert len(persona.weight_learning_explanations) == len(_DEFAULT_WEIGHTS)
    assert persona.generated_at

    # Stored in its own file, separate from RecruiterProfile.
    persona_path = isolated_stores / "hr_profiles" / "rec-persona_persona.json"
    profile_path = isolated_stores / "hr_profiles" / "rec-persona.json"
    assert persona_path.exists()
    assert not profile_path.exists()

    reloaded = persona_store.load_persona("rec-persona")
    assert reloaded.weight_overrides == persona.weight_overrides
    assert reloaded.sample_size == 30


def test_compute_recruiter_persona_insufficient_data(isolated_stores):
    persona = compute_recruiter_persona("rec-new")
    assert persona.sample_size == 0
    assert persona.weight_overrides == _DEFAULT_WEIGHTS
    assert persona.weight_learning_confidence["confidence_label"] == "insufficient_data"
    assert persona.notes
