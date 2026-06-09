"""tests/test_hr_phase_b1.py — Phase B.1: deterministic Recruiter Footprint layer.

Phase B.1 builds the FIRST visible digital-footprint surface: a purely
arithmetic summary over already-recorded recruiter decisions (Phase A.5
data). These tests pin down:

  - confidence scales strictly with sample size (no early persona claims)
  - metrics (rates, averages, thresholds) are correct, deterministic re-runs
  - the rendered Turkish explanation never invents a persona or uses
    protected-attribute language, regardless of confidence level
  - the API endpoint returns a well-formed summary
"""
import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest

from src.pipeline.hr import audit_logger
from src.pipeline.hr import recruiter_profile_store as profile_store
from src.pipeline.hr import footprint_engine
from src.services.api import hr_router


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def isolated_stores(tmp_path, monkeypatch):
    monkeypatch.setattr(audit_logger, "_DATA_DIR", tmp_path / "hr_profiles")
    monkeypatch.setattr(profile_store, "_DATA_DIR", tmp_path / "hr_profiles")
    monkeypatch.setenv("HR_AUTH_ENABLED", "false")
    return tmp_path


def _seed_decision(recruiter_id, *, candidate_name, decision, reason, job_title, score):
    """Mirror exactly what POST /api/hr/recruiter-feedback writes (Phase A.5)."""
    profile = profile_store.load_profile(recruiter_id)
    profile_store.update_from_feedback(
        profile, candidate_name=candidate_name, decision=decision,
        reason=reason, req_title=job_title,
    )
    audit_logger.log_candidate_event(
        recruiter_id, candidate_name=candidate_name, job_title=job_title,
        decision=decision, score=score, action_type="recruiter_feedback",
    )


_PROTECTED_ATTRIBUTE_TERMS = [
    "kadın", "erkek", "cinsiyet", "gender", "yaş", "age", "milliyet", "nationality",
    "din", "religion", "engelli", "disab", "hamile", "pregnan", "siyasi", "political",
    "medeni hal", "marital", "etnik", "ethnic", "ırk", "race", "ulus", "lgbt",
]
_PERSONA_FABRICATION_PHRASES = [
    "bu recruiter teknik adayları tercih ediyor",
    "bu recruiter genç adayları tercih ediyor",
    "bu recruiter şunu tercih ediyor",
    "recruiter persona",
    "personality type",
    "kişilik tipi",
]


# ── 1. No data → low confidence ──────────────────────────────────────────────

def test_no_data_returns_low_confidence(isolated_stores):
    summary = footprint_engine.compute_footprint_summary("rec-empty")
    assert summary.sample_size == 0
    assert summary.confidence == "low"
    assert summary.metrics["data_confidence"] == "low"
    assert "henüz" in summary.safe_explanation_tr or "Insufficient data" in summary.safe_explanation_tr


# ── 2. One decision does not produce a strong claim ──────────────────────────

def test_one_decision_does_not_produce_strong_claim(isolated_stores):
    _seed_decision("rec-1", candidate_name="Aday A", decision="accepted",
                   reason="iyi özgeçmiş", job_title="Backend Developer", score=85.0)

    summary = footprint_engine.compute_footprint_summary("rec-1")
    assert summary.sample_size == 1
    assert summary.confidence == "low"

    text = summary.safe_explanation_tr.lower()
    assert "insufficient data for strong conclusion" in text
    # Must not assert a confident pattern from a single data point
    assert "current data suggests" not in text or summary.confidence != "low"
    for phrase in _PERSONA_FABRICATION_PHRASES:
        assert phrase not in text


# ── 3. Accepted / rejected score averages are correct ────────────────────────

def test_accepted_and_rejected_score_averages_are_correct(isolated_stores):
    rid = "rec-2"
    for name, score in (("A1", 85.0), ("A2", 90.0), ("A3", 88.0)):
        _seed_decision(rid, candidate_name=name, decision="accepted",
                       reason="güçlü teknik geçmiş", job_title="Backend Developer", score=score)
    for name, score in (("R1", 40.0), ("R2", 45.0)):
        _seed_decision(rid, candidate_name=name, decision="rejected",
                       reason="deneyim yetersiz", job_title="Backend Developer", score=score)
    _seed_decision(rid, candidate_name="S1", decision="shortlisted",
                   reason="görüşmeye değer", job_title="Backend Developer", score=75.0)

    summary = footprint_engine.compute_footprint_summary(rid)
    m = summary.metrics

    assert m["accepted_count"] == 3
    assert m["rejected_count"] == 2
    assert m["shortlisted_count"] == 1
    assert m["average_score_accepted"] == pytest.approx(87.7, abs=0.05)   # (85+90+88)/3
    assert m["average_score_rejected"] == pytest.approx(42.5, abs=0.05)   # (40+45)/2
    assert m["average_score_shortlisted"] == pytest.approx(75.0, abs=0.05)
    assert m["average_score_all"] == pytest.approx(70.5, abs=0.05)        # 423/6


# ── 4. shortlist_rate is correct ─────────────────────────────────────────────

def test_shortlist_rate_is_correct(isolated_stores):
    rid = "rec-3"
    decisions = ["accepted", "accepted", "rejected", "rejected", "shortlisted", "review"]
    for i, d in enumerate(decisions):
        _seed_decision(rid, candidate_name=f"C{i}", decision=d,
                       reason="not", job_title="QA Engineer", score=60.0 + i)

    summary = footprint_engine.compute_footprint_summary(rid)
    m = summary.metrics
    assert m["total_decisions"] == 6
    assert m["shortlisted_count"] == 1
    # Engine rounds rates to 3 decimals for stable JSON output
    assert m["shortlist_rate"] == pytest.approx(round(1 / 6, 3), abs=1e-9)
    assert m["rejection_rate"] == pytest.approx(round(2 / 6, 3), abs=1e-9)


# ── 5. Thresholds are calculated deterministically ───────────────────────────

def test_thresholds_are_calculated_deterministically(isolated_stores):
    rid = "rec-4"
    for name, score in (("A1", 85.0), ("A2", 90.0), ("A3", 88.0)):
        _seed_decision(rid, candidate_name=name, decision="accepted",
                       reason="ok", job_title="Backend Developer", score=score)
    for name, score in (("R1", 40.0), ("R2", 45.0)):
        _seed_decision(rid, candidate_name=name, decision="rejected",
                       reason="ok", job_title="Backend Developer", score=score)

    s1 = footprint_engine.compute_footprint_summary(rid)
    s2 = footprint_engine.compute_footprint_summary(rid)

    # Pure function of on-disk state — identical inputs, identical thresholds
    assert s1.metrics["estimated_shortlist_threshold"] == s2.metrics["estimated_shortlist_threshold"]
    assert s1.metrics["estimated_reject_threshold"] == s2.metrics["estimated_reject_threshold"]

    avg_accepted = s1.metrics["average_score_accepted"]
    avg_rejected = s1.metrics["average_score_rejected"]
    expected_shortlist_threshold = round((avg_accepted + avg_rejected) / 2, 1)
    assert s1.metrics["estimated_shortlist_threshold"] == pytest.approx(expected_shortlist_threshold, abs=0.05)
    assert s1.metrics["estimated_reject_threshold"] == pytest.approx(avg_rejected, abs=0.05)


# ── 6. Output does not contain protected-attribute language ──────────────────

def test_output_does_not_contain_protected_attribute_language(isolated_stores):
    rid = "rec-5"
    for i in range(8):
        decision = "accepted" if i % 2 == 0 else "rejected"
        score = 85.0 if decision == "accepted" else 40.0
        _seed_decision(rid, candidate_name=f"Cand{i}", decision=decision,
                       reason="teknik mülakatta gözlemlenen performans",
                       job_title="Backend Developer", score=score)

    summary = footprint_engine.compute_footprint_summary(rid)
    text = summary.safe_explanation_tr.lower()
    for term in _PROTECTED_ATTRIBUTE_TERMS:
        assert term not in text, f"protected-attribute term leaked into explanation: {term!r}"


# ── 7. Output does not fabricate a recruiter persona ─────────────────────────

def test_output_does_not_fabricate_recruiter_persona(isolated_stores):
    rid = "rec-6"
    # Plenty of evidence (high confidence) — engine still must not assert a persona
    for i in range(25):
        decision = "accepted" if i % 3 == 0 else ("rejected" if i % 3 == 1 else "shortlisted")
        score = {"accepted": 88.0, "rejected": 42.0, "shortlisted": 70.0}[decision]
        _seed_decision(rid, candidate_name=f"Cand{i}", decision=decision,
                       reason="kayda değer geçmiş", job_title="Backend Developer", score=score)

    summary = footprint_engine.compute_footprint_summary(rid)
    assert summary.confidence == "high"
    text = summary.safe_explanation_tr.lower()

    for phrase in _PERSONA_FABRICATION_PHRASES:
        assert phrase not in text
    # Must explicitly disclaim that this is raw statistics, not a personality read
    assert "kişilik" not in text or "kişilik veya tercih profili" in text
    assert ("ham" in text) or ("istatist" in text)


# ── 8. API returns a valid summary ───────────────────────────────────────────

def test_api_returns_valid_footprint_summary(isolated_stores):
    rid = "demo-recruiter"
    _seed_decision(rid, candidate_name="Aday X", decision="accepted",
                   reason="güçlü portföy", job_title="Backend Developer", score=91.0)
    _seed_decision(rid, candidate_name="Aday Y", decision="rejected",
                   reason="deneyim yetersiz", job_title="Backend Developer", score=38.0)

    result = asyncio.run(hr_router.get_recruiter_footprint_summary(
        authorization=None, x_recruiter_id=rid,
    ))

    assert result["recruiter_id"] == rid
    assert result["sample_size"] == 2
    assert result["confidence"] == "low"
    assert "metrics" in result and isinstance(result["metrics"], dict)
    assert result["metrics"]["accepted_count"] == 1
    assert result["metrics"]["rejected_count"] == 1
    assert "evidence_sources" in result and len(result["evidence_sources"]) >= 1
    assert "generated_at" in result and result["generated_at"]
    assert "safe_explanation_tr" in result and result["safe_explanation_tr"]

    # The /recompute endpoint exposes the same deterministic computation
    recomputed = asyncio.run(hr_router.recompute_recruiter_footprint_summary(
        authorization=None, x_recruiter_id=rid,
    ))
    assert recomputed["sample_size"] == result["sample_size"]
    assert recomputed["metrics"]["accepted_count"] == result["metrics"]["accepted_count"]
