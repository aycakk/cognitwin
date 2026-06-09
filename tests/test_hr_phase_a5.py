"""tests/test_hr_phase_a5.py — Phase A.5: recruiter digital-footprint data plumbing.

Phase A.5 goal: prove that recruiter behavior is actually written to disk
*before* any footprint-engine work begins. This file pins down:

  1. The audit_logger.log_candidate_event / log_automation_event call
     signatures (the bug fixed in hr_router's /agent/run handler — both
     functions were previously called with kwargs that don't exist).
  2. The new POST /api/hr/recruiter-feedback endpoint actually writes
     decision_history, shortlist_feedback, and the candidate event log.
  3. The written data round-trips cleanly (no duplicates, no malformed
     records, profile summary reflects recent decisions).

No footprint *summaries* are generated or asserted here — only that the
raw behavior signals land correctly on disk (Task F constraint).
"""
import asyncio
import inspect
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest

from src.pipeline.hr import audit_logger
from src.pipeline.hr import recruiter_profile_store as profile_store
from src.pipeline.hr import ats_store
from src.services.api import hr_router


# ── Fixtures: isolate every JSON/JSONL store in a throwaway directory ────────

@pytest.fixture
def isolated_stores(tmp_path, monkeypatch):
    monkeypatch.setattr(audit_logger, "_DATA_DIR", tmp_path / "hr_profiles")
    monkeypatch.setattr(profile_store, "_DATA_DIR", tmp_path / "hr_profiles")
    monkeypatch.setattr(ats_store, "_BASE_DIR", tmp_path / "hr_ats")
    monkeypatch.setattr(ats_store, "_LEGACY_FLAT_FILE", tmp_path / "hr_ats" / "candidates.json")
    monkeypatch.setattr(ats_store, "_use_db", lambda: False)
    monkeypatch.setenv("HR_AUTH_ENABLED", "false")
    return tmp_path


@pytest.fixture
def candidate(isolated_stores):
    """A real ATS candidate record to give recruiter feedback against."""
    return ats_store.create_candidate(
        recruiter_id="rec-1", session_id="s1", tenant_id="demo-company",
        name="Ayşe Yılmaz", email="ayse.yilmaz@example.com",
        github_url="github.com/ayseyilmaz", filename="ayse_cv.pdf",
    )


def _post_feedback(**kwargs):
    """Call the recruiter_feedback endpoint coroutine directly (no HTTP layer)."""
    body = hr_router.RecruiterFeedbackRequest(**kwargs)
    return asyncio.run(hr_router.recruiter_feedback(
        body=body, authorization=None, x_recruiter_id="rec-1",
    ))


# ── 1 & 2. log_candidate_event / log_automation_event call signatures ────────

def test_log_candidate_event_accepts_documented_kwargs_only(isolated_stores):
    """Pin the real signature — this is what /agent/run must call with.

    Before the Phase A.5 fix, hr_router passed session_id= (not a parameter),
    which raised TypeError at runtime for every operational-intent turn.
    """
    params = set(inspect.signature(audit_logger.log_candidate_event).parameters)
    assert "session_id" not in params
    assert {"candidate_name", "job_title", "decision", "score", "action_type"} <= params

    audit_logger.log_candidate_event(
        "rec-1", candidate_name="Ayşe Yılmaz", job_title="Backend Developer",
        decision="POSITIVE", score=82.5, action_type="agent_run",
    )
    events = audit_logger.read_candidate_events("rec-1")
    assert len(events) == 1
    assert events[0]["candidate_name"] == "Ayşe Yılmaz"
    assert events[0]["action_type"] == "agent_run"
    assert events[0]["score"] == 82.5


def test_log_automation_event_accepts_documented_kwargs_only(isolated_stores):
    """Before the fix, hr_router passed session_id=/actions=/sub_intent=,
    none of which exist on log_automation_event — guaranteed TypeError."""
    params = set(inspect.signature(audit_logger.log_automation_event).parameters)
    assert not ({"session_id", "actions", "sub_intent"} & params)
    assert {"action_type", "candidate_name", "job_title", "status"} <= params

    audit_logger.log_automation_event(
        "rec-1", action_type="send_outreach_email", candidate_name="Ayşe Yılmaz",
        job_title="Backend Developer", status="triggered",
    )
    events = audit_logger.read_automation_events("rec-1")
    assert len(events) == 1
    assert events[0]["action_type"] == "send_outreach_email"
    assert events[0]["status"] == "triggered"


def test_agent_run_logging_calls_use_only_valid_kwargs():
    """Static guard: the /agent/run source must not regress to the old,
    broken kwargs (session_id=/actions=/sub_intent= on these two calls)."""
    src = inspect.getsource(hr_router.agent_run)
    # Both calls in this function must omit the invalid kwargs entirely.
    assert "log_candidate_event(\n            recruiter_id,\n                session_id" not in src
    assert "actions=n8n_triggered" not in src
    assert "sub_intent=meta.get" not in src


# ── 3 & 4. POST /api/hr/recruiter-feedback writes decision_history ───────────

def test_recruiter_feedback_accepted_writes_decision_history(candidate):
    result = _post_feedback(
        candidate_id=candidate["candidate_id"], decision="accepted",
        reason="Strong technical background", job_title="Backend Developer", score=88.0,
    )
    profile = profile_store.load_profile("rec-1")
    assert len(profile.decision_history) == 1
    entry = profile.decision_history[0]
    assert entry["candidate_name"] == "Ayşe Yılmaz"
    assert entry["decision"] == "accepted"
    assert entry["reason"] == "Strong technical background"
    assert entry["req_title"] == "Backend Developer"
    assert result["decision_count"] == 1

    # Stage is updated to a hired-pipeline stage, AI `decision` field untouched
    updated = ats_store.get_candidate(candidate["candidate_id"], tenant_id="demo-company")
    assert updated["stage"] == "hired"
    assert updated["decision"] == candidate["decision"]


def test_recruiter_feedback_rejected_writes_decision_history(candidate):
    result = _post_feedback(
        candidate_id=candidate["candidate_id"], decision="rejected",
        reason="Lacks required experience", job_title="Backend Developer", score=42.0,
    )
    profile = profile_store.load_profile("rec-1")
    assert len(profile.decision_history) == 1
    assert profile.decision_history[0]["decision"] == "rejected"
    assert profile.decision_history[0]["reason"] == "Lacks required experience"
    assert result["decision_count"] == 1

    updated = ats_store.get_candidate(candidate["candidate_id"], tenant_id="demo-company")
    assert updated["stage"] == "rejected"


# ── 5. shortlist_feedback writes accepted/rejected ids ───────────────────────

def test_recruiter_feedback_writes_shortlist_feedback_with_ids(candidate):
    cid = candidate["candidate_id"]

    accepted = _post_feedback(candidate_id=cid, decision="accepted", reason="great fit")
    profile = profile_store.load_profile("rec-1")
    assert len(profile.shortlist_feedback) == 1
    assert profile.shortlist_feedback[0]["accepted_ids"] == [cid]
    assert profile.shortlist_feedback[0]["rejected_ids"] == []
    assert accepted["shortlist_count"] == 1

    rejected = _post_feedback(candidate_id=cid, decision="rejected", reason="not a fit")
    profile = profile_store.load_profile("rec-1")
    assert len(profile.shortlist_feedback) == 2
    assert profile.shortlist_feedback[1]["accepted_ids"] == []
    assert profile.shortlist_feedback[1]["rejected_ids"] == [cid]
    assert rejected["shortlist_count"] == 2

    # "review" must NOT create shortlist feedback (per spec — only shortlist/accept/reject)
    _post_feedback(candidate_id=cid, decision="review", reason="needs another look")
    profile = profile_store.load_profile("rec-1")
    assert len(profile.shortlist_feedback) == 2


# ── 6. No duplicate or malformed records ─────────────────────────────────────

def test_no_duplicate_or_malformed_records(candidate):
    cid = candidate["candidate_id"]

    _post_feedback(candidate_id=cid, decision="shortlisted", reason="promising", job_title="Backend Developer")
    _post_feedback(candidate_id=cid, decision="accepted", reason="confirmed hire", job_title="Backend Developer")

    profile = profile_store.load_profile("rec-1")
    # Two distinct decisions recorded — no silent overwrite, no duplication
    assert len(profile.decision_history) == 2
    assert [d["decision"] for d in profile.decision_history] == ["shortlisted", "accepted"]
    assert len(profile.shortlist_feedback) == 2
    # shortlist_ids must be unique (no collision / duplicate ids)
    ids = [s["shortlist_id"] for s in profile.shortlist_feedback]
    assert len(ids) == len(set(ids))

    # Every decision_history / shortlist_feedback entry has the expected,
    # non-empty required keys — no malformed/partial records
    for entry in profile.decision_history:
        assert set(entry) == {"candidate_name", "decision", "reason", "req_title"}
        assert entry["candidate_name"]
        assert entry["decision"]
    for entry in profile.shortlist_feedback:
        assert set(entry) == {"shortlist_id", "accepted_ids", "rejected_ids", "comment"}
        assert entry["shortlist_id"]

    events = audit_logger.read_candidate_events("rec-1")
    assert len(events) == 2
    for ev in events:
        assert ev["recruiter_id"] == "rec-1"
        assert ev["action_type"] == "recruiter_feedback"
        assert ev["candidate_name"] == "Ayşe Yılmaz"
        assert ev["created_at"]


# ── 7. Profile summary includes recent decision ──────────────────────────────

def test_profile_summary_includes_recent_decision(candidate):
    result = _post_feedback(
        candidate_id=candidate["candidate_id"], decision="accepted",
        reason="Excellent communication skills", job_title="Backend Developer",
    )
    summary = result["profile_summary"]
    assert "Recent decisions" in summary
    assert "ACCEPTED" in summary
    assert "Ayşe Yılmaz" in summary
    assert "Backend Developer" in summary
    assert "Excellent communication skills" in summary

    # Phase A.5 constraint: no fabricated footprint narrative ("prefers
    # technical candidates" etc.) — only raw recorded behavior is rendered.
    assert "prefers" not in summary.lower()
    assert "pattern" not in summary.lower()


# ── 8. Data can be read back for a future digital footprint engine ──────────

def test_written_data_is_readable_back_for_future_footprint_use(candidate):
    cid = candidate["candidate_id"]
    _post_feedback(candidate_id=cid, decision="accepted", reason="strong CV", job_title="Backend Developer", score=91.0)

    # decision_history / shortlist_feedback survive a fresh load_profile()
    reloaded = profile_store.load_profile("rec-1")
    assert reloaded.decision_history[0]["candidate_name"] == "Ayşe Yılmaz"
    assert reloaded.shortlist_feedback[0]["accepted_ids"] == [cid]

    # candidate event log carries every field the spec requires for the
    # footprint engine: recruiter_id, candidate_name, job_title, decision,
    # score, action_type, timestamp (created_at)
    events = audit_logger.read_candidate_events("rec-1")
    record = events[0]
    for key in ("recruiter_id", "candidate_name", "job_title", "decision",
                "score", "action_type", "created_at"):
        assert key in record and record[key] not in (None, "")
    assert record["score"] == 91.0
    assert record["decision"] == "accepted"


# ── 404 guard ─────────────────────────────────────────────────────────────────

def test_recruiter_feedback_unknown_candidate_returns_404(isolated_stores):
    from fastapi import HTTPException
    with pytest.raises(HTTPException) as exc_info:
        _post_feedback(candidate_id="does-not-exist", decision="accepted")
    assert exc_info.value.status_code == 404
