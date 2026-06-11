"""tests/pipeline/hr/test_ats_store_pipeline_fields.py — additive ATS fields.

Covers the new, purely additive candidate fields introduced for the HR
Workspace UX refactor: job_id, pipeline_stage, cv_text, interview_package.
Does not touch ATS scoring/ranking — these fields are UI-grouping/storage
only.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest

from src.pipeline.hr import ats_store


@pytest.fixture
def isolated_store(tmp_path, monkeypatch):
    monkeypatch.setattr(ats_store, "_BASE_DIR", tmp_path / "hr_ats")
    monkeypatch.setattr(ats_store, "_LEGACY_FLAT_FILE", tmp_path / "hr_ats" / "candidates.json")
    return tmp_path


def test_create_candidate_has_new_field_defaults(isolated_store):
    record = ats_store.create_candidate(
        recruiter_id="rec-1", session_id="sess-1", tenant_id="t1",
        name="Ada Lovelace", cv_text="some cv text",
    )
    assert record["job_id"] == ""
    assert record["pipeline_stage"] == "waiting"
    assert record["cv_text"] == "some cv text"
    assert record["interview_package"] is None


def test_update_candidate_pipeline_stage_and_job_assignment(isolated_store):
    record = ats_store.create_candidate(recruiter_id="rec-1", session_id="sess-1", tenant_id="t1")
    cid = record["candidate_id"]

    updated = ats_store.update_candidate(cid, tenant_id="t1", job_id="job-123", pipeline_stage="shortlisted")
    assert updated["job_id"] == "job-123"
    assert updated["pipeline_stage"] == "shortlisted"

    fetched = ats_store.get_candidate(cid, tenant_id="t1")
    assert fetched["job_id"] == "job-123"
    assert fetched["pipeline_stage"] == "shortlisted"


def test_legacy_record_without_new_fields_gets_defaults(isolated_store):
    """Records written before this change (missing the new keys) must still
    load successfully with sensible defaults — backward compatible."""
    record = ats_store.create_candidate(recruiter_id="rec-1", session_id="sess-1", tenant_id="t1")
    cid = record["candidate_id"]

    # Simulate a legacy record by stripping the new keys directly on disk.
    data = ats_store._load("t1")
    for key in ("job_id", "pipeline_stage", "cv_text", "interview_package"):
        data[cid].pop(key, None)
    ats_store._save("t1", data)

    fetched = ats_store.get_candidate(cid, tenant_id="t1")
    assert fetched["job_id"] == ""
    assert fetched["pipeline_stage"] == "waiting"
    assert fetched["cv_text"] == ""
    assert fetched["interview_package"] is None

    rows = ats_store.list_candidates(tenant_id="t1", recruiter_id="rec-1")
    assert rows[0]["pipeline_stage"] == "waiting"


def test_get_or_create_candidate_persists_cv_text(isolated_store):
    record = ats_store.get_or_create_candidate(
        recruiter_id="rec-1", session_id="sess-1", tenant_id="t1",
        cv_text="Ada Lovelace CV content here", name="Ada Lovelace", email="ada@example.com",
    )
    assert record["cv_text"] == "Ada Lovelace CV content here"

    # Re-uploading the same CV (same email) reuses the candidate and updates cv_text.
    record2 = ats_store.get_or_create_candidate(
        recruiter_id="rec-1", session_id="sess-2", tenant_id="t1",
        cv_text="Ada Lovelace CV content here (updated)", name="Ada Lovelace", email="ada@example.com",
    )
    assert record2["candidate_id"] == record["candidate_id"]
    assert record2["cv_text"] == "Ada Lovelace CV content here (updated)"
