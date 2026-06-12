"""tests/pipeline/hr/test_job_package_endpoints.py — Phase 2/4/6/7 endpoints.

Covers the new additive endpoints added for the HR Workspace UX refactor:
  - GET  /job-packages/overview        (counts per pipeline_stage)
  - GET  /job-packages/{id}/board      (kanban columns)
  - PATCH /ats/candidates/{id}/job     (job assignment)
  - GET/POST /ats/candidates/{id}/interview-package

Calls the async endpoint functions directly (same pattern as
tests/test_hr_phase_b1.py), with isolated on-disk stores and
HR_AUTH_ENABLED=false so _resolve_auth uses X-Recruiter-ID / "demo-company".
No ATS scoring/ranking/feedback-persistence logic is exercised or modified.
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest
from fastapi import HTTPException

from src.pipeline.hr import ats_store, job_package_store
from src.services.api import hr_router


@pytest.fixture
def isolated_stores(tmp_path, monkeypatch):
    monkeypatch.setattr(ats_store, "_BASE_DIR", tmp_path / "hr_ats")
    monkeypatch.setattr(ats_store, "_LEGACY_FLAT_FILE", tmp_path / "hr_ats" / "candidates.json")
    monkeypatch.setattr(job_package_store, "_DATA_DIR", tmp_path / "hr_packages")
    monkeypatch.setenv("HR_AUTH_ENABLED", "false")
    return tmp_path


def test_list_job_packages_with_bearer_token_no_recruiter_header(isolated_stores, monkeypatch):
    """A logged-in recruiter sends only `Authorization: Bearer <token>` (no
    X-Recruiter-ID), exactly like the working ATS endpoints. list_job_packages
    must resolve recruiter_id from the token via _resolve_auth instead of
    raising 'X-Recruiter-ID header is required'."""
    monkeypatch.setenv("HR_AUTH_ENABLED", "true")
    monkeypatch.setattr(
        hr_router, "decode_access_token",
        lambda token: {"sub": "rec-jwt", "tenant_id": "demo-company"},
        raising=False,
    )
    monkeypatch.setattr(
        "src.pipeline.hr.auth_store.decode_access_token",
        lambda token: {"sub": "rec-jwt", "tenant_id": "demo-company"},
    )

    pkgs = asyncio.run(hr_router.list_job_packages(authorization="Bearer faketoken", x_recruiter_id=None))
    assert len(pkgs["packages"]) == 4


def test_create_job_package_with_bearer_token_no_recruiter_header(isolated_stores, monkeypatch):
    monkeypatch.setenv("HR_AUTH_ENABLED", "true")
    monkeypatch.setattr(
        "src.pipeline.hr.auth_store.decode_access_token",
        lambda token: {"sub": "rec-jwt", "tenant_id": "demo-company"},
    )

    body = hr_router.JobPackageCreateRequest(title="QA Engineer", seniority="mid", required_skills=["Selenium"])
    pkg = asyncio.run(hr_router.create_job_package(body, authorization="Bearer faketoken", x_recruiter_id=None))
    assert pkg["title"] == "QA Engineer"

    pkgs = asyncio.run(hr_router.list_job_packages(authorization="Bearer faketoken", x_recruiter_id=None))
    assert any(p["title"] == "QA Engineer" for p in pkgs["packages"])


def test_overview_route_not_shadowed_by_package_id_route(isolated_stores):
    """GET /job-packages/overview must hit job_packages_overview, not be
    swallowed by GET /job-packages/{package_id} (which would treat "overview"
    as a package_id and 404 with "Job package not found"). Regression test
    for route-registration-order bug — exercises real HTTP routing via
    TestClient, unlike the other tests here which call handlers directly."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    app = FastAPI()
    app.include_router(hr_router.hr_router, prefix="/api/hr")
    client = TestClient(app)

    resp = client.get("/api/hr/job-packages/overview", headers={"X-Recruiter-ID": "rec-1"})

    assert resp.status_code == 200
    data = resp.json()
    assert "packages" in data
    assert "unassigned_count" in data
    assert len(data["packages"]) == 4


def test_overview_seeds_packages_and_counts_candidates(isolated_stores):
    recruiter_id = "rec-1"

    pkgs = asyncio.run(hr_router.list_job_packages(x_recruiter_id=recruiter_id))
    backend_pkg = next(p for p in pkgs["packages"] if p["title"] == "Backend Developer")

    c1 = ats_store.create_candidate(recruiter_id=recruiter_id, session_id="s1", tenant_id="demo-company", name="A")
    c2 = ats_store.create_candidate(recruiter_id=recruiter_id, session_id="s2", tenant_id="demo-company", name="B")
    ats_store.update_candidate(c1["candidate_id"], tenant_id="demo-company", job_id=backend_pkg["package_id"])
    ats_store.update_candidate(
        c2["candidate_id"], tenant_id="demo-company",
        job_id=backend_pkg["package_id"], pipeline_stage="shortlisted",
    )

    overview = asyncio.run(hr_router.job_packages_overview(authorization=None, x_recruiter_id=recruiter_id))
    pkg_overview = next(p for p in overview["packages"] if p["package_id"] == backend_pkg["package_id"])

    assert pkg_overview["candidate_count"] == 2
    assert pkg_overview["stage_counts"]["waiting"] == 1
    assert pkg_overview["stage_counts"]["shortlisted"] == 1
    assert len(overview["packages"]) == 4


def test_board_groups_by_pipeline_stage(isolated_stores):
    recruiter_id = "rec-1"
    pkgs = asyncio.run(hr_router.list_job_packages(x_recruiter_id=recruiter_id))
    pkg = pkgs["packages"][0]

    c1 = ats_store.create_candidate(recruiter_id=recruiter_id, session_id="s1", tenant_id="demo-company", name="A")
    ats_store.update_candidate(
        c1["candidate_id"], tenant_id="demo-company",
        job_id=pkg["package_id"], pipeline_stage="interview",
    )

    board = asyncio.run(hr_router.job_package_board(pkg["package_id"], authorization=None, x_recruiter_id=recruiter_id))
    assert board["package"]["package_id"] == pkg["package_id"]
    assert len(board["columns"]["interview"]) == 1
    assert board["columns"]["interview"][0]["candidate_id"] == c1["candidate_id"]
    assert board["columns"]["waiting"] == []


def test_board_404_for_unknown_package(isolated_stores):
    with pytest.raises(HTTPException) as exc:
        asyncio.run(hr_router.job_package_board("does-not-exist", authorization=None, x_recruiter_id="rec-1"))
    assert exc.value.status_code == 404


def test_assign_candidate_job(isolated_stores):
    recruiter_id = "rec-1"
    pkgs = asyncio.run(hr_router.list_job_packages(x_recruiter_id=recruiter_id))
    pkg = pkgs["packages"][0]

    c1 = ats_store.create_candidate(recruiter_id=recruiter_id, session_id="s1", tenant_id="demo-company", name="A")

    body = hr_router.AssignJobRequest(job_id=pkg["package_id"])
    updated = asyncio.run(hr_router.assign_candidate_job(
        c1["candidate_id"], body, authorization=None, x_recruiter_id=recruiter_id,
    ))
    assert updated["job_id"] == pkg["package_id"]


def test_assign_candidate_job_unknown_package_404(isolated_stores):
    recruiter_id = "rec-1"
    c1 = ats_store.create_candidate(recruiter_id=recruiter_id, session_id="s1", tenant_id="demo-company", name="A")
    body = hr_router.AssignJobRequest(job_id="nope")
    with pytest.raises(HTTPException) as exc:
        asyncio.run(hr_router.assign_candidate_job(
            c1["candidate_id"], body, authorization=None, x_recruiter_id=recruiter_id,
        ))
    assert exc.value.status_code == 404


def test_session_upload_cv_recruiter_id_matches_ats_candidates_demo_mode(isolated_stores, monkeypatch):
    """A logged-in recruiter's browser sends `Authorization: Bearer <token>`
    with no `X-Recruiter-ID` for both /session/upload-cv and /ats/candidates
    (_authFetchHeaders omits X-Recruiter-ID whenever a token is present). In
    demo mode (HR_AUTH_ENABLED=false), the candidate created by uploading a CV
    must resolve to the SAME recruiter_id that GET /ats/candidates resolves to
    for an identical request -- otherwise the new candidate is orphaned under
    a session-derived recruiter_id and never appears in the ATS Pipeline.
    Regression test for the "uploaded candidate shows as (isimsiz)" bug."""
    monkeypatch.setattr(
        hr_router, "_extract_pdf",
        lambda raw: "Derya Aksu\nBackend Developer\nderya.aksu@example.com",
    )

    class _FakeUploadFile:
        filename     = "cv.pdf"
        content_type = "application/pdf"

        async def read(self):
            return b"%PDF-1.4 fake"

    # 1. CV upload + candidate creation
    upload = asyncio.run(hr_router.session_upload_cv(
        file=_FakeUploadFile(), session_id="sess-1",
        authorization="Bearer faketoken", x_recruiter_id=None,
    ))
    assert upload["candidate_name_found"] == "Derya Aksu"
    candidate_id = upload["ats_candidate_id"]

    # 2. Recruiter ownership — must match what GET /ats/candidates resolves to
    #    for the same (Authorization-only, no X-Recruiter-ID) request.
    record = ats_store.get_candidate(candidate_id, tenant_id="demo-company")
    assert record["recruiter_id"] == "demo-recruiter"
    assert record["name"] == "Derya Aksu"

    # 3. ATS Pipeline visibility
    candidates = asyncio.run(hr_router.list_ats_candidates(authorization="Bearer faketoken", x_recruiter_id=None))
    names = [c["name"] for c in candidates["candidates"]]
    assert "Derya Aksu" in names

    # 4. Job Packages visibility — newly uploaded candidate counts as unassigned
    overview = asyncio.run(hr_router.job_packages_overview(authorization="Bearer faketoken", x_recruiter_id=None))
    assert overview["unassigned_count"] == 1


def test_interview_package_generate_and_fetch(isolated_stores, monkeypatch):
    recruiter_id = "rec-1"
    c1 = ats_store.create_candidate(
        recruiter_id=recruiter_id, session_id="s1", tenant_id="demo-company",
        name="A", cv_text="Deneyimli Python geliştiricisi.",
    )

    fake_package = {
        "package_id": "pkg-1", "candidate_id": c1["candidate_id"], "job_id": "",
        "generated_at": "2026-01-01T00:00:00+00:00",
        "technical_questions": ["Q1"], "behavioral_questions": ["Q2"],
        "star_questions": ["Q3"], "follow_up_questions": ["Q4"],
        "raw_markdown": "# Teknik Sorular\n1. Q1\n",
    }

    def _fake_generate(**kwargs):
        return fake_package

    monkeypatch.setattr(
        "src.pipeline.hr.interview_package_generator.generate_interview_package",
        _fake_generate,
    )

    # Not generated yet -> 404
    with pytest.raises(HTTPException) as exc:
        asyncio.run(hr_router.get_interview_package_endpoint(
            c1["candidate_id"], authorization=None, x_recruiter_id=recruiter_id,
        ))
    assert exc.value.status_code == 404

    body = hr_router.InterviewPackageRequest(job_context="")
    result = asyncio.run(hr_router.generate_interview_package_endpoint(
        c1["candidate_id"], body, authorization=None, x_recruiter_id=recruiter_id,
    ))
    assert result["technical_questions"] == ["Q1"]

    fetched = asyncio.run(hr_router.get_interview_package_endpoint(
        c1["candidate_id"], authorization=None, x_recruiter_id=recruiter_id,
    ))
    assert fetched["package_id"] == "pkg-1"


def test_interview_package_requires_cv_text(isolated_stores):
    recruiter_id = "rec-1"
    c1 = ats_store.create_candidate(recruiter_id=recruiter_id, session_id="s1", tenant_id="demo-company", name="A")

    body = hr_router.InterviewPackageRequest(job_context="")
    with pytest.raises(HTTPException) as exc:
        asyncio.run(hr_router.generate_interview_package_endpoint(
            c1["candidate_id"], body, authorization=None, x_recruiter_id=recruiter_id,
        ))
    assert exc.value.status_code == 400


def test_recruiter_feedback_shortlist_sets_pipeline_stage_and_generates_package(isolated_stores, monkeypatch):
    recruiter_id = "rec-1"
    c1 = ats_store.create_candidate(
        recruiter_id=recruiter_id, session_id="s1", tenant_id="demo-company",
        name="A", cv_text="Deneyimli Python geliştiricisi.",
    )

    fake_package = {
        "package_id": "pkg-2", "candidate_id": c1["candidate_id"], "job_id": "",
        "generated_at": "2026-01-01T00:00:00+00:00",
        "technical_questions": ["Q1"], "behavioral_questions": ["Q2"],
        "star_questions": ["Q3"], "follow_up_questions": ["Q4"],
        "raw_markdown": "# Teknik Sorular\n1. Q1\n",
    }
    monkeypatch.setattr(hr_router, "_build_interview_package", lambda *a, **k: fake_package)

    body = hr_router.RecruiterFeedbackRequest(candidate_id=c1["candidate_id"], decision="shortlisted")
    result = asyncio.run(hr_router.recruiter_feedback(body, authorization=None, x_recruiter_id=recruiter_id))

    candidate = result["candidate"]
    assert candidate["stage"] == "interview_recommended"   # existing _FEEDBACK_STAGE_MAP, unchanged
    assert candidate["pipeline_stage"] == "interview"
    assert candidate["interview_package"]["package_id"] == "pkg-2"


def test_recruiter_feedback_accept_reject_pipeline_stage(isolated_stores):
    recruiter_id = "rec-1"
    c1 = ats_store.create_candidate(recruiter_id=recruiter_id, session_id="s1", tenant_id="demo-company", name="A")
    c2 = ats_store.create_candidate(recruiter_id=recruiter_id, session_id="s2", tenant_id="demo-company", name="B")

    r1 = asyncio.run(hr_router.recruiter_feedback(
        hr_router.RecruiterFeedbackRequest(candidate_id=c1["candidate_id"], decision="accepted"),
        authorization=None, x_recruiter_id=recruiter_id,
    ))
    assert r1["candidate"]["pipeline_stage"] == "accepted"
    assert r1["candidate"]["stage"] == "hired"

    r2 = asyncio.run(hr_router.recruiter_feedback(
        hr_router.RecruiterFeedbackRequest(candidate_id=c2["candidate_id"], decision="rejected"),
        authorization=None, x_recruiter_id=recruiter_id,
    ))
    assert r2["candidate"]["pipeline_stage"] == "rejected"
    assert r2["candidate"]["stage"] == "rejected"
