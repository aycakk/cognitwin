"""tests/test_hr_phase_a.py — Phase A characterization & regression tests.

Phase A goal: uploading the SAME CV twice must produce
  - the same candidate_id (no duplicate ATS record)
  - the same ATS final_score / decision (deterministic scoring)

These tests pin down two things:
  1. Characterization of the scoring dimension functions that must NOT change
     while we fix the non-deterministic _fit_score (regression guard).
  2. New behaviour for duplicate detection / stable identity / deterministic
     final scoring that Phase A introduces.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest

from src.pipeline.hr.ats_scoring import (
    _tech_score,
    _exp_score,
    _project_score,
    _github_score,
    _comm_score,
    _fit_score,
    score_candidate,
    extract_email_from_cv,
)
from src.pipeline.hr import ats_store
from src.services.api.hr_router import _detect_candidate_name


_CV_STRONG = """
Ayşe Yılmaz
ayse.yilmaz@example.com
github.com/ayseyilmaz

Hakkımda
Backend geliştirici, 6 yıl deneyim. Python, FastAPI, PostgreSQL, Docker,
Kubernetes, AWS, React, TypeScript, Redis, Kafka ile projeler geliştirdim.

Projeler
- E-ticaret mikroservis platformu (github.com/ayseyilmaz/ecommerce)
- Gerçek zamanlı bildirim sistemi (portfolio: github.com/ayseyilmaz/notify)

Eğitim
İstanbul Teknik Üniversitesi, Bilgisayar Mühendisliği, Yüksek Lisans

Diller
İngilizce (ileri seviye), Türkçe (anadil)
"""


_CV_WEAK = """
Mehmet Demir
mehmet.demir@example.com

1 yıl deneyim. HTML, CSS biliyorum.
"""


# ── 1. Characterization: deterministic dimension scoring (pin current values) ─

def test_tech_score_is_pure_function_of_cv_text():
    assert _tech_score(_CV_STRONG) == _tech_score(_CV_STRONG)
    assert _tech_score(_CV_STRONG) > _tech_score(_CV_WEAK)


def test_exp_score_reads_years_from_cv_text():
    assert _exp_score(_CV_STRONG) == 87.0   # "6 yıl deneyim" -> best=6 -> >=5
    assert _exp_score(_CV_WEAK) == 52.0     # "1 yıl deneyim" -> best=1 -> >=1


def test_project_score_counts_project_and_github_signals():
    assert _project_score(_CV_STRONG) == _project_score(_CV_STRONG)
    assert _project_score(_CV_STRONG) > _project_score(_CV_WEAK)


def test_github_score_detects_github_url():
    assert _github_score(_CV_STRONG) == 82.0
    assert _github_score(_CV_WEAK) == 36.0


def test_comm_score_rewards_structure_language_education_length():
    assert _comm_score(_CV_STRONG) == 85.0    # hakkımda(+15) + dil(+10) + eğitim(+10), no length bonus
    assert _comm_score(_CV_WEAK) == 50.0      # none of the bonus signals present


# ── 2. _fit_score must be deterministic — pure function of (cv, job_title) ───

def test_fit_score_is_deterministic_and_ignores_llm_analysis_text():
    """_fit_score must depend only on (cv_text, job_title).

    Before the Phase A fix it additionally scanned an LLM-generated
    `analysis` string for Turkish sentiment keywords ("uygun"/"eksik"/...),
    so the same CV could score differently across runs depending on what
    the model happened to write. The fixed signature has no such parameter.
    """
    import inspect
    params = list(inspect.signature(_fit_score).parameters)
    assert "analysis" not in params, "‎_fit_score must not depend on LLM analysis text"

    a = _fit_score(_CV_STRONG, "Backend Developer")
    b = _fit_score(_CV_STRONG, "Backend Developer")
    assert a == b


def test_score_candidate_is_deterministic_regardless_of_draft_text():
    """The same CV must always produce the same final_score/decision —
    score_candidate must not be influenced by varying LLM output text."""
    r1 = score_candidate(cv_text=_CV_STRONG, job_title="Backend Developer",
                         candidate_name="Ayşe Yılmaz", candidate_email="ayse.yilmaz@example.com")
    r2 = score_candidate(cv_text=_CV_STRONG, job_title="Backend Developer",
                         candidate_name="Ayşe Yılmaz", candidate_email="ayse.yilmaz@example.com")

    assert r1.final_score == r2.final_score
    assert r1.decision == r2.decision
    assert r1.role_fit_score == r2.role_fit_score


def test_score_candidate_signature_has_no_analysis_text_param():
    import inspect
    params = list(inspect.signature(score_candidate).parameters)
    assert "analysis_text" not in params


# ── 3. Stable candidate identity extraction ──────────────────────────────────

def test_extract_email_from_cv_is_stable():
    assert extract_email_from_cv(_CV_STRONG) == "ayse.yilmaz@example.com"
    assert extract_email_from_cv(_CV_STRONG) == extract_email_from_cv(_CV_STRONG)


def test_detect_candidate_name_skips_section_headers():
    assert _detect_candidate_name(_CV_STRONG) == "Ayşe Yılmaz"
    # Repeated extraction must be stable (pure function of text)
    assert _detect_candidate_name(_CV_STRONG) == _detect_candidate_name(_CV_STRONG)


def test_detect_candidate_name_does_not_match_known_section_headers():
    cv = "Teknik Yetkinlikler\nJohn Smith\njohn@example.com\n"
    assert _detect_candidate_name(cv) == "John Smith"


# ── 4. Duplicate CV detection (ats_store) ────────────────────────────────────

@pytest.fixture
def isolated_ats_store(tmp_path, monkeypatch):
    """Point the JSON-backed ATS store at a throwaway directory per test."""
    monkeypatch.setattr(ats_store, "_BASE_DIR", tmp_path / "hr_ats")
    monkeypatch.setattr(ats_store, "_LEGACY_FLAT_FILE", tmp_path / "hr_ats" / "candidates.json")
    monkeypatch.setattr(ats_store, "_use_db", lambda: False)
    return ats_store


def test_compute_cv_hash_is_stable_and_whitespace_insensitive(isolated_ats_store):
    h1 = ats_store.compute_cv_hash(_CV_STRONG)
    h2 = ats_store.compute_cv_hash(_CV_STRONG)
    h3 = ats_store.compute_cv_hash(_CV_STRONG.replace("\n", "\n\n   "))
    assert h1 == h2 == h3
    assert ats_store.compute_cv_hash(_CV_WEAK) != h1


def test_same_cv_uploaded_twice_reuses_candidate_no_duplicate(isolated_ats_store):
    email = extract_email_from_cv(_CV_STRONG)

    first = isolated_ats_store.get_or_create_candidate(
        recruiter_id="rec-1", session_id="session-A", cv_text=_CV_STRONG,
        tenant_id="acme", name="Ayşe Yılmaz", email=email,
        github_url="github.com/ayseyilmaz", filename="ayse_cv.pdf",
    )
    second = isolated_ats_store.get_or_create_candidate(
        recruiter_id="rec-1", session_id="session-B", cv_text=_CV_STRONG,
        tenant_id="acme", name="Ayşe Yılmaz", email=email,
        github_url="github.com/ayseyilmaz", filename="ayse_cv_copy.pdf",
    )

    assert first["candidate_id"] == second["candidate_id"]
    all_records = isolated_ats_store.list_candidates(tenant_id="acme", limit=100)
    assert len(all_records) == 1


def test_same_cv_without_email_dedupes_via_content_hash(isolated_ats_store):
    cv_no_email = _CV_STRONG.replace("ayse.yilmaz@example.com", "")

    first = isolated_ats_store.get_or_create_candidate(
        recruiter_id="rec-1", session_id="session-A", cv_text=cv_no_email,
        tenant_id="acme", name="Ayşe Yılmaz", email="", github_url="", filename="cv1.pdf",
    )
    second = isolated_ats_store.get_or_create_candidate(
        recruiter_id="rec-1", session_id="session-B", cv_text=cv_no_email,
        tenant_id="acme", name="Ayşe Yılmaz", email="", github_url="", filename="cv2.pdf",
    )

    assert first["candidate_id"] == second["candidate_id"]
    assert len(isolated_ats_store.list_candidates(tenant_id="acme", limit=100)) == 1


def test_different_cvs_create_distinct_candidates(isolated_ats_store):
    a = isolated_ats_store.get_or_create_candidate(
        recruiter_id="rec-1", session_id="session-A", cv_text=_CV_STRONG,
        tenant_id="acme", name="Ayşe Yılmaz", email=extract_email_from_cv(_CV_STRONG),
        github_url="", filename="a.pdf",
    )
    b = isolated_ats_store.get_or_create_candidate(
        recruiter_id="rec-1", session_id="session-B", cv_text=_CV_WEAK,
        tenant_id="acme", name="Mehmet Demir", email=extract_email_from_cv(_CV_WEAK),
        github_url="", filename="b.pdf",
    )

    assert a["candidate_id"] != b["candidate_id"]
    assert len(isolated_ats_store.list_candidates(tenant_id="acme", limit=100)) == 2


def test_reupload_keeps_same_ats_score_for_same_job(isolated_ats_store):
    """End-to-end Phase A guarantee: same CV + same job -> same candidate_id,
    same final_score, same match score (deterministic _fit_score)."""
    email = extract_email_from_cv(_CV_STRONG)

    rec1 = isolated_ats_store.get_or_create_candidate(
        recruiter_id="rec-1", session_id="s1", cv_text=_CV_STRONG,
        tenant_id="acme", name="Ayşe Yılmaz", email=email, filename="cv.pdf",
    )
    rec2 = isolated_ats_store.get_or_create_candidate(
        recruiter_id="rec-1", session_id="s2", cv_text=_CV_STRONG,
        tenant_id="acme", name="Ayşe Yılmaz", email=email, filename="cv.pdf",
    )
    assert rec1["candidate_id"] == rec2["candidate_id"]

    score1 = score_candidate(cv_text=_CV_STRONG, job_title="Backend Developer",
                             candidate_name="Ayşe Yılmaz", candidate_email=email)
    score2 = score_candidate(cv_text=_CV_STRONG, job_title="Backend Developer",
                             candidate_name="Ayşe Yılmaz", candidate_email=email)
    assert score1.final_score == score2.final_score
    assert score1.decision == score2.decision


# ── 5. Existing CRUD behaviour must keep working (no regressions) ────────────

def test_create_get_update_delete_candidate_roundtrip(isolated_ats_store):
    rec = isolated_ats_store.create_candidate(
        recruiter_id="rec-1", session_id="s1", tenant_id="acme",
        name="Test User", email="test@example.com", filename="t.pdf",
    )
    assert rec["candidate_id"]
    fetched = isolated_ats_store.get_candidate(rec["candidate_id"], tenant_id="acme")
    assert fetched["name"] == "Test User"

    updated = isolated_ats_store.update_candidate(rec["candidate_id"], tenant_id="acme", stage="screening")
    assert updated["stage"] == "screening"

    assert isolated_ats_store.delete_candidate(rec["candidate_id"], tenant_id="acme") is True
    assert isolated_ats_store.get_candidate(rec["candidate_id"], tenant_id="acme") is None


def test_get_by_session_returns_most_recent(isolated_ats_store):
    isolated_ats_store.create_candidate(recruiter_id="r", session_id="shared", tenant_id="acme", name="Old")
    newest = isolated_ats_store.create_candidate(recruiter_id="r", session_id="shared", tenant_id="acme", name="New")
    found = isolated_ats_store.get_by_session("shared", tenant_id="acme")
    assert found["candidate_id"] == newest["candidate_id"]
