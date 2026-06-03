"""pipeline/hr/personalization_store.py — Company & recruiter personalization.

Persistence:
  data/system/company_profiles/{tenant_id}.json   — CompanyProfile
  data/system/recruiter_prefs/{user_id}.json       — RecruiterPreferences
  data/system/candidate_memory/{candidate_id}.json — CandidateMemory

These stores power Phase 2 context injection into the HR agent prompts.
In Phase 1 they are populated via the API but not yet injected into prompts
(that wiring happens in Phase 2 when the agent prompt builder is extended).

==========================================================================
CompanyProfile — company-level hiring context
  tenant_id               str
  company_name            str
  hiring_criteria         list[str]   key skills / competencies valued
  preferred_email_tone    str         "professional" | "friendly" | "formal"
  remote_work_policy      str         e.g. "fully_remote" | "hybrid" | "onsite"
  interview_process       str         free-text description of the interview stages
  scoring_weights         dict        {"technical": 0.35, "experience": 0.25, ...}
  created_at              str
  updated_at              str

RecruiterPreferences — per-recruiter UX personalisation
  user_id                 str
  preferred_language      str         "tr" | "en"
  preferred_response_style str        "concise" | "detailed"
  email_signature         str         appended to all AI-drafted emails
  favorite_role_focus     str         e.g. "backend engineers" | "product managers"
  created_at              str
  updated_at              str

CandidateMemory — persistent memory across sessions for a single candidate
  candidate_id            str
  tenant_id               str
  notes                   list[str]
  evaluations             list[dict]
  supervisor_reviews      list[dict]
  created_at              str
  updated_at              str
"""
from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

_BASE_DIR        = Path("data/system")
_COMPANY_DIR     = _BASE_DIR / "company_profiles"
_RECRUITER_DIR   = _BASE_DIR / "recruiter_prefs"
_CANDIDATE_DIR   = _BASE_DIR / "candidate_memory"
_lock            = threading.Lock()


def _use_db() -> bool:
    import os  # noqa: PLC0415
    return os.environ.get("HR_DB_BACKEND", "json").lower() == "sqlite"

_DEFAULT_SCORING_WEIGHTS = {
    "technical":     0.30,
    "experience":    0.25,
    "role_fit":      0.20,
    "project":       0.15,
    "communication": 0.05,
    "github":        0.05,
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _ensure_dirs() -> None:
    for d in (_COMPANY_DIR, _RECRUITER_DIR, _CANDIDATE_DIR):
        d.mkdir(parents=True, exist_ok=True)


def _read_json(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


# ── CompanyProfile ────────────────────────────────────────────────────────────

def load_company_profile(tenant_id: str) -> dict:
    """
    Load the company hiring profile for a tenant.
    Returns defaults if none has been saved yet.
    """
    if _use_db():
        from src.pipeline.hr.db_repositories import load_company_profile as _db  # noqa: PLC0415
        result = _db(tenant_id)
        if result:
            return result
        return {
            "tenant_id": tenant_id, "company_name": "",
            "hiring_criteria": [], "preferred_email_tone": "professional",
            "remote_work_policy": "hybrid", "interview_process": "",
            "scoring_weights": _DEFAULT_SCORING_WEIGHTS.copy(),
            "created_at": _now_iso(), "updated_at": _now_iso(),
        }
    _ensure_dirs()
    raw = _read_json(_COMPANY_DIR / f"{tenant_id}.json")
    if raw:
        return raw
    return {
        "tenant_id":            tenant_id,
        "company_name":         "",
        "hiring_criteria":      [],
        "preferred_email_tone": "professional",
        "remote_work_policy":   "hybrid",
        "interview_process":    "",
        "scoring_weights":      _DEFAULT_SCORING_WEIGHTS.copy(),
        "created_at":           _now_iso(),
        "updated_at":           _now_iso(),
    }


def save_company_profile(tenant_id: str, profile: dict) -> dict:
    """
    Persist a company profile.  Merges with existing data so partial updates
    (e.g. only updating scoring_weights) work correctly.
    """
    if _use_db():
        from src.pipeline.hr.db_repositories import save_company_profile as _db  # noqa: PLC0415
        return _db(tenant_id, profile)
    with _lock:
        existing = load_company_profile(tenant_id)
        merged   = {**existing, **profile, "tenant_id": tenant_id, "updated_at": _now_iso()}
        # Merge scoring_weights carefully — keep defaults for missing keys
        if "scoring_weights" in profile:
            merged["scoring_weights"] = {
                **_DEFAULT_SCORING_WEIGHTS,
                **profile["scoring_weights"],
            }
        _write_json(_COMPANY_DIR / f"{tenant_id}.json", merged)
        return merged


# ── RecruiterPreferences ──────────────────────────────────────────────────────

def load_recruiter_prefs(user_id: str) -> dict:
    """
    Load per-recruiter UX preferences.
    Returns defaults if none have been saved yet.
    """
    if _use_db():
        from src.pipeline.hr.db_repositories import load_recruiter_prefs as _db  # noqa: PLC0415
        result = _db(user_id)
        if result:
            return result
        return {
            "user_id": user_id, "preferred_language": "tr",
            "preferred_response_style": "detailed", "email_signature": "",
            "favorite_role_focus": "", "created_at": _now_iso(), "updated_at": _now_iso(),
        }
    _ensure_dirs()
    raw = _read_json(_RECRUITER_DIR / f"{user_id}.json")
    if raw:
        return raw
    return {
        "user_id":                 user_id,
        "preferred_language":      "tr",
        "preferred_response_style": "detailed",
        "email_signature":         "",
        "favorite_role_focus":     "",
        "created_at":              _now_iso(),
        "updated_at":              _now_iso(),
    }


def save_recruiter_prefs(user_id: str, prefs: dict) -> dict:
    """Persist recruiter preferences — merges with existing data."""
    if _use_db():
        from src.pipeline.hr.db_repositories import save_recruiter_prefs as _db  # noqa: PLC0415
        return _db(user_id, prefs)
    with _lock:
        existing = load_recruiter_prefs(user_id)
        merged   = {**existing, **prefs, "user_id": user_id, "updated_at": _now_iso()}
        _write_json(_RECRUITER_DIR / f"{user_id}.json", merged)
        return merged


# ── CandidateMemory ───────────────────────────────────────────────────────────

def load_candidate_memory(candidate_id: str, tenant_id: str = "") -> dict:
    """
    Load persistent notes / evaluations for a candidate across sessions.
    tenant_id is stored but not used as a path segment — candidate_id is UUID.
    """
    _ensure_dirs()
    raw = _read_json(_CANDIDATE_DIR / f"{candidate_id}.json")
    if raw:
        return raw
    return {
        "candidate_id":    candidate_id,
        "tenant_id":       tenant_id,
        "notes":           [],
        "evaluations":     [],
        "supervisor_reviews": [],
        "created_at":      _now_iso(),
        "updated_at":      _now_iso(),
    }


def add_candidate_note(candidate_id: str, note: str, tenant_id: str = "") -> dict:
    """Append a free-text note to a candidate's memory."""
    with _lock:
        mem = load_candidate_memory(candidate_id, tenant_id=tenant_id)
        mem["notes"].append({"text": note, "timestamp": _now_iso()})
        mem["updated_at"] = _now_iso()
        _write_json(_CANDIDATE_DIR / f"{candidate_id}.json", mem)
        return mem


def add_candidate_evaluation(candidate_id: str, evaluation: dict, tenant_id: str = "") -> dict:
    """Append a structured evaluation record to a candidate's memory."""
    with _lock:
        mem = load_candidate_memory(candidate_id, tenant_id=tenant_id)
        mem["evaluations"].append({**evaluation, "timestamp": _now_iso()})
        mem["updated_at"] = _now_iso()
        _write_json(_CANDIDATE_DIR / f"{candidate_id}.json", mem)
        return mem


def add_supervisor_review(candidate_id: str, review: dict, tenant_id: str = "") -> dict:
    """Record a supervisor agent review against a candidate's memory."""
    with _lock:
        mem = load_candidate_memory(candidate_id, tenant_id=tenant_id)
        mem["supervisor_reviews"].append({**review, "timestamp": _now_iso()})
        mem["updated_at"] = _now_iso()
        _write_json(_CANDIDATE_DIR / f"{candidate_id}.json", mem)
        return mem
