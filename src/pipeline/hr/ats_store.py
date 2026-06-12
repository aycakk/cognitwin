"""pipeline/hr/ats_store.py — Thread-safe JSON persistence for ATS candidates.

Storage:  data/hr_ats/{tenant_id}/candidates.json   (one file per tenant)

Backwards-compat: calls without tenant_id default to "demo-company".
On first access, the legacy flat file data/hr_ats/candidates.json is
automatically migrated into data/hr_ats/demo-company/candidates.json
so existing demo data is preserved.

Each record:
  candidate_id          str
  tenant_id             str   (NEW — tenant isolation key)
  recruiter_id          str
  session_id            str
  name                  str
  email                 str
  github_url            str
  uploaded_cv_filename  str
  cv_hash               str   (NEW — content fingerprint for dedup, JSON backend only)
  stage                 str   (applied → screening → ai_screening →
                                technical_review → interview_recommended →
                                rejected | hired)
  scores                dict  {technical, experience, role_fit, communication,
                                project, github, final} 0-100 each
  decision              str   POSITIVE | REVIEW | NEGATIVE | ""
  scoring_reasoning     str
  missing_information   list[str]
  supervisor_status     str   pending | approved | blocked
  supervisor_issues     list[str]
  email_status          str   not_sent | sent | blocked
  job_id                str   (NEW — assigned Job Package id, "" if unassigned)
  pipeline_stage        str   (NEW — recruiter-facing UI grouping, independent
                                of `stage`: waiting | shortlisted | interview |
                                accepted | rejected)
  cv_text               str   (NEW — full extracted CV text, persisted for
                                reuse by interview package generation)
  interview_package     dict | None  (NEW — generated interview question
                                package, see interview_package_generator.py)
  created_at            str   ISO 8601 UTC
  updated_at            str   ISO 8601 UTC
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
import threading
import uuid
from datetime import datetime, timezone
from typing import Optional

# ── Storage ───────────────────────────────────────────────────────────────────

_BASE_DIR         = pathlib.Path("data/hr_ats")
_LEGACY_FLAT_FILE = _BASE_DIR / "candidates.json"   # pre-tenant flat store
_lock             = threading.Lock()

_DEFAULT_TENANT = "demo-company"


def _use_db() -> bool:
    import os  # noqa: PLC0415
    return os.environ.get("HR_DB_BACKEND", "json").lower() == "sqlite"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def compute_cv_hash(cv_text: str) -> str:
    """Stable content fingerprint for a CV — used to recognise a re-uploaded
    CV that has no extractable email (whitespace-insensitive, case-folded so
    re-exported / re-saved copies of the same CV still match)."""
    normalized = re.sub(r"\s+", " ", cv_text).strip().lower()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _tenant_dir(tenant_id: str) -> pathlib.Path:
    return _BASE_DIR / tenant_id


def _store_file(tenant_id: str) -> pathlib.Path:
    return _tenant_dir(tenant_id) / "candidates.json"


def _ensure_tenant_dir(tenant_id: str) -> None:
    _tenant_dir(tenant_id).mkdir(parents=True, exist_ok=True)


# ── One-time migration of legacy flat file ────────────────────────────────────

def _migrate_legacy_if_needed() -> None:
    """
    If the old data/hr_ats/candidates.json exists and the demo-company
    per-tenant file does not, move the data across.  Runs at most once.
    """
    legacy = _LEGACY_FLAT_FILE
    dest   = _store_file(_DEFAULT_TENANT)
    if legacy.exists() and not dest.exists():
        _ensure_tenant_dir(_DEFAULT_TENANT)
        try:
            data = json.loads(legacy.read_text(encoding="utf-8"))
            dest.write_text(
                json.dumps(data, ensure_ascii=False, indent=2, default=str),
                encoding="utf-8",
            )
            legacy.rename(legacy.with_suffix(".json.migrated"))
            print(
                f"DEBUG: ATS_MIGRATED legacy={legacy} dest={dest} "
                f"records={len(data)}",
                flush=True,
            )
        except Exception as exc:
            print(f"DEBUG: ATS_MIGRATION_FAILED err={exc!r}", flush=True)


# Run migration once at module import time
_migrate_legacy_if_needed()


# ── Internal load / save ──────────────────────────────────────────────────────

def _load(tenant_id: str) -> dict[str, dict]:
    _ensure_tenant_dir(tenant_id)
    path = _store_file(tenant_id)
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _with_new_field_defaults(record: dict) -> dict:
    """Backfill additive fields (job_id/pipeline_stage/cv_text/interview_package)
    on records written before these fields existed. JSON backend only."""
    record.setdefault("job_id", "")
    record.setdefault("pipeline_stage", "waiting")
    record.setdefault("cv_text", "")
    record.setdefault("interview_package", None)
    return record


def _save(tenant_id: str, data: dict[str, dict]) -> None:
    _ensure_tenant_dir(tenant_id)
    _store_file(tenant_id).write_text(
        json.dumps(data, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )


# ── Public API ─────────────────────────────────────────────────────────────────

def create_candidate(
    *,
    recruiter_id: str,
    session_id:   str,
    tenant_id:    str = _DEFAULT_TENANT,
    name:         str = "",
    email:        str = "",
    github_url:   str = "",
    filename:     str = "",
    cv_hash:      str = "",
    job_id:       str = "",
    cv_text:      str = "",
) -> dict:
    """Create a new ATS candidate record and return it.

    cv_hash is persisted in the JSON backend only (used by find_duplicate to
    recognise a re-uploaded CV that has no extractable email). The SQL schema
    has no such column, so DB-backend mode falls back to email/github_url
    matching — see find_duplicate.

    job_id / cv_text / pipeline_stage are JSON-backend fields (UI grouping +
    interview package generation only — never consulted by ATS scoring).
    """
    candidate_id = str(uuid.uuid4())
    if _use_db():
        from src.pipeline.hr.db_repositories import create_candidate as _db  # noqa: PLC0415
        record = _db(
            candidate_id=candidate_id, recruiter_id=recruiter_id,
            session_id=session_id,    tenant_id=tenant_id,
            name=name, email=email,   github_url=github_url, filename=filename,
        )
        print(
            f"DEBUG: ATS_CANDIDATE_CREATED(db) id={candidate_id!r} "
            f"tenant={tenant_id!r} name={name!r}",
            flush=True,
        )
        record.setdefault("job_id", job_id)
        record.setdefault("pipeline_stage", "waiting")
        record.setdefault("cv_text", cv_text)
        record.setdefault("interview_package", None)
        return record

    with _lock:
        data = _load(tenant_id)
        now          = _now_iso()
        record: dict = {
            "candidate_id":         candidate_id,
            "tenant_id":            tenant_id,
            "recruiter_id":         recruiter_id,
            "session_id":           session_id,
            "name":                 name,
            "email":                email,
            "github_url":           github_url,
            "uploaded_cv_filename": filename,
            "cv_hash":              cv_hash,
            "stage":                "applied",
            "scores": {
                "technical_score":     0.0,
                "experience_score":    0.0,
                "role_fit_score":      0.0,
                "communication_score": 0.0,
                "project_score":       0.0,
                "github_score":        0.0,
                "final_score":         0.0,
            },
            "decision":            "",
            "scoring_reasoning":   "",
            "missing_information": [],
            "supervisor_status":   "pending",
            "supervisor_issues":   [],
            "email_status":        "not_sent",
            "job_id":              job_id,
            "pipeline_stage":      "waiting",
            "cv_text":             cv_text,
            "interview_package":   None,
            "created_at":          now,
            "updated_at":          now,
        }
        data[candidate_id] = record
        _save(tenant_id, data)
        print(
            f"DEBUG: ATS_CANDIDATE_CREATED id={candidate_id!r} "
            f"tenant={tenant_id!r} name={name!r} session={session_id!r}",
            flush=True,
        )
        return record


def get_candidate(
    candidate_id: str,
    tenant_id:    str = _DEFAULT_TENANT,
) -> Optional[dict]:
    """Return candidate record or None.  Only searches within tenant."""
    if _use_db():
        from src.pipeline.hr.db_repositories import get_candidate as _db  # noqa: PLC0415
        return _db(candidate_id, tenant_id=tenant_id)
    with _lock:
        record = _load(tenant_id).get(candidate_id)
        return _with_new_field_defaults(record) if record else None


def get_by_session(
    session_id: str,
    tenant_id:  str = _DEFAULT_TENANT,
) -> Optional[dict]:
    """Return the most recent candidate for a session within tenant, or None."""
    if _use_db():
        from src.pipeline.hr.db_repositories import get_candidate_by_session as _db  # noqa: PLC0415
        return _db(session_id, tenant_id=tenant_id)
    with _lock:
        data    = _load(tenant_id)
        matches = [r for r in data.values() if r.get("session_id") == session_id]
        if not matches:
            return None
        matches.sort(key=lambda r: r.get("created_at", ""), reverse=True)
        return _with_new_field_defaults(matches[0])


def find_duplicate(
    tenant_id: str = _DEFAULT_TENANT,
    *,
    email:      str = "",
    cv_hash:    str = "",
    github_url: str = "",
) -> Optional[dict]:
    """Look up an existing candidate by stable identity within a tenant.

    Match priority — email > cv_hash > github_url:
      - email is the strongest cross-session identity signal (one person,
        one inbox);
      - cv_hash catches the exact same CV re-uploaded when no email could
        be extracted;
      - github_url is the weakest signal (can be shared across an
        organisation's members), used only as a last resort.

    Returns None if nothing matches — the caller should then create a new
    record.
    """
    rows = list_candidates(tenant_id=tenant_id, limit=10_000)

    norm_email = email.strip().lower()
    if norm_email:
        for r in rows:
            if (r.get("email") or "").strip().lower() == norm_email:
                return r

    if cv_hash:
        for r in rows:
            if r.get("cv_hash") and r["cv_hash"] == cv_hash:
                return r

    norm_github = github_url.strip().lower()
    if norm_github:
        for r in rows:
            if (r.get("github_url") or "").strip().lower() == norm_github:
                return r

    return None


def get_or_create_candidate(
    *,
    recruiter_id: str,
    session_id:   str,
    cv_text:      str,
    tenant_id:    str = _DEFAULT_TENANT,
    name:         str = "",
    email:        str = "",
    github_url:   str = "",
    filename:     str = "",
) -> dict:
    """Return the existing candidate for this CV/identity, or create one.

    Prevents duplicate ATS records when the same person uploads the same (or
    a near-identical) CV more than once: matches first on email, then on CV
    content hash, then on GitHub URL (see find_duplicate). On a match, the
    session_id is updated so follow-up turns resolve to the same
    candidate_id — no new record is written and existing scores/decision are
    left untouched.
    """
    cv_hash  = compute_cv_hash(cv_text)
    existing = find_duplicate(tenant_id, email=email, cv_hash=cv_hash, github_url=github_url)
    if existing:
        candidate_id = existing["candidate_id"]
        update_candidate(
            candidate_id, tenant_id=tenant_id, session_id=session_id,
            cv_hash=cv_hash, cv_text=cv_text,
        )
        print(
            f"DEBUG: ATS_CANDIDATE_REUSED id={candidate_id!r} "
            f"tenant={tenant_id!r} session={session_id!r} (duplicate CV detected)",
            flush=True,
        )
        return get_candidate(candidate_id, tenant_id=tenant_id) or existing

    return create_candidate(
        recruiter_id=recruiter_id, session_id=session_id, tenant_id=tenant_id,
        name=name, email=email, github_url=github_url, filename=filename,
        cv_hash=cv_hash, cv_text=cv_text,
    )


def update_candidate(
    candidate_id: str,
    tenant_id:    str = _DEFAULT_TENANT,
    **fields,
) -> Optional[dict]:
    """Merge fields into an existing record within tenant.  Nested 'scores' dict is merged."""
    if _use_db():
        from src.pipeline.hr.db_repositories import update_candidate as _db  # noqa: PLC0415
        return _db(candidate_id, tenant_id=tenant_id, **fields)
    with _lock:
        data   = _load(tenant_id)
        record = data.get(candidate_id)
        if not record:
            return None
        record = _with_new_field_defaults(record)
        if "scores" in fields:
            record["scores"].update(fields.pop("scores"))
        record.update(fields)
        record["updated_at"] = _now_iso()
        data[candidate_id] = record
        _save(tenant_id, data)
        return record


def list_candidates(
    tenant_id:    str = _DEFAULT_TENANT,
    recruiter_id: str = "",
    limit:        int = 100,
) -> list[dict]:
    """Return candidates for tenant sorted by created_at descending."""
    if _use_db():
        from src.pipeline.hr.db_repositories import list_candidates as _db  # noqa: PLC0415
        return _db(tenant_id=tenant_id, recruiter_id=recruiter_id, limit=limit)
    with _lock:
        rows = [_with_new_field_defaults(r) for r in _load(tenant_id).values()]
    if recruiter_id:
        rows = [r for r in rows if r.get("recruiter_id") == recruiter_id]
    rows.sort(key=lambda r: r.get("created_at", ""), reverse=True)
    return rows[:limit]


def delete_candidate(
    candidate_id: str,
    tenant_id:    str = _DEFAULT_TENANT,
) -> bool:
    """Remove a candidate record.  Returns True if it existed."""
    if _use_db():
        from src.pipeline.hr.db_repositories import delete_candidate as _db  # noqa: PLC0415
        return _db(candidate_id, tenant_id=tenant_id)
    with _lock:
        data = _load(tenant_id)
        if candidate_id not in data:
            return False
        del data[candidate_id]
        _save(tenant_id, data)
        return True
