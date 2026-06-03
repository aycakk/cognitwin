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
  created_at            str   ISO 8601 UTC
  updated_at            str   ISO 8601 UTC
"""
from __future__ import annotations

import json
import pathlib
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
) -> dict:
    """Create a new ATS candidate record and return it."""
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
        return _load(tenant_id).get(candidate_id)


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
        return matches[0]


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
        rows = list(_load(tenant_id).values())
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
