"""pipeline/hr/db_repositories.py — SQLAlchemy repository functions.

Every public function here has the same signature and return type as its
counterpart in the JSON stores (auth_store, tenant_store, ats_store,
personalization_store), so the stores can delegate transparently when
HR_DB_BACKEND=sqlite.

Design rules
------------
* No business logic — pure persistence.
* All JSON-serialised TEXT columns are unpacked/repacked here.
* Returns plain dicts (not ORM objects) so callers need no SQLAlchemy imports.
* get_session() handles commit / rollback automatically.
"""
from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone
from typing import Optional

logger = logging.getLogger(__name__)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# ═══════════════════════════════════════════════════════════════════════════════
# USER REPOSITORY
# ═══════════════════════════════════════════════════════════════════════════════

def create_user(
    *,
    user_id:       str,
    tenant_id:     str,
    email:         str,
    username:      str,
    password_hash: str,
    role:          str = "recruiter",
    created_at:    str = "",
) -> dict:
    """Insert a new user row.  Returns the public dict (no hash)."""
    from src.pipeline.hr.db import get_session            # noqa: PLC0415
    from src.pipeline.hr.db_models import User, Tenant    # noqa: PLC0415

    now = created_at or _now_iso()
    with get_session() as s:
        # Guard: check email uniqueness
        existing = s.query(User).filter(User.email == email.lower().strip()).first()
        if existing:
            raise ValueError(f"Bu e-posta zaten kayıtlı: {email}")

        # Auto-create tenant stub if it doesn't exist (matches auth_store behaviour)
        if not s.get(Tenant, tenant_id):
            from src.pipeline.hr.db import _next_reset_date, _current_period_start  # noqa: PLC0415
            s.add(Tenant(
                tenant_id            = tenant_id,
                company_name         = tenant_id,
                plan                 = "professional",
                monthly_quota        = 500_000,
                used_tokens          = 0,
                quota_reset_date     = _next_reset_date(),
                created_at           = now,
                billing_period_start = _current_period_start(),
            ))
            s.flush()

        row = User(
            user_id       = user_id,
            tenant_id     = tenant_id,
            email         = email.lower().strip(),
            username      = username.strip(),
            password_hash = password_hash,
            role          = role,
            created_at    = now,
            last_login    = None,
        )
        s.add(row)

    return {
        "user_id":    user_id,
        "tenant_id":  tenant_id,
        "email":      email.lower().strip(),
        "username":   username.strip(),
        "role":       role,
        "created_at": now,
        "last_login": None,
    }


def get_user_by_id(user_id: str) -> Optional[dict]:
    from src.pipeline.hr.db import get_session         # noqa: PLC0415
    from src.pipeline.hr.db_models import User         # noqa: PLC0415
    with get_session() as s:
        row = s.get(User, user_id)
        return row.to_public_dict() if row else None


def get_user_by_email(email: str) -> Optional[dict]:
    from src.pipeline.hr.db import get_session         # noqa: PLC0415
    from src.pipeline.hr.db_models import User         # noqa: PLC0415
    with get_session() as s:
        row = s.query(User).filter(User.email == email.lower().strip()).first()
        return row.to_public_dict() if row else None


def get_user_with_hash(email: str) -> Optional[dict]:
    """Return full record including password_hash (for authentication only)."""
    from src.pipeline.hr.db import get_session         # noqa: PLC0415
    from src.pipeline.hr.db_models import User         # noqa: PLC0415
    with get_session() as s:
        row = s.query(User).filter(User.email == email.lower().strip()).first()
        if not row:
            return None
        return {
            "user_id":       row.user_id,
            "tenant_id":     row.tenant_id,
            "email":         row.email,
            "username":      row.username,
            "password_hash": row.password_hash,
            "role":          row.role,
            "created_at":    row.created_at,
            "last_login":    row.last_login,
        }


def update_last_login(user_id: str, ts: str) -> None:
    from src.pipeline.hr.db import get_session         # noqa: PLC0415
    from src.pipeline.hr.db_models import User         # noqa: PLC0415
    with get_session() as s:
        row = s.get(User, user_id)
        if row:
            row.last_login = ts


def update_password_hash(user_id: str, new_hash: str) -> None:
    from src.pipeline.hr.db import get_session         # noqa: PLC0415
    from src.pipeline.hr.db_models import User         # noqa: PLC0415
    with get_session() as s:
        row = s.get(User, user_id)
        if row:
            row.password_hash = new_hash


def list_users_for_tenant(tenant_id: str) -> list[dict]:
    from src.pipeline.hr.db import get_session         # noqa: PLC0415
    from src.pipeline.hr.db_models import User         # noqa: PLC0415
    with get_session() as s:
        rows = s.query(User).filter(User.tenant_id == tenant_id).all()
        return [r.to_public_dict() for r in rows]


def tenant_id_for_user(user_id: str) -> Optional[str]:
    rec = get_user_by_id(user_id)
    return rec["tenant_id"] if rec else None


# ═══════════════════════════════════════════════════════════════════════════════
# TENANT REPOSITORY
# ═══════════════════════════════════════════════════════════════════════════════

_DEFAULT_SCORING_WEIGHTS = {
    "technical": 0.30, "experience": 0.25, "role_fit": 0.20,
    "project": 0.15, "communication": 0.05, "github": 0.05,
}


def _tenant_row_to_account(row, n8n_row=None) -> dict:
    """Convert a Tenant ORM row to the dict shape TenantAccount expects."""
    from src.pipeline.hr.db import _next_reset_date, _current_period_start  # noqa: PLC0415
    n8n = {}
    if n8n_row:
        n8n = {
            "enabled":                  n8n_row.enabled,
            "candidate_intake_webhook": n8n_row.candidate_intake_webhook,
            "email_workflow_webhook":   n8n_row.email_workflow_webhook,
            "webhook_secret":           n8n_row.webhook_secret,
            "mode":                     n8n_row.mode,
        }
    else:
        n8n = {
            "enabled": False, "candidate_intake_webhook": "",
            "email_workflow_webhook": "", "webhook_secret": "", "mode": "shared",
        }
    return {
        "tenant_id":            row.tenant_id,
        "company_name":         row.company_name,
        "plan":                 row.plan,
        "monthly_quota":        row.monthly_quota,
        "used_tokens":          row.used_tokens,
        "quota_reset_date":     row.quota_reset_date,
        "created_at":           row.created_at,
        "billing_period_start": row.billing_period_start,
        "seats_used":           row.seats_used,
        "cv_analyses_month":    row.cv_analyses_month,
        "cv_analyses_today":    row.cv_analyses_today,
        "last_cv_date":         row.last_cv_date,
        "extra_credits":        row.extra_credits,
        "daily_usage":          json.loads(row.daily_usage_json or "[]"),
        "quota_events":         json.loads(row.quota_events_json or "[]"),
        "n8n_config":           n8n,
    }


def load_tenant_dict(tenant_id: str, company_name: str = "") -> Optional[dict]:
    """Return tenant as plain dict, or None if not found."""
    from src.pipeline.hr.db import get_session          # noqa: PLC0415
    from src.pipeline.hr.db_models import Tenant, N8nConfig  # noqa: PLC0415
    with get_session() as s:
        row = s.get(Tenant, tenant_id)
        if not row:
            return None
        n8n_row = s.get(N8nConfig, tenant_id)
        return _tenant_row_to_account(row, n8n_row)


def create_tenant(tenant_id: str, company_name: str = "", plan: str = "professional") -> dict:
    """Insert a new tenant + blank n8n_config row.  Returns tenant dict."""
    from src.pipeline.hr.db import get_session, _next_reset_date, _current_period_start  # noqa: PLC0415
    from src.pipeline.hr.db_models import Tenant, N8nConfig  # noqa: PLC0415
    from src.pipeline.hr.tenant_store import SAAS_PLANS  # noqa: PLC0415

    quota = (SAAS_PLANS.get(plan) or SAAS_PLANS["professional"])["monthly_quota"] or 500_000
    now   = _now_iso()
    with get_session() as s:
        if s.get(Tenant, tenant_id):
            return load_tenant_dict(tenant_id) or {}
        row = Tenant(
            tenant_id            = tenant_id,
            company_name         = company_name or tenant_id,
            plan                 = plan,
            monthly_quota        = quota,
            used_tokens          = 0,
            quota_reset_date     = _next_reset_date(),
            created_at           = now,
            billing_period_start = _current_period_start(),
            daily_usage_json     = "[]",
            quota_events_json    = json.dumps([{
                "type": "plan_change", "amount": quota,
                "timestamp": now,
                "note": f"Initial plan: {plan} ({quota:,} tokens/month)",
            }]),
        )
        s.add(row)
        s.flush()
        s.add(N8nConfig(
            tenant_id                = tenant_id,
            enabled                  = False,
            candidate_intake_webhook = "",
            email_workflow_webhook   = "",
            webhook_secret           = "",
            mode                     = "shared",
        ))
    return load_tenant_dict(tenant_id) or {}


def save_tenant_dict(data: dict) -> None:
    """Persist a tenant dict (full overwrite of mutable fields)."""
    from src.pipeline.hr.db import get_session            # noqa: PLC0415
    from src.pipeline.hr.db_models import Tenant, N8nConfig  # noqa: PLC0415
    tid = data["tenant_id"]
    with get_session() as s:
        row = s.get(Tenant, tid)
        if not row:
            return
        row.company_name         = data.get("company_name", row.company_name)
        row.plan                 = data.get("plan", row.plan)
        row.monthly_quota        = data.get("monthly_quota", row.monthly_quota)
        row.used_tokens          = data.get("used_tokens", row.used_tokens)
        row.quota_reset_date     = data.get("quota_reset_date", row.quota_reset_date)
        row.billing_period_start = data.get("billing_period_start", row.billing_period_start)
        row.seats_used           = data.get("seats_used", row.seats_used)
        row.cv_analyses_month    = data.get("cv_analyses_month", row.cv_analyses_month)
        row.cv_analyses_today    = data.get("cv_analyses_today", row.cv_analyses_today)
        row.last_cv_date         = data.get("last_cv_date", row.last_cv_date)
        row.extra_credits        = data.get("extra_credits", row.extra_credits)
        row.daily_usage_json     = json.dumps(data.get("daily_usage", [])[-30:])
        row.quota_events_json    = json.dumps(data.get("quota_events", [])[-100:])

        n8n = data.get("n8n_config", {})
        if n8n:
            n8n_row = s.get(N8nConfig, tid)
            if n8n_row:
                n8n_row.enabled                  = bool(n8n.get("enabled", False))
                n8n_row.candidate_intake_webhook = n8n.get("candidate_intake_webhook", "")
                n8n_row.email_workflow_webhook   = n8n.get("email_workflow_webhook", "")
                n8n_row.webhook_secret           = n8n.get("webhook_secret", "")
                n8n_row.mode                     = n8n.get("mode", "shared")


def deduct_tokens_db(
    tenant_id:      str,
    amount:         int,
    note:           str  = "",
    is_cv_analysis: bool = False,
    user_id:        str  = "",
) -> None:
    """Deduct tokens from tenant quota and append a usage_event row."""
    from datetime import date                             # noqa: PLC0415
    from src.pipeline.hr.db import get_session            # noqa: PLC0415
    from src.pipeline.hr.db_models import Tenant, UsageEvent  # noqa: PLC0415
    if amount <= 0:
        return
    with get_session() as s:
        row = s.get(Tenant, tenant_id)
        if not row:
            return
        row.used_tokens = min(row.used_tokens + amount, row.monthly_quota + row.extra_credits)

        today = date.today().isoformat()
        usage = json.loads(row.daily_usage_json or "[]")
        if usage and usage[-1]["date"] == today:
            usage[-1]["tokens"] += amount
        else:
            usage.append({"date": today, "tokens": amount})
        row.daily_usage_json = json.dumps(usage[-30:])

        if is_cv_analysis:
            if row.last_cv_date != today:
                row.cv_analyses_today = 0
                row.last_cv_date      = today
            row.cv_analyses_month += 1
            row.cv_analyses_today += 1

        events = json.loads(row.quota_events_json or "[]")
        events.append({"type": "usage", "amount": amount, "timestamp": _now_iso(), "note": note})
        row.quota_events_json = json.dumps(events[-100:])

        s.add(UsageEvent(
            event_id    = str(uuid.uuid4()),
            tenant_id   = tenant_id,
            user_id     = user_id,
            event_type  = "cv_analysis" if is_cv_analysis else "usage",
            tokens_used = amount,
            note        = note,
            created_at  = _now_iso(),
        ))


# ═══════════════════════════════════════════════════════════════════════════════
# CANDIDATE REPOSITORY
# ═══════════════════════════════════════════════════════════════════════════════

def _candidate_to_dict(c, score_row=None) -> dict:
    scores = {}
    if score_row:
        scores = {
            "technical_score":     score_row.technical_score,
            "experience_score":    score_row.experience_score,
            "role_fit_score":      score_row.role_fit_score,
            "communication_score": score_row.communication_score,
            "project_score":       score_row.project_score,
            "github_score":        score_row.github_score,
            "final_score":         score_row.final_score,
        }
    else:
        scores = {
            "technical_score": 0.0, "experience_score": 0.0, "role_fit_score": 0.0,
            "communication_score": 0.0, "project_score": 0.0, "github_score": 0.0,
            "final_score": 0.0,
        }
    return {
        "candidate_id":         c.candidate_id,
        "tenant_id":            c.tenant_id,
        "recruiter_id":         c.recruiter_id,
        "session_id":           c.session_id,
        "name":                 c.name,
        "email":                c.email,
        "github_url":           c.github_url,
        "uploaded_cv_filename": c.uploaded_cv_filename,
        "stage":                c.stage,
        "scores":               scores,
        "decision":             c.decision,
        "scoring_reasoning":    c.scoring_reasoning,
        "missing_information":  json.loads(c.missing_information or "[]"),
        "supervisor_status":    c.supervisor_status,
        "supervisor_issues":    json.loads(c.supervisor_issues or "[]"),
        "email_status":         c.email_status,
        "created_at":           c.created_at,
        "updated_at":           c.updated_at,
    }


def create_candidate(
    *,
    candidate_id: str,
    recruiter_id: str,
    session_id:   str,
    tenant_id:    str,
    name:         str = "",
    email:        str = "",
    github_url:   str = "",
    filename:     str = "",
) -> dict:
    from src.pipeline.hr.db import get_session               # noqa: PLC0415
    from src.pipeline.hr.db_models import Candidate, CandidateScore, Tenant  # noqa: PLC0415
    from src.pipeline.hr.db import _next_reset_date, _current_period_start   # noqa: PLC0415
    now = _now_iso()
    with get_session() as s:
        if not s.get(Tenant, tenant_id):
            s.add(Tenant(
                tenant_id        = tenant_id, company_name = tenant_id,
                plan             = "professional", monthly_quota = 500_000,
                used_tokens      = 0, quota_reset_date = _next_reset_date(),
                created_at       = now, billing_period_start = _current_period_start(),
            ))
            s.flush()
        s.add(Candidate(
            candidate_id         = candidate_id,
            tenant_id            = tenant_id,
            recruiter_id         = recruiter_id,
            session_id           = session_id,
            name                 = name,
            email                = email,
            github_url           = github_url,
            uploaded_cv_filename = filename,
            stage                = "applied",
            decision             = "",
            scoring_reasoning    = "",
            missing_information  = "[]",
            supervisor_status    = "pending",
            supervisor_issues    = "[]",
            email_status         = "not_sent",
            created_at           = now,
            updated_at           = now,
        ))
        s.flush()
        s.add(CandidateScore(
            candidate_id        = candidate_id,
            technical_score     = 0.0, experience_score = 0.0, role_fit_score = 0.0,
            communication_score = 0.0, project_score   = 0.0, github_score   = 0.0,
            final_score         = 0.0, reasoning_json  = "{}",
        ))
    # Re-fetch to return complete dict
    return get_candidate(candidate_id, tenant_id=tenant_id) or {}


def get_candidate(candidate_id: str, tenant_id: str = "") -> Optional[dict]:
    from src.pipeline.hr.db import get_session               # noqa: PLC0415
    from src.pipeline.hr.db_models import Candidate, CandidateScore  # noqa: PLC0415
    with get_session() as s:
        c = s.get(Candidate, candidate_id)
        if not c:
            return None
        if tenant_id and c.tenant_id != tenant_id:
            return None   # cross-tenant access blocked
        sc = s.get(CandidateScore, candidate_id)
        return _candidate_to_dict(c, sc)


def get_candidate_by_session(session_id: str, tenant_id: str = "") -> Optional[dict]:
    from src.pipeline.hr.db import get_session               # noqa: PLC0415
    from src.pipeline.hr.db_models import Candidate, CandidateScore  # noqa: PLC0415
    with get_session() as s:
        q = s.query(Candidate).filter(Candidate.session_id == session_id)
        if tenant_id:
            q = q.filter(Candidate.tenant_id == tenant_id)
        c = q.order_by(Candidate.created_at.desc()).first()
        if not c:
            return None
        sc = s.get(CandidateScore, c.candidate_id)
        return _candidate_to_dict(c, sc)


def update_candidate(candidate_id: str, tenant_id: str = "", **fields) -> Optional[dict]:
    from src.pipeline.hr.db import get_session               # noqa: PLC0415
    from src.pipeline.hr.db_models import Candidate, CandidateScore  # noqa: PLC0415
    with get_session() as s:
        c = s.get(Candidate, candidate_id)
        if not c:
            return None
        if tenant_id and c.tenant_id != tenant_id:
            return None

        scores = fields.pop("scores", None)
        if scores:
            sc = s.get(CandidateScore, candidate_id)
            if sc:
                for k, v in scores.items():
                    if hasattr(sc, k):
                        setattr(sc, k, v)

        for k, v in fields.items():
            if k == "missing_information":
                c.missing_information = json.dumps(v if isinstance(v, list) else [])
            elif k == "supervisor_issues":
                c.supervisor_issues = json.dumps(v if isinstance(v, list) else [])
            elif hasattr(c, k):
                setattr(c, k, v)
        c.updated_at = _now_iso()

    return get_candidate(candidate_id, tenant_id=tenant_id)


def list_candidates(
    tenant_id:    str = "demo-company",
    recruiter_id: str = "",
    limit:        int = 100,
) -> list[dict]:
    from src.pipeline.hr.db import get_session               # noqa: PLC0415
    from src.pipeline.hr.db_models import Candidate, CandidateScore  # noqa: PLC0415
    with get_session() as s:
        q = s.query(Candidate).filter(Candidate.tenant_id == tenant_id)
        if recruiter_id:
            q = q.filter(Candidate.recruiter_id == recruiter_id)
        rows = q.order_by(Candidate.created_at.desc()).limit(limit).all()
        result = []
        for c in rows:
            sc = s.get(CandidateScore, c.candidate_id)
            result.append(_candidate_to_dict(c, sc))
        return result


def delete_candidate(candidate_id: str, tenant_id: str = "") -> bool:
    from src.pipeline.hr.db import get_session               # noqa: PLC0415
    from src.pipeline.hr.db_models import Candidate          # noqa: PLC0415
    with get_session() as s:
        c = s.get(Candidate, candidate_id)
        if not c:
            return False
        if tenant_id and c.tenant_id != tenant_id:
            return False
        s.delete(c)
    return True


# ═══════════════════════════════════════════════════════════════════════════════
# PERSONALIZATION REPOSITORY
# ═══════════════════════════════════════════════════════════════════════════════

def load_company_profile(tenant_id: str) -> Optional[dict]:
    from src.pipeline.hr.db import get_session               # noqa: PLC0415
    from src.pipeline.hr.db_models import CompanyProfile     # noqa: PLC0415
    with get_session() as s:
        row = s.get(CompanyProfile, tenant_id)
        if not row:
            return None
        return {
            "tenant_id":            tenant_id,
            "hiring_criteria":      json.loads(row.hiring_criteria_json or "[]"),
            "preferred_email_tone": row.preferred_email_tone,
            "remote_work_policy":   row.remote_work_policy,
            "interview_process":    row.interview_process,
            "scoring_weights":      json.loads(row.scoring_weights_json or "{}"),
            "updated_at":           row.updated_at,
        }


def save_company_profile(tenant_id: str, data: dict) -> dict:
    from src.pipeline.hr.db import get_session               # noqa: PLC0415
    from src.pipeline.hr.db_models import CompanyProfile, Tenant  # noqa: PLC0415
    from src.pipeline.hr.db import _next_reset_date, _current_period_start  # noqa: PLC0415
    now = _now_iso()
    with get_session() as s:
        if not s.get(Tenant, tenant_id):
            s.add(Tenant(
                tenant_id        = tenant_id, company_name = tenant_id,
                plan             = "professional", monthly_quota = 500_000,
                used_tokens      = 0, quota_reset_date = _next_reset_date(),
                created_at       = now, billing_period_start = _current_period_start(),
            ))
            s.flush()
        row = s.get(CompanyProfile, tenant_id)
        if row:
            if "hiring_criteria" in data:
                row.hiring_criteria_json = json.dumps(data["hiring_criteria"])
            if "preferred_email_tone" in data:
                row.preferred_email_tone = data["preferred_email_tone"]
            if "remote_work_policy" in data:
                row.remote_work_policy = data["remote_work_policy"]
            if "interview_process" in data:
                row.interview_process = data["interview_process"]
            if "scoring_weights" in data:
                existing = json.loads(row.scoring_weights_json or "{}")
                row.scoring_weights_json = json.dumps({**_DEFAULT_SCORING_WEIGHTS, **existing, **data["scoring_weights"]})
            row.updated_at = now
        else:
            s.add(CompanyProfile(
                tenant_id            = tenant_id,
                hiring_criteria_json = json.dumps(data.get("hiring_criteria", [])),
                preferred_email_tone = data.get("preferred_email_tone", "professional"),
                remote_work_policy   = data.get("remote_work_policy", "hybrid"),
                interview_process    = data.get("interview_process", ""),
                scoring_weights_json = json.dumps({**_DEFAULT_SCORING_WEIGHTS, **data.get("scoring_weights", {})}),
                updated_at           = now,
            ))
    return load_company_profile(tenant_id) or {}


def load_recruiter_prefs(user_id: str) -> Optional[dict]:
    from src.pipeline.hr.db import get_session               # noqa: PLC0415
    from src.pipeline.hr.db_models import RecruiterProfile   # noqa: PLC0415
    with get_session() as s:
        row = s.get(RecruiterProfile, user_id)
        if not row:
            return None
        return {
            "user_id":                  user_id,
            "preferred_language":       row.preferred_language,
            "preferred_response_style": row.preferred_response_style,
            "email_signature":          row.email_signature,
            "favorite_role_focus":      row.favorite_role_focus,
            "updated_at":               row.updated_at,
        }


def save_recruiter_prefs(user_id: str, data: dict) -> dict:
    from src.pipeline.hr.db import get_session               # noqa: PLC0415
    from src.pipeline.hr.db_models import RecruiterProfile   # noqa: PLC0415
    now = _now_iso()
    with get_session() as s:
        row = s.get(RecruiterProfile, user_id)
        if row:
            for k in ("preferred_language", "preferred_response_style",
                      "email_signature", "favorite_role_focus"):
                if k in data:
                    setattr(row, k, data[k])
            row.updated_at = now
        else:
            s.add(RecruiterProfile(
                user_id                  = user_id,
                preferred_language       = data.get("preferred_language", "tr"),
                preferred_response_style = data.get("preferred_response_style", "detailed"),
                email_signature          = data.get("email_signature", ""),
                favorite_role_focus      = data.get("favorite_role_focus", ""),
                updated_at               = now,
            ))
    return load_recruiter_prefs(user_id) or {}
