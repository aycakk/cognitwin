"""pipeline/hr/db.py — SQLAlchemy engine, session factory, and initialisation.

Environment variables
---------------------
HR_DB_BACKEND   "sqlite" | "json"   default "json"
                When "sqlite" all HR stores route through db_repositories.
                When "json"   existing file-based behaviour is unchanged.

HR_DB_URL       SQLAlchemy connection URL
                default: "sqlite:///data/cognitwin_hr.db"
                Use an absolute path in production:
                  sqlite:////app/data/cognitwin_hr.db

Public API
----------
_use_db()       → bool          True when HR_DB_BACKEND == "sqlite"
get_session()   → contextmanager[Session]
init_db()       create tables + optional JSON → SQLite migration
migrate_json_to_db()   one-shot migration of existing JSON files
"""
from __future__ import annotations

import json
import logging
import os
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Generator

from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import Session, sessionmaker

from src.pipeline.hr.db_models import Base

logger = logging.getLogger(__name__)

# ── Configuration ─────────────────────────────────────────────────────────────

_DEFAULT_DB_URL = "sqlite:///data/cognitwin_hr.db"


def _db_url() -> str:
    return os.environ.get("HR_DB_URL", _DEFAULT_DB_URL).strip()


def _use_db() -> bool:
    """True when HR_DB_BACKEND=sqlite."""
    return os.environ.get("HR_DB_BACKEND", "json").lower() == "sqlite"


# ── Engine (lazily created once) ──────────────────────────────────────────────

_engine = None
_SessionLocal = None


def _get_engine():
    global _engine, _SessionLocal
    if _engine is None:
        url = _db_url()
        connect_args = {}
        if url.startswith("sqlite"):
            connect_args["check_same_thread"] = False
            # Ensure the parent directory exists before SQLite creates the file
            db_path = url.replace("sqlite:///", "").replace("sqlite:////", "/")
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)

        _engine = create_engine(
            url,
            connect_args=connect_args,
            echo=False,        # set True for SQL tracing
            pool_pre_ping=True,
        )

        # Enable WAL mode for SQLite — better concurrent read performance
        if url.startswith("sqlite"):
            @event.listens_for(_engine, "connect")
            def _set_wal(dbapi_conn, _record):
                dbapi_conn.execute("PRAGMA journal_mode=WAL")
                dbapi_conn.execute("PRAGMA foreign_keys=ON")

        _SessionLocal = sessionmaker(bind=_engine, autoflush=True, autocommit=False)
        logger.debug("HR_DB_INIT backend=sqlite url=%s", url)
        print(f"DEBUG: HR_DB_INIT backend=sqlite url={url}", flush=True)

    return _engine


@contextmanager
def get_session() -> Generator[Session, None, None]:
    """Context manager that yields a SQLAlchemy Session and handles commit/rollback."""
    engine = _get_engine()
    if _SessionLocal is None:
        raise RuntimeError("DB not initialised — call init_db() first")
    session: Session = _SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


# ── Table creation ────────────────────────────────────────────────────────────

def init_db(migrate: bool = True) -> None:
    """
    Create all tables (no-op if they already exist).
    When migrate=True and JSON files are present, import them into SQLite.
    Called once at application startup from app.py.
    """
    if not _use_db():
        return

    engine = _get_engine()
    Base.metadata.create_all(engine)
    logger.info("HR_DB tables created/verified")

    if migrate:
        try:
            migrate_json_to_db()
        except Exception as exc:
            logger.warning("HR_DB_MIGRATION failed (non-fatal): %s", exc)


# ── JSON → SQLite migration ───────────────────────────────────────────────────

def _now_iso() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()


def migrate_json_to_db() -> dict:
    """
    One-shot migration: read all existing JSON files and insert missing
    records into the SQLite database.  Records that already exist (same PK)
    are skipped — never overwritten — so re-running is safe.

    Returns a summary dict with counts of inserted rows per table.
    """
    if not _use_db():
        return {}

    counts: dict[str, int] = {
        "users": 0, "tenants": 0, "n8n_configs": 0,
        "candidates": 0, "company_profiles": 0,
        "recruiter_profiles": 0,
    }

    # 1. users
    users_file = Path("data/system/users.json")
    if users_file.exists():
        try:
            users_json: dict = json.loads(users_file.read_text(encoding="utf-8"))
            counts["users"] += _migrate_users(users_json)
        except Exception as exc:
            logger.warning("migrate users failed: %s", exc)

    # 2. tenants + n8n_configs
    tenants_dir = Path("data/hr_tenants")
    if tenants_dir.exists():
        for p in tenants_dir.glob("*.json"):
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
                n, m = _migrate_tenant(raw)
                counts["tenants"]    += n
                counts["n8n_configs"] += m
            except Exception as exc:
                logger.warning("migrate tenant %s failed: %s", p.name, exc)

    # 3. candidates
    ats_base = Path("data/hr_ats")
    if ats_base.exists():
        for tenant_dir in ats_base.iterdir():
            if not tenant_dir.is_dir():
                continue
            cfile = tenant_dir / "candidates.json"
            if cfile.exists():
                try:
                    raw = json.loads(cfile.read_text(encoding="utf-8"))
                    counts["candidates"] += _migrate_candidates(raw)
                except Exception as exc:
                    logger.warning("migrate candidates %s failed: %s", cfile, exc)

    # 4. company profiles
    cp_dir = Path("data/system/company_profiles")
    if cp_dir.exists():
        for p in cp_dir.glob("*.json"):
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
                counts["company_profiles"] += _migrate_company_profile(raw)
            except Exception as exc:
                logger.warning("migrate company_profile %s failed: %s", p.name, exc)

    # 5. recruiter prefs
    rp_dir = Path("data/system/recruiter_prefs")
    if rp_dir.exists():
        for p in rp_dir.glob("*.json"):
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
                counts["recruiter_profiles"] += _migrate_recruiter_prefs(raw)
            except Exception as exc:
                logger.warning("migrate recruiter_prefs %s failed: %s", p.name, exc)

    print(
        f"DEBUG: HR_DB_MIGRATION "
        f"users={counts['users']} "
        f"tenants={counts['tenants']} "
        f"n8n_configs={counts['n8n_configs']} "
        f"candidates={counts['candidates']} "
        f"company_profiles={counts['company_profiles']} "
        f"recruiter_profiles={counts['recruiter_profiles']}",
        flush=True,
    )
    logger.info("HR_DB_MIGRATION complete: %s", counts)
    return counts


# ── Per-table migration helpers ───────────────────────────────────────────────

def _migrate_users(users_json: dict) -> int:
    from src.pipeline.hr.db_models import User, Tenant  # noqa: PLC0415
    inserted = 0
    with get_session() as s:
        for uid, u in users_json.items():
            if s.get(User, uid):
                continue
            # Ensure parent tenant row exists before inserting FK child
            tenant_id = u.get("tenant_id", "demo-company")
            if not s.get(Tenant, tenant_id):
                s.add(Tenant(
                    tenant_id        = tenant_id,
                    company_name     = tenant_id,
                    plan             = "professional",
                    monthly_quota    = 500_000,
                    used_tokens      = 0,
                    quota_reset_date = _next_reset_date(),
                    created_at       = _now_iso(),
                    billing_period_start = _current_period_start(),
                ))
                s.flush()
            s.add(User(
                user_id       = uid,
                tenant_id     = tenant_id,
                email         = u.get("email", ""),
                username      = u.get("username", ""),
                password_hash = u.get("password_hash", ""),
                role          = u.get("role", "recruiter"),
                created_at    = u.get("created_at", _now_iso()),
                last_login    = u.get("last_login"),
            ))
            inserted += 1
    return inserted


def _migrate_tenant(raw: dict) -> tuple[int, int]:
    from src.pipeline.hr.db_models import Tenant, N8nConfig  # noqa: PLC0415
    tid = raw.get("tenant_id", "")
    if not tid:
        return 0, 0
    t_inserted = n_inserted = 0
    with get_session() as s:
        if not s.get(Tenant, tid):
            n8n = raw.get("n8n_config", {})
            s.add(Tenant(
                tenant_id            = tid,
                company_name         = raw.get("company_name", ""),
                plan                 = raw.get("plan", "professional"),
                monthly_quota        = raw.get("monthly_quota", 500_000),
                used_tokens          = raw.get("used_tokens", 0),
                quota_reset_date     = raw.get("quota_reset_date", _next_reset_date()),
                created_at           = raw.get("created_at", _now_iso()),
                billing_period_start = raw.get("billing_period_start", _current_period_start()),
                seats_used           = raw.get("seats_used", 1),
                cv_analyses_month    = raw.get("cv_analyses_month", 0),
                cv_analyses_today    = raw.get("cv_analyses_today", 0),
                last_cv_date         = raw.get("last_cv_date", ""),
                extra_credits        = raw.get("extra_credits", 0),
                daily_usage_json     = json.dumps(raw.get("daily_usage", [])),
                quota_events_json    = json.dumps(raw.get("quota_events", [])[-100:]),
            ))
            t_inserted = 1
            s.flush()

            if not s.get(N8nConfig, tid):
                s.add(N8nConfig(
                    tenant_id                = tid,
                    enabled                  = bool(n8n.get("enabled", False)),
                    candidate_intake_webhook = n8n.get("candidate_intake_webhook", ""),
                    email_workflow_webhook   = n8n.get("email_workflow_webhook", ""),
                    webhook_secret           = n8n.get("webhook_secret", ""),
                    mode                     = n8n.get("mode", "shared"),
                ))
                n_inserted = 1
    return t_inserted, n_inserted


def _migrate_candidates(raw: dict) -> int:
    from src.pipeline.hr.db_models import Candidate, CandidateScore, Tenant  # noqa: PLC0415
    inserted = 0
    with get_session() as s:
        for cid, c in raw.items():
            if s.get(Candidate, cid):
                continue
            tid = c.get("tenant_id", "demo-company")
            if not s.get(Tenant, tid):
                s.add(Tenant(
                    tenant_id        = tid,
                    company_name     = tid,
                    plan             = "professional",
                    monthly_quota    = 500_000,
                    used_tokens      = 0,
                    quota_reset_date = _next_reset_date(),
                    created_at       = _now_iso(),
                    billing_period_start = _current_period_start(),
                ))
                s.flush()
            scores = c.get("scores", {})
            s.add(Candidate(
                candidate_id         = cid,
                tenant_id            = tid,
                recruiter_id         = c.get("recruiter_id", ""),
                session_id           = c.get("session_id", ""),
                name                 = c.get("name", ""),
                email                = c.get("email", ""),
                github_url           = c.get("github_url", ""),
                uploaded_cv_filename = c.get("uploaded_cv_filename", ""),
                stage                = c.get("stage", "applied"),
                decision             = c.get("decision", ""),
                scoring_reasoning    = c.get("scoring_reasoning", ""),
                missing_information  = json.dumps(c.get("missing_information", [])),
                supervisor_status    = c.get("supervisor_status", "pending"),
                supervisor_issues    = json.dumps(c.get("supervisor_issues", [])),
                email_status         = c.get("email_status", "not_sent"),
                created_at           = c.get("created_at", _now_iso()),
                updated_at           = c.get("updated_at", _now_iso()),
            ))
            s.flush()
            s.add(CandidateScore(
                candidate_id        = cid,
                technical_score     = scores.get("technical_score", 0.0),
                experience_score    = scores.get("experience_score", 0.0),
                role_fit_score      = scores.get("role_fit_score", 0.0),
                communication_score = scores.get("communication_score", 0.0),
                project_score       = scores.get("project_score", 0.0),
                github_score        = scores.get("github_score", 0.0),
                final_score         = scores.get("final_score", 0.0),
                reasoning_json      = "{}",
            ))
            inserted += 1
    return inserted


def _migrate_company_profile(raw: dict) -> int:
    from src.pipeline.hr.db_models import CompanyProfile, Tenant  # noqa: PLC0415
    tid = raw.get("tenant_id", "")
    if not tid:
        return 0
    with get_session() as s:
        if s.get(CompanyProfile, tid):
            return 0
        if not s.get(Tenant, tid):
            s.add(Tenant(
                tenant_id        = tid,
                company_name     = raw.get("company_name", tid),
                plan             = "professional",
                monthly_quota    = 500_000,
                used_tokens      = 0,
                quota_reset_date = _next_reset_date(),
                created_at       = _now_iso(),
                billing_period_start = _current_period_start(),
            ))
            s.flush()
        s.add(CompanyProfile(
            tenant_id            = tid,
            hiring_criteria_json = json.dumps(raw.get("hiring_criteria", [])),
            preferred_email_tone = raw.get("preferred_email_tone", "professional"),
            remote_work_policy   = raw.get("remote_work_policy", "hybrid"),
            interview_process    = raw.get("interview_process", ""),
            scoring_weights_json = json.dumps(raw.get("scoring_weights", {})),
            updated_at           = raw.get("updated_at", _now_iso()),
        ))
    return 1


def _migrate_recruiter_prefs(raw: dict) -> int:
    from src.pipeline.hr.db_models import RecruiterProfile, User  # noqa: PLC0415
    uid = raw.get("user_id", "")
    if not uid:
        return 0
    with get_session() as s:
        if s.get(RecruiterProfile, uid):
            return 0
        # Only insert if the user already exists; skip orphaned prefs files
        if not s.get(User, uid):
            return 0
        s.add(RecruiterProfile(
            user_id                  = uid,
            preferred_language       = raw.get("preferred_language", "tr"),
            preferred_response_style = raw.get("preferred_response_style", "detailed"),
            email_signature          = raw.get("email_signature", ""),
            favorite_role_focus      = raw.get("favorite_role_focus", ""),
            updated_at               = raw.get("updated_at", _now_iso()),
        ))
    return 1


# ── Date helpers (duplicated to avoid circular imports) ───────────────────────

def _next_reset_date() -> str:
    from datetime import date
    today = date.today()
    year, month = (today.year + 1, 1) if today.month == 12 else (today.year, today.month + 1)
    return date(year, month, 1).isoformat()


def _current_period_start() -> str:
    from datetime import date
    today = date.today()
    return date(today.year, today.month, 1).isoformat()
