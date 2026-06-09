"""pipeline/hr/auth_store.py — Recruiter authentication and JWT management.

Persistence:
  data/system/users.json   — recruiter accounts keyed by user_id

When HR_AUTH_ENABLED=false (default) the module is importable but
auth_enabled() returns False, allowing full demo-mode fallback.

User record schema:
  user_id       str  (UUID)
  tenant_id     str  (company slug, e.g. "acme-corp")
  email         str  (lowercase, unique)
  username      str
  password_hash str  (bcrypt)
  role          str  always "recruiter"
  created_at    str  ISO 8601 UTC
  last_login    str | None
"""
from __future__ import annotations

import json
import logging
import os
import threading
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import jwt
from passlib.context import CryptContext

logger = logging.getLogger(__name__)


def _use_db() -> bool:
    """True when HR_DB_BACKEND=sqlite."""
    return os.environ.get("HR_DB_BACKEND", "json").lower() == "sqlite"

# ── Config ────────────────────────────────────────────────────────────────────

_JWT_SECRET     = os.environ.get("HR_JWT_SECRET", "cognitwin-hr-dev-secret-change-in-prod")
_JWT_ALGORITHM  = "HS256"
_JWT_EXPIRE_H   = int(os.environ.get("HR_JWT_EXPIRE_HOURS", "24"))

_DATA_DIR   = Path("data/system")
_USERS_FILE = _DATA_DIR / "users.json"
_lock       = threading.Lock()

_pwd_ctx = CryptContext(schemes=["bcrypt"], deprecated="auto")


# ── Helpers ───────────────────────────────────────────────────────────────────

def auth_enabled() -> bool:
    return os.environ.get("HR_AUTH_ENABLED", "false").lower() == "true"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _ensure_dir() -> None:
    _DATA_DIR.mkdir(parents=True, exist_ok=True)


def _load_users() -> dict[str, dict]:
    _ensure_dir()
    if not _USERS_FILE.exists():
        return {}
    try:
        return json.loads(_USERS_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_users(users: dict[str, dict]) -> None:
    _ensure_dir()
    _USERS_FILE.write_text(
        json.dumps(users, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def _public(record: dict) -> dict:
    """Return user record without password_hash."""
    return {k: v for k, v in record.items() if k != "password_hash"}


# ── User CRUD ─────────────────────────────────────────────────────────────────

def _slug(text: str) -> str:
    """Convert a display name to a safe tenant_id slug. e.g. 'Acme Corp' → 'acme-corp'."""
    import re  # noqa: PLC0415
    s = text.lower().strip()
    s = re.sub(r"[^\w\s-]", "", s)      # drop punctuation except hyphen
    s = re.sub(r"[\s_]+", "-", s)       # spaces/underscores → hyphen
    s = re.sub(r"-{2,}", "-", s)        # collapse multiple hyphens
    s = s.strip("-")
    return s[:64] or "company"


def _validate_password(password: str) -> None:
    """Raise ValueError with a user-friendly message for invalid passwords."""
    if len(password) < 6:
        raise ValueError("Şifre en az 6 karakter olmalıdır.")
    if len(password) > 64:
        raise ValueError("Şifre en fazla 64 karakter olabilir. Lütfen daha kısa bir şifre deneyin.")


def create_user(
    email: str,
    username: str,
    password: str,
    tenant_id: str,
    company_name: str = "",
) -> dict:
    """
    Create a new recruiter.  Returns the public record (no hash).
    Raises ValueError if email is already registered or password invalid.
    """
    _validate_password(password)

    # Let bcrypt/passlib exceptions propagate as-is so the router can log
    # the real traceback and return a generic infrastructure-error message,
    # rather than masking the root cause behind a misleading user-facing string.
    password_hash = _pwd_ctx.hash(password)
    user_id       = str(uuid.uuid4())
    now           = _now_iso()

    if _use_db():
        from src.pipeline.hr.db_repositories import create_user as _db_create  # noqa: PLC0415
        result = _db_create(
            user_id=user_id, tenant_id=tenant_id.strip(),
            email=email, username=username,
            password_hash=password_hash, created_at=now,
        )
        logger.info("AUTH_USER_CREATED(db) user_id=%s tenant_id=%s", user_id, tenant_id)
        _ensure_tenant(tenant_id, company_name or tenant_id)
        return result

    with _lock:
        users = _load_users()
        for u in users.values():
            if u["email"].lower() == email.lower().strip():
                raise ValueError(f"Bu e-posta zaten kayıtlı: {email}")

        record: dict = {
            "user_id":       user_id,
            "tenant_id":     tenant_id.strip(),
            "email":         email.lower().strip(),
            "username":      username.strip(),
            "password_hash": password_hash,
            "role":          "recruiter",
            "created_at":    now,
            "last_login":    None,
        }
        users[user_id] = record
        _save_users(users)
        logger.info("AUTH_USER_CREATED user_id=%s tenant_id=%s email=%s", user_id, tenant_id, email)

    _ensure_tenant(tenant_id, company_name or tenant_id)
    return _public(record)


def authenticate_user(email: str, password: str) -> Optional[dict]:
    """
    Verify credentials.  Returns public user record on success, None on failure.
    Updates last_login timestamp on success.
    """
    if _use_db():
        from src.pipeline.hr.db_repositories import (   # noqa: PLC0415
            get_user_with_hash, update_last_login,
        )
        full = get_user_with_hash(email)
        if not full:
            logger.warning("AUTH_LOGIN_FAIL(db) email=%s reason=not_found", email)
            return None
        if not _pwd_ctx.verify(password, full["password_hash"]):
            logger.warning("AUTH_LOGIN_FAIL(db) email=%s reason=wrong_password", email)
            return None
        now = _now_iso()
        update_last_login(full["user_id"], now)
        logger.info("AUTH_LOGIN_OK(db) user_id=%s", full["user_id"])
        return {k: v for k, v in full.items() if k != "password_hash"}

    with _lock:
        users = _load_users()
        for uid, u in users.items():
            if u["email"].lower() == email.lower().strip():
                if _pwd_ctx.verify(password, u["password_hash"]):
                    u["last_login"] = _now_iso()
                    _save_users(users)
                    logger.info("AUTH_LOGIN_OK user_id=%s", uid)
                    return _public(u)
                else:
                    logger.warning("AUTH_LOGIN_FAIL email=%s reason=wrong_password", email)
                    return None
        logger.warning("AUTH_LOGIN_FAIL email=%s reason=not_found", email)
        return None


def get_user_by_id(user_id: str) -> Optional[dict]:
    """Return public user record by user_id, or None."""
    if _use_db():
        from src.pipeline.hr.db_repositories import get_user_by_id as _db  # noqa: PLC0415
        return _db(user_id)
    return _public(u) if (u := _load_users().get(user_id)) else None


def get_user_by_email(email: str) -> Optional[dict]:
    """Return public user record by email, or None."""
    if _use_db():
        from src.pipeline.hr.db_repositories import get_user_by_email as _db  # noqa: PLC0415
        return _db(email)
    for u in _load_users().values():
        if u["email"].lower() == email.lower().strip():
            return _public(u)
    return None


def change_password(user_id: str, old_password: str, new_password: str) -> bool:
    """
    Verify old password and replace with new hash.
    Returns True on success, False if old password is wrong or user not found.
    """
    _validate_password(new_password)

    if _use_db():
        from src.pipeline.hr.db_repositories import update_password_hash  # noqa: PLC0415
        full = get_user_with_hash_by_id(user_id)
        if not full or not _pwd_ctx.verify(old_password, full["password_hash"]):
            return False
        update_password_hash(user_id, _pwd_ctx.hash(new_password))
        logger.info("AUTH_PASSWORD_CHANGED(db) user_id=%s", user_id)
        return True

    with _lock:
        users = _load_users()
        u = users.get(user_id)
        if not u:
            return False
        if not _pwd_ctx.verify(old_password, u["password_hash"]):
            return False
        u["password_hash"] = _pwd_ctx.hash(new_password)
        _save_users(users)
        logger.info("AUTH_PASSWORD_CHANGED user_id=%s", user_id)
        return True


def get_user_with_hash_by_id(user_id: str) -> Optional[dict]:
    """Return full record with password_hash by user_id (internal use only)."""
    if _use_db():
        from src.pipeline.hr.db import get_session       # noqa: PLC0415
        from src.pipeline.hr.db_models import User       # noqa: PLC0415
        with get_session() as s:
            row = s.get(User, user_id)
            if not row:
                return None
            return {
                "user_id": row.user_id, "tenant_id": row.tenant_id,
                "email": row.email, "username": row.username,
                "password_hash": row.password_hash, "role": row.role,
                "created_at": row.created_at, "last_login": row.last_login,
            }
    users = _load_users()
    return users.get(user_id)


def tenant_id_for_user(user_id: str) -> Optional[str]:
    """Convenience: return tenant_id for a user, or None."""
    if _use_db():
        from src.pipeline.hr.db_repositories import tenant_id_for_user as _db  # noqa: PLC0415
        return _db(user_id)
    u = get_user_by_id(user_id)
    return u["tenant_id"] if u else None


def list_users_for_tenant(tenant_id: str) -> list[dict]:
    """Return all public user records for a tenant."""
    if _use_db():
        from src.pipeline.hr.db_repositories import list_users_for_tenant as _db  # noqa: PLC0415
        return _db(tenant_id)
    return [
        _public(u) for u in _load_users().values()
        if u.get("tenant_id") == tenant_id
    ]


# ── JWT ───────────────────────────────────────────────────────────────────────

def create_access_token(user_id: str, tenant_id: str, email: str) -> str:
    payload = {
        "sub":       user_id,
        "tenant_id": tenant_id,
        "email":     email,
        "role":      "recruiter",
        "exp":       datetime.now(timezone.utc) + timedelta(hours=_JWT_EXPIRE_H),
        "iat":       datetime.now(timezone.utc),
    }
    return jwt.encode(payload, _JWT_SECRET, algorithm=_JWT_ALGORITHM)


def decode_access_token(token: str) -> Optional[dict]:
    """
    Decode and verify a JWT.  Returns claims dict or None on any error.
    """
    try:
        return jwt.decode(token, _JWT_SECRET, algorithms=[_JWT_ALGORITHM])
    except jwt.ExpiredSignatureError:
        logger.debug("AUTH_TOKEN_EXPIRED")
        return None
    except jwt.InvalidTokenError as exc:
        logger.debug("AUTH_TOKEN_INVALID %s", exc)
        return None


# ── Bootstrap helper ──────────────────────────────────────────────────────────

def _ensure_tenant(tenant_id: str, company_name: str) -> None:
    """Create tenant quota record if it does not exist (lazy import avoids cycle)."""
    try:
        from src.pipeline.hr.tenant_store import load_tenant  # noqa: PLC0415
        load_tenant(tenant_id, company_name=company_name)
    except Exception as exc:
        logger.warning("AUTH_ENSURE_TENANT_FAIL tenant=%s err=%s", tenant_id, exc)
