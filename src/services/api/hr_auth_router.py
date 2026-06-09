"""services/api/hr_auth_router.py — HR Recruiter Authentication REST API.

Mounted at /api/hr/auth by app.py.

Endpoints:
  GET  /api/hr/auth/config           → { auth_enabled: bool }        (public)
  POST /api/hr/auth/register         → { user, access_token }        (open in demo)
  POST /api/hr/auth/login            → { user, access_token }
  POST /api/hr/auth/logout           → { status }                    (stateless)
  GET  /api/hr/auth/me               → { user, tenant }              (requires token)
  POST /api/hr/auth/change-password  → { status }                    (requires token)

Security notes:
  • Passwords hashed with bcrypt (passlib).
  • JWT signed with HS256; secret from HR_JWT_SECRET env var.
  • When HR_AUTH_ENABLED=false all /auth/* endpoints respond normally but
    the rest of the HR API still accepts the X-Recruiter-ID demo header.
  • tenant_id is NEVER trusted from the request body — always comes from
    the JWT or is supplied by a server-side registration call.
"""
from __future__ import annotations

import logging
import os
import traceback
from typing import Optional

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel

logger = logging.getLogger(__name__)

# Generic message returned for any non-user-input server error.
# Never leaks exception text, passlib internals, or bcrypt details.
_INFRA_ERROR_MSG = (
    "Kayıt işlemi sırasında teknik bir hata oluştu. "
    "Lütfen tekrar deneyin."
)

from src.pipeline.hr.auth_store import (
    auth_enabled,
    authenticate_user,
    change_password,
    create_user,
    create_access_token,
    decode_access_token,
    get_user_by_id,
    _slug,
    _validate_password,
)

hr_auth_router = APIRouter(tags=["hr-auth"])

_PW_TOO_LONG_HINT = "Şifre çok uzun veya geçersiz. Lütfen daha kısa bir şifre deneyin."


def _sanitise_error(detail: str) -> str:
    """
    Convert technical backend error messages to friendly Turkish strings.
    Catches:
      - bcrypt 72-byte overflow
      - passlib internal errors
    """
    low = detail.lower()
    if "72 byte" in low or "too long" in low or "bcrypt" in low:
        return _PW_TOO_LONG_HINT
    return detail


# ── Pydantic models ───────────────────────────────────────────────────────────

class RegisterRequest(BaseModel):
    """
    Registration payload.
    tenant_id is generated server-side from company_name — never supplied by the user.
    """
    email:        str
    username:     str             # full name or display name
    password:     str
    company_name: str             # "Acme Corp" → tenant_id "acme-corp"


class LoginRequest(BaseModel):
    email:    str
    password: str


class ChangePasswordRequest(BaseModel):
    current_password: str
    new_password:     str
    confirm_password: str


# ── Helper: extract JWT from Authorization header ─────────────────────────────

def _require_token(authorization: Optional[str]) -> dict:
    """Decode Bearer JWT; raise 401 on any failure."""
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Authorization: Bearer <token> gerekli.")
    token  = authorization.split(" ", 1)[1].strip()
    claims = decode_access_token(token)
    if not claims:
        raise HTTPException(status_code=401, detail="Token geçersiz veya süresi dolmuş.")
    return claims


# ── Endpoints ─────────────────────────────────────────────────────────────────

@hr_auth_router.get("/config")
async def auth_config():
    """
    Public endpoint — returns whether authentication is enabled.
    The frontend calls this on load to decide whether to show the login screen.
    """
    return {
        "auth_enabled": auth_enabled(),
        "mode":         "jwt" if auth_enabled() else "demo",
    }


@hr_auth_router.post("/register")
async def register(body: RegisterRequest):
    """
    Create a new recruiter account.

    Error handling contract
    -----------------------
    ValueError  → user-input error (wrong email, duplicate, bad password length)
                  → show str(exc) directly — already a user-friendly Turkish string.
    Any other Exception → infrastructure/library error (bcrypt version mismatch,
                  DB connection failure, passlib bug, …)
                  → log the real traceback at ERROR level (visible in docker logs)
                  → return _INFRA_ERROR_MSG — never expose internal details.

    tenant_id is derived server-side from company_name — never sent by the client.
    """
    if not body.company_name.strip():
        raise HTTPException(status_code=400, detail="Şirket adı boş olamaz.")

    # User-input password validation (raises ValueError with friendly message)
    try:
        _validate_password(body.password)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    # Generate tenant_id server-side — user never types a slug
    tenant_id = _slug(body.company_name.strip())

    try:
        user = create_user(
            email        = body.email,
            username     = body.username,
            password     = body.password,
            tenant_id    = tenant_id,
            company_name = body.company_name.strip(),
        )
    except ValueError as exc:
        # Business-logic error: duplicate email, password rules, etc.
        # str(exc) is already a safe Turkish user message.
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        # Infrastructure error: bcrypt.__about__ missing, DB down, passlib bug…
        # Log the full traceback so it appears in `docker logs cognitwin-api`.
        logger.error(
            "AUTH_REGISTER_INFRA_ERROR email=%s tenant=%s: %s\n%s",
            body.email, tenant_id, exc, traceback.format_exc(),
        )
        raise HTTPException(status_code=500, detail=_INFRA_ERROR_MSG) from exc

    token = create_access_token(
        user_id   = user["user_id"],
        tenant_id = user["tenant_id"],
        email     = user["email"],
    )
    return {
        "status":       "ok",
        "user":         user,
        "access_token": token,
        "token_type":   "bearer",
    }


@hr_auth_router.post("/login")
async def login(body: LoginRequest):
    """
    Authenticate a recruiter and return a JWT access token.

    When HR_AUTH_ENABLED=false the endpoint still works so testers can try it,
    but the rest of the HR API does not require the token.
    """
    # Reject over-length passwords before they hit bcrypt
    if len(body.password) > 64:
        raise HTTPException(status_code=401, detail="E-posta veya şifre hatalı.")
    try:
        user = authenticate_user(body.email, body.password)
    except Exception:
        raise HTTPException(status_code=401, detail="E-posta veya şifre hatalı.")
    if not user:
        raise HTTPException(status_code=401, detail="E-posta veya şifre hatalı.")

    token = create_access_token(
        user_id   = user["user_id"],
        tenant_id = user["tenant_id"],
        email     = user["email"],
    )
    return {
        "status":       "ok",
        "user":         user,
        "access_token": token,
        "token_type":   "bearer",
        "expires_in":   int(os.environ.get("HR_JWT_EXPIRE_HOURS", "24")) * 3600,
    }


@hr_auth_router.post("/logout")
async def logout(authorization: Optional[str] = Header(default=None)):
    """
    Stateless logout — the client must discard its JWT.
    Returns 200 regardless of whether a valid token was presented so the
    frontend can call this unconditionally on the logout button.
    """
    return {"status": "ok", "message": "Çıkış başarılı."}


@hr_auth_router.get("/me")
async def me(authorization: Optional[str] = Header(default=None)):
    """
    Return the authenticated recruiter's profile and tenant quota.
    Requires a valid Bearer JWT.
    """
    claims = _require_token(authorization)
    user   = get_user_by_id(claims["sub"])
    if not user:
        raise HTTPException(status_code=404, detail="Kullanıcı bulunamadı.")

    # Attach tenant info so the frontend can bootstrap in one call
    from src.pipeline.hr.tenant_store import load_tenant, tenant_as_dict  # noqa: PLC0415
    tenant = load_tenant(user["tenant_id"])

    return {
        "user":       user,
        "tenant":     tenant_as_dict(tenant),
        "auth_mode":  "jwt",
    }


@hr_auth_router.post("/change-password")
async def change_password_endpoint(
    body:          ChangePasswordRequest,
    authorization: Optional[str] = Header(default=None),
):
    """
    Change the authenticated recruiter's password.
    Requires current password confirmation + a valid Bearer JWT.
    """
    claims = _require_token(authorization)

    if body.new_password != body.confirm_password:
        raise HTTPException(status_code=400, detail="Yeni şifreler eşleşmiyor.")
    try:
        _validate_password(body.new_password)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        ok = change_password(claims["sub"], body.current_password, body.new_password)
    except ValueError as exc:
        # User-input error (e.g. password too short) — safe to show directly
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        # Infrastructure error — log full traceback, return generic message
        logger.error(
            "AUTH_CHANGE_PASSWORD_INFRA_ERROR user=%s: %s\n%s",
            claims.get("sub"), exc, traceback.format_exc(),
        )
        raise HTTPException(status_code=500, detail=_INFRA_ERROR_MSG) from exc

    if not ok:
        raise HTTPException(status_code=401, detail="Mevcut şifre hatalı.")

    return {"status": "ok", "message": "Şifre başarıyla değiştirildi."}
