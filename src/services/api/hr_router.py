"""services/api/hr_router.py — HR Agentic Panel REST API.

All chat messages from LibreChat HR (port 3902) hit the standard
/v1/chat/completions endpoint (openai_routes.py → pipeline.py → hr_runner.py).

This router provides the supplementary REST panel API for:
  • Running the HR agent directly (outside LibreChat, e.g. custom tools)
  • Managing recruiter profiles and preferences
  • Browsing audit logs and candidate history
  • Creating/listing job packages
  • Uploading and parsing CV files
  • Checking token budget

All storage is scoped to recruiter_id so records never cross boundaries.
recruiter_id is read from the X-Recruiter-ID request header.
"""
from __future__ import annotations

import io
import re
import traceback
import uuid
from dataclasses import asdict
from typing import List, Optional

from fastapi import APIRouter, File, Form, Header, HTTPException, UploadFile
from pydantic import BaseModel

from src.core.schemas import AgentRole, AgentTask
from src.pipeline.hr.audit_logger import (
    read_audit_tail,
    log_candidate_event,
    log_automation_event,
    read_candidate_events,
    read_automation_events,
    log_evaluation_event,
    log_pipeline_event,
)
from src.pipeline.hr.recruiter_profile_store import (
    load_profile, save_profile, update_preferences,
    update_from_feedback, record_shortlist_feedback, build_profile_summary,
)
from src.pipeline.hr.token_ledger import load_ledger
from src.pipeline.hr_runner import run_hr_pipeline
from src.pipeline.hr.job_package_store import save_package, load_packages, get_package, seed_default_packages
from src.pipeline.hr.hr_schemas import JobPackage

hr_router = APIRouter(tags=["hr"])

_SAFE_ID_RE  = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
_MAX_CV_SIZE = 10 * 1024 * 1024  # 10 MB


def _require_recruiter_id(x_recruiter_id: Optional[str]) -> str:
    if not x_recruiter_id:
        raise HTTPException(status_code=400, detail="X-Recruiter-ID header is required.")
    if not _SAFE_ID_RE.match(x_recruiter_id):
        raise HTTPException(
            status_code=400,
            detail="X-Recruiter-ID must be 1–64 chars: letters, digits, hyphens, or underscores.",
        )
    return x_recruiter_id


def _resolve_auth(
    authorization:  Optional[str] = None,
    x_recruiter_id: Optional[str] = None,
) -> tuple[str, str]:
    """
    Return (recruiter_id, tenant_id) for the current request.

    When HR_AUTH_ENABLED=true:
      • Requires a valid Bearer JWT in the Authorization header.
      • recruiter_id = JWT "sub" (user_id)
      • tenant_id   = JWT "tenant_id" claim  (NEVER trusted from frontend)

    When HR_AUTH_ENABLED=false (default demo mode):
      • Uses X-Recruiter-ID header as recruiter_id.
      • Falls back to "demo-recruiter" so existing tooling keeps working.
      • tenant_id derived from tenant_for_recruiter() → always "demo-company".
    """
    from src.pipeline.hr.auth_store import auth_enabled, decode_access_token  # noqa: PLC0415
    from src.pipeline.hr.tenant_store import tenant_for_recruiter             # noqa: PLC0415

    if auth_enabled():
        if not authorization or not authorization.lower().startswith("bearer "):
            raise HTTPException(
                status_code=401,
                detail="Bu işlem için oturum açmanız gerekiyor. (Authorization: Bearer <token>)",
            )
        token  = authorization.split(" ", 1)[1].strip()
        claims = decode_access_token(token)
        if not claims:
            raise HTTPException(status_code=401, detail="Token geçersiz veya süresi dolmuş.")
        return claims["sub"], claims["tenant_id"]

    # Demo / dev mode — no auth required
    recruiter_id = x_recruiter_id or "demo-recruiter"
    return recruiter_id, tenant_for_recruiter(recruiter_id)


# ── POST /api/hr/agent/run ────────────────────────────────────────────────────

class AgentRunRequest(BaseModel):
    prompt: str
    session_id: Optional[str] = None


@hr_router.post("/agent/run")
async def agent_run(
    body: AgentRunRequest,
    x_recruiter_id: Optional[str] = Header(default=None),
):
    """
    Run the HR agentic pipeline for a recruiter.

    The pipeline performs LLM-based intent classification and routes to:
      • conversational path — direct answer (policy queries, profile, budget)
      • operational path   — LLM evaluation + n8n webhook trigger

    The response includes routing metadata so the caller can see which
    path was taken and which n8n automations were fired.
    """
    recruiter_id = _require_recruiter_id(x_recruiter_id)
    session_id = body.session_id or f"hr-panel-{recruiter_id}-{uuid.uuid4().hex[:8]}"

    task = AgentTask(
        session_id=session_id,
        role=AgentRole.HR_AGENT,
        masked_input=body.prompt,
        metadata={"recruiter_id": recruiter_id},
    )
    response = run_hr_pipeline(task)

    meta = response.metadata or {}

    # Persist candidate evaluation event if the operational path produced one
    structured = meta.get("structured_response", {})
    candidate_name = structured.get("candidate_name", "")
    job_title      = structured.get("job_title", "")
    decision       = structured.get("decision", "")
    score          = float(structured.get("score", 0.0))

    if meta.get("intent_type") == "operational" and candidate_name and decision:
        log_candidate_event(
            recruiter_id,
            candidate_name=candidate_name,
            job_title=job_title,
            decision=decision,
            score=score,
        )

    # Persist automation event if n8n was triggered
    n8n_triggered = meta.get("n8n_triggered", [])
    if n8n_triggered:
        log_automation_event(
            recruiter_id,
            action_type=n8n_triggered[0],
            candidate_name=candidate_name,
            job_title=job_title,
            status="triggered",
        )

    return {
        "session_id":     session_id,
        "recruiter_id":   recruiter_id,
        "answer":         response.draft,
        "status":         response.status.value if hasattr(response.status, "value") else str(response.status),
        # Agentic routing metadata surfaced to the caller
        "routing": {
            "intent_type":   meta.get("intent_type", ""),
            "sub_intent":    meta.get("sub_intent", ""),
            "classifier":    meta.get("classifier", "llm"),
            "n8n_triggered": n8n_triggered,
            "n8n_enabled":   meta.get("n8n_enabled", False),
        },
        "token_remaining": meta.get("token_remaining", 0),
    }


# ── GET /api/hr/token-status ──────────────────────────────────────────────────

@hr_router.get("/token-status")
async def token_status(
    x_recruiter_id: Optional[str] = Header(default=None),
):
    """Return current token budget for the recruiter."""
    recruiter_id = _require_recruiter_id(x_recruiter_id)
    ledger = load_ledger(recruiter_id)
    return {
        "recruiter_id":    recruiter_id,
        "token_budget":    ledger.total_budget,
        "token_used":      ledger.used_budget,
        "token_remaining": ledger.remaining,
    }


# ── GET /api/hr/profile ───────────────────────────────────────────────────────

@hr_router.get("/profile")
async def get_profile(
    authorization:  Optional[str] = Header(default=None),
    x_recruiter_id: Optional[str] = Header(default=None),
):
    """
    Return recruiter identity and SaaS tenant quota.

    Called by the HR UI on page load — ensures token display reflects the
    persisted monthly quota, not ephemeral page state.

    When HR_AUTH_ENABLED=true the JWT is used to identify the recruiter and
    their tenant.  The X-Recruiter-ID header is ignored in that mode.
    """
    from src.pipeline.hr.tenant_store import load_tenant, tenant_as_dict  # noqa: PLC0415
    from src.pipeline.hr.auth_store import get_user_by_id, auth_enabled   # noqa: PLC0415

    recruiter_id, tenant_id = _resolve_auth(authorization, x_recruiter_id)
    print(f"DEBUG: HR_PROFILE_REQUEST recruiter_id={recruiter_id!r} tenant_id={tenant_id!r}", flush=True)

    tenant = load_tenant(tenant_id)
    print(
        f"DEBUG: HR_TOKEN_STATS used={tenant.used_tokens} remaining={tenant.remaining_tokens}",
        flush=True,
    )

    td = tenant_as_dict(tenant)

    # Enrich with real user data when auth is active
    user_info: dict = {"recruiter_id": recruiter_id, "username": recruiter_id}
    if auth_enabled():
        user = get_user_by_id(recruiter_id)
        if user:
            user_info = {
                "recruiter_id": user["user_id"],
                "user_id":      user["user_id"],
                "username":     user["username"],
                "email":        user["email"],
                "role":         user["role"],
                "last_login":   user.get("last_login"),
            }

    return {
        **user_info,
        "tenant": td,
        # Flat "tokens" kept for backward compat with any existing consumers.
        "tokens": {
            "total":     tenant.monthly_quota,
            "used":      tenant.used_tokens,
            "remaining": tenant.remaining_tokens,
        },
    }


# ── POST /api/hr/admin/increase-quota ────────────────────────────────────────

class QuotaIncreaseRequest(BaseModel):
    tenant_id:         str
    additional_tokens: int


@hr_router.post("/admin/increase-quota")
async def admin_increase_quota(
    body: QuotaIncreaseRequest,
    x_recruiter_id: Optional[str] = Header(default=None),
):
    """
    Admin action: increase this month's token quota for a tenant.

    Demo-safe: no auth check beyond the shared API key.
    In production: require admin role / JWT scope check.
    """
    from src.pipeline.hr.tenant_store import increase_quota, tenant_as_dict  # noqa: PLC0415

    if body.additional_tokens <= 0:
        raise HTTPException(status_code=400, detail="additional_tokens must be > 0")

    try:
        tenant = increase_quota(body.tenant_id, body.additional_tokens)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return {
        "status":           "ok",
        "tenant_id":        tenant.tenant_id,
        "additional_tokens": body.additional_tokens,
        "new_monthly_quota": tenant.monthly_quota,
        "remaining_tokens":  tenant.remaining_tokens,
        "tenant":            tenant_as_dict(tenant),
    }


# ── POST /api/hr/profile/change-password ─────────────────────────────────────

class ChangePasswordRequest(BaseModel):
    current_password: str
    new_password:     str
    confirm_password: str


@hr_router.post("/profile/change-password")
async def change_password_profile(
    body:           ChangePasswordRequest,
    authorization:  Optional[str] = Header(default=None),
    x_recruiter_id: Optional[str] = Header(default=None),
):
    """
    Change the recruiter's password.

    When HR_AUTH_ENABLED=true  → requires a valid Bearer JWT; verifies old
                                  password against bcrypt hash in auth_store.
    When HR_AUTH_ENABLED=false → demo mode; validates fields, returns success.
    """
    from src.pipeline.hr.auth_store import auth_enabled, change_password as _change_pw  # noqa: PLC0415

    if body.new_password != body.confirm_password:
        raise HTTPException(status_code=400, detail="Yeni şifreler eşleşmiyor.")
    if len(body.new_password) < 6:
        raise HTTPException(status_code=400, detail="Şifre en az 6 karakter olmalıdır.")

    if auth_enabled():
        recruiter_id, _ = _resolve_auth(authorization, x_recruiter_id)
        try:
            ok = _change_pw(recruiter_id, body.current_password, body.new_password)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not ok:
            raise HTTPException(status_code=401, detail="Mevcut şifre hatalı.")
        return {"status": "ok", "message": "Şifre başarıyla değiştirildi."}

    # Demo mode — simulate success
    recruiter_id = x_recruiter_id or "demo-recruiter"
    return {
        "status":       "ok",
        "message":      "[DEMO] Şifre değişikliği simüle edildi.",
        "recruiter_id": recruiter_id,
    }


# ── GET /api/hr/dashboard/me ──────────────────────────────────────────────────

@hr_router.get("/dashboard/me")
async def dashboard_me(
    authorization:  Optional[str] = Header(default=None),
    x_recruiter_id: Optional[str] = Header(default=None),
):
    """Return token usage summary and recent activity for the caller."""
    recruiter_id, _ = _resolve_auth(authorization, x_recruiter_id)
    ledger = load_ledger(recruiter_id)
    recent = read_audit_tail(recruiter_id, n=10)
    return {
        "recruiter_id":    recruiter_id,
        "token_budget":    ledger.total_budget,
        "token_used":      ledger.used_budget,
        "token_remaining": ledger.remaining,
        "recent_actions":  recent,
    }


# ── GET /api/hr/candidates/me ─────────────────────────────────────────────────

@hr_router.get("/candidates/me")
async def candidates_me(
    authorization:  Optional[str] = Header(default=None),
    x_recruiter_id: Optional[str] = Header(default=None),
):
    """Return this recruiter's candidate evaluation log."""
    recruiter_id, _ = _resolve_auth(authorization, x_recruiter_id)
    return {
        "recruiter_id": recruiter_id,
        "candidates":   read_candidate_events(recruiter_id),
    }


# ── GET /api/hr/automation-history/me ────────────────────────────────────────

@hr_router.get("/automation-history/me")
async def automation_history_me(
    authorization:  Optional[str] = Header(default=None),
    x_recruiter_id: Optional[str] = Header(default=None),
    n:              int = 20,
):
    """Return the last n automation dispatches for this recruiter."""
    recruiter_id, _ = _resolve_auth(authorization, x_recruiter_id)
    return {
        "recruiter_id":       recruiter_id,
        "automation_history": read_automation_events(recruiter_id, n=n),
    }


# ── GET /api/hr/recruiter-profile/me ─────────────────────────────────────────

@hr_router.get("/recruiter-profile/me")
async def get_recruiter_profile(
    authorization:  Optional[str] = Header(default=None),
    x_recruiter_id: Optional[str] = Header(default=None),
):
    """Return the full recruiter profile."""
    recruiter_id, _ = _resolve_auth(authorization, x_recruiter_id)
    return asdict(load_profile(recruiter_id))


# ── PUT /api/hr/recruiter-profile/me ─────────────────────────────────────────

class ProfileUpdateRequest(BaseModel):
    name:          Optional[str]       = None
    company:       Optional[str]       = None
    tone:          Optional[str]       = None
    strictness:    Optional[str]       = None
    work_mode:     Optional[str]       = None
    shortlist_size: Optional[int]      = None
    locations:     Optional[List[str]] = None
    seniority:     Optional[List[str]] = None
    role_types:    Optional[List[str]] = None
    industry:      Optional[List[str]] = None
    policies:      Optional[List[str]] = None
    notes:         Optional[str]       = None


@hr_router.put("/recruiter-profile/me")
async def update_recruiter_profile(
    body:           ProfileUpdateRequest,
    authorization:  Optional[str] = Header(default=None),
    x_recruiter_id: Optional[str] = Header(default=None),
):
    """Patch recruiter preferences and persist them."""
    recruiter_id, _ = _resolve_auth(authorization, x_recruiter_id)
    profile = load_profile(recruiter_id)

    if body.name is not None:
        profile.name = body.name
    if body.company is not None:
        profile.company = body.company

    update_preferences(
        profile,
        tone=body.tone,
        strictness=body.strictness,
        work_mode=body.work_mode,
        shortlist_size=body.shortlist_size,
        locations=body.locations,
        seniority=body.seniority,
        role_types=body.role_types,
        industry=body.industry,
        policies=body.policies,
        notes=body.notes,
    )
    save_profile(profile)
    return asdict(profile)


# ── GET /api/hr/audit ─────────────────────────────────────────────────────────

@hr_router.get("/audit")
async def audit_log(
    authorization:  Optional[str] = Header(default=None),
    x_recruiter_id: Optional[str] = Header(default=None),
    n: int = 20,
):
    """Return the last n audit entries for this recruiter."""
    recruiter_id, _ = _resolve_auth(authorization, x_recruiter_id)
    return {
        "recruiter_id": recruiter_id,
        "entries":      read_audit_tail(recruiter_id, n=n),
    }


# ── Job package endpoints ─────────────────────────────────────────────────────

class JobPackageCreateRequest(BaseModel):
    title:            str
    seniority:        str
    required_skills:  List[str]
    nice_to_have:     List[str] = []
    work_mode:        str       = "hybrid"
    location:         str       = ""
    years_experience: int       = 0
    salary_range:     str       = ""


@hr_router.post("/job-packages")
async def create_job_package(
    body: JobPackageCreateRequest,
    authorization:  Optional[str] = Header(default=None),
    x_recruiter_id: Optional[str] = Header(default=None),
):
    """Create a job package from a structured request body."""
    recruiter_id, _ = _resolve_auth(authorization, x_recruiter_id)
    pkg = JobPackage(
        recruiter_id=recruiter_id,
        title=body.title,
        seniority=body.seniority,
        required_skills=body.required_skills,
        nice_to_have=body.nice_to_have,
        work_mode=body.work_mode,
        location=body.location,
        years_experience=body.years_experience,
        salary_range=body.salary_range,
        source="api",
        status="active",
    )
    save_package(recruiter_id, pkg)
    return asdict(pkg)


@hr_router.get("/job-packages")
async def list_job_packages(
    authorization:  Optional[str] = Header(default=None),
    x_recruiter_id: Optional[str] = Header(default=None),
):
    """Return all active job packages for the recruiter.

    Seeds the 4 default mock packages (Backend/Frontend/DevOps/Data Engineer)
    on first access for a recruiter with no packages yet — manual creation
    via POST /job-packages remains fully available afterwards.
    """
    recruiter_id, _ = _resolve_auth(authorization, x_recruiter_id)
    packages = seed_default_packages(recruiter_id)
    return {"packages": [asdict(p) for p in packages]}


# ── Job Package overview / board / candidate assignment (Phase 2/4/7) ────────
# Additive read endpoints layered on top of the existing job-package store and
# ats_store.list_candidates — does not touch ATS scoring or feedback logic.

_PIPELINE_STAGE_KEYS = ("waiting", "shortlisted", "interview", "accepted", "rejected")


def _candidate_summary(c: dict) -> dict:
    return {
        "candidate_id":     c.get("candidate_id", ""),
        "name":             c.get("name", ""),
        "email":            c.get("email", ""),
        "stage":            c.get("stage", ""),
        "pipeline_stage":   c.get("pipeline_stage", "waiting"),
        "final_score":      float((c.get("scores") or {}).get("final_score", 0.0)),
        "decision":         c.get("decision", ""),
        "has_interview_package": bool(c.get("interview_package")),
    }


# NOTE: this route MUST be registered before GET /job-packages/{package_id} —
# FastAPI/Starlette match routes in registration order, and {package_id} is a
# single path segment that would otherwise swallow "overview" as a package ID
# and return 404 "Job package not found." before this handler ever runs.
@hr_router.get("/job-packages/overview")
async def job_packages_overview(
    authorization:  Optional[str] = Header(default=None),
    x_recruiter_id: Optional[str] = Header(default=None),
):
    """Return all job packages with candidate-pipeline counts.

    Each package includes candidate_count plus a count per recruiter-facing
    pipeline_stage (waiting/shortlisted/interview/accepted/rejected). Seeds
    the default mock packages on first access, like GET /job-packages.
    """
    recruiter_id, tenant_id = _resolve_auth(authorization, x_recruiter_id)
    from src.pipeline.hr.ats_store import list_candidates as _ats_list  # noqa: PLC0415

    packages = seed_default_packages(recruiter_id)
    candidates = _ats_list(tenant_id=tenant_id, recruiter_id=recruiter_id, limit=10_000)

    by_job: dict[str, list[dict]] = {}
    unassigned: list[dict] = []
    for c in candidates:
        job_id = c.get("job_id", "")
        if job_id:
            by_job.setdefault(job_id, []).append(c)
        else:
            unassigned.append(c)

    result = []
    for pkg in packages:
        members = by_job.get(pkg.package_id, [])
        counts = {k: 0 for k in _PIPELINE_STAGE_KEYS}
        for c in members:
            ps = c.get("pipeline_stage", "waiting")
            counts[ps if ps in counts else "waiting"] += 1
        result.append({
            **asdict(pkg),
            "candidate_count": len(members),
            "stage_counts":    counts,
        })

    return {
        "packages":          result,
        "unassigned_count":  len(unassigned),
    }


@hr_router.get("/job-packages/{package_id}")
async def get_job_package(
    package_id: str,
    authorization:  Optional[str] = Header(default=None),
    x_recruiter_id: Optional[str] = Header(default=None),
):
    """Return a single job package by ID, or 404 if not found."""
    recruiter_id, _ = _resolve_auth(authorization, x_recruiter_id)
    pkg = get_package(recruiter_id, package_id)
    if pkg is None:
        raise HTTPException(status_code=404, detail="Job package not found.")
    return asdict(pkg)


@hr_router.get("/job-packages/{package_id}/board")
async def job_package_board(
    package_id:     str,
    authorization:  Optional[str] = Header(default=None),
    x_recruiter_id: Optional[str] = Header(default=None),
):
    """Return a kanban-style board of candidates assigned to a job package,
    grouped by recruiter-facing pipeline_stage (waiting/shortlisted/
    interview/accepted/rejected)."""
    recruiter_id, tenant_id = _resolve_auth(authorization, x_recruiter_id)
    from src.pipeline.hr.ats_store import list_candidates as _ats_list  # noqa: PLC0415

    pkg = get_package(recruiter_id, package_id)
    if pkg is None:
        raise HTTPException(status_code=404, detail="Job package not found.")

    candidates = _ats_list(tenant_id=tenant_id, recruiter_id=recruiter_id, limit=10_000)
    columns: dict[str, list[dict]] = {k: [] for k in _PIPELINE_STAGE_KEYS}
    for c in candidates:
        if c.get("job_id") != package_id:
            continue
        ps = c.get("pipeline_stage", "waiting")
        columns[ps if ps in columns else "waiting"].append(_candidate_summary(c))

    return {
        "package": asdict(pkg),
        "columns": columns,
    }


class AssignJobRequest(BaseModel):
    job_id: str


@hr_router.patch("/ats/candidates/{candidate_id}/job")
async def assign_candidate_job(
    candidate_id:   str,
    body:           AssignJobRequest,
    authorization:  Optional[str] = Header(default=None),
    x_recruiter_id: Optional[str] = Header(default=None),
):
    """Assign (or reassign) a candidate to a Job Package.

    Setting job_id to "" unassigns the candidate. Does not change `stage`,
    `pipeline_stage`, scores, or any recruiter-feedback data.
    """
    recruiter_id, tenant_id = _resolve_auth(authorization, x_recruiter_id)
    from src.pipeline.hr.ats_store import update_candidate as _ats_upd  # noqa: PLC0415

    _get_ats_or_404(candidate_id, tenant_id)

    if body.job_id:
        pkg = get_package(recruiter_id, body.job_id)
        if pkg is None:
            raise HTTPException(status_code=404, detail="Job package not found.")

    updated = _ats_upd(candidate_id, tenant_id=tenant_id, job_id=body.job_id)
    return updated


# ── CV upload & parsing ───────────────────────────────────────────────────────

from src.services.api.attachment_extractor import (  # noqa: E402
    _extract_pdf,
    _GITHUB_URL_RE,
)


def _friendly_cv_error() -> dict:
    return {
        "status": "error",
        "detail": "CV dosyasından metin çıkarılamadı. Lütfen metin tabanlı bir PDF veya .docx yükleyin.",
    }


@hr_router.post("/upload-cv")
async def upload_cv(
    file: UploadFile = File(...),
    position: Optional[str] = Form(default=None),
    candidate_name: Optional[str] = Form(default=None),
    github_url: Optional[str] = Form(default=None),
    x_recruiter_id: Optional[str] = Header(default=None),
):
    """
    Accept a PDF CV, extract its text, and run it through the HR pipeline.
    No n8n automation is triggered on upload — automation only fires when
    the recruiter explicitly uses action keywords in a follow-up message.

    LibreChat does NOT forward file attachments to custom endpoints — recruiter
    tools must POST directly here with multipart/form-data.
    """
    print(f"DEBUG: HR_UPLOAD_CV_RECEIVED filename={file.filename!r}", flush=True)

    recruiter_id = _require_recruiter_id(x_recruiter_id)

    raw          = await file.read()
    size_bytes   = len(raw)
    filename     = file.filename or "unknown"
    content_type = file.content_type or ""

    if size_bytes > _MAX_CV_SIZE:
        raise HTTPException(status_code=413, detail=f"CV dosyası 10 MB sınırını aşıyor ({size_bytes} bayt).")

    # PDF-only: validate by content-type AND file extension
    ext    = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
    is_pdf = "pdf" in content_type.lower() or ext == "pdf"
    if not is_pdf:
        raise HTTPException(status_code=415, detail="Only PDF CV uploads are supported.")

    cv_text = _extract_pdf(raw).strip()
    print(f"DEBUG: HR_UPLOAD_CV_TEXT_EXTRACTED chars={len(cv_text)}", flush=True)

    if not cv_text:
        return _friendly_cv_error()

    # Prefer the explicit form field; fall back to URL found in extracted text
    if not github_url:
        found = _GITHUB_URL_RE.findall(cv_text)
        github_url = found[0] if found else ""
    print(f"DEBUG: HR_UPLOAD_CV_GITHUB_FOUND github_url={github_url!r}", flush=True)

    # Build pipeline prompt
    lines = ["Bu CV'yi analiz et.\n"]
    if candidate_name:
        lines.append(f"Aday: {candidate_name}")
    if position:
        lines.append(f"Pozisyon: {position}")
    if github_url:
        lines.append(f"GitHub: {github_url}")
    lines.append(f"\n{cv_text}")
    pipeline_input = "\n".join(lines)

    session_id = f"upload-cv-{recruiter_id}-{uuid.uuid4().hex[:8]}"

    print("DEBUG: HR_UPLOAD_CV_CALLING_PIPELINE", flush=True)

    try:
        task = AgentTask(
            session_id=session_id,
            role=AgentRole.HR_AGENT,
            masked_input=pipeline_input,
            metadata={
                "recruiter_id": recruiter_id,
                "attachment_meta": {
                    "filename":      filename,
                    "format":        "pdf",
                    "chars":         len(cv_text),
                    "github_urls":   [github_url] if github_url else [],
                    "linkedin_urls": [],
                    "mime_type":     content_type,
                },
            },
        )
        response = run_hr_pipeline(task)
    except Exception:
        print("=== HR upload-cv error ===", flush=True)
        traceback.print_exc()
        raise HTTPException(status_code=500, detail="HR pipeline hatası.")

    meta = response.metadata or {}

    # Persist candidate evaluation event when the operational path produced one
    _cand_name = candidate_name or ""
    _job_title  = position or ""
    _decision   = ""
    _score      = 0.0

    if meta.get("intent_type") == "operational" and _decision:
        log_candidate_event(
            recruiter_id,
            candidate_name=_cand_name,
            job_title=_job_title,
            decision=_decision,
            score=_score,
        )

    n8n_triggered = meta.get("n8n_triggered", [])
    if n8n_triggered:
        log_automation_event(
            recruiter_id,
            action_type=n8n_triggered[0],
            candidate_name=_cand_name,
            job_title=_job_title,
            status="triggered",
        )

    print("DEBUG: CV_UPLOAD_CONTEXT_ONLY no_automation=True", flush=True)

    return {
        "session_id":            session_id,
        "recruiter_id":          recruiter_id,
        "filename":              filename,
        "extracted_text_length": len(cv_text),
        "github_url_found":      github_url or "",
        "answer":                response.draft,
        "status":                (
            response.status.value
            if hasattr(response.status, "value")
            else str(response.status)
        ),
        "routing": {
            "intent_type":   meta.get("intent_type", ""),
            "sub_intent":    meta.get("sub_intent", ""),
            "classifier":    meta.get("classifier", "llm"),
            "n8n_triggered": n8n_triggered,
            "n8n_enabled":   meta.get("n8n_enabled", False),
        },
        "token_remaining": meta.get("token_remaining", 0),
    }


# ── Billing endpoints ─────────────────────────────────────────────────────────

@hr_router.get("/billing")
async def get_billing(
    authorization:  Optional[str] = Header(default=None),
    x_recruiter_id: Optional[str] = Header(default=None),
):
    """Return full billing, plan comparison, and analytics for the tenant."""
    from src.pipeline.hr.tenant_store import (  # noqa: PLC0415
        load_tenant, tenant_as_dict, SAAS_PLANS, CREDIT_PACKS,
    )
    _, tenant_id = _resolve_auth(authorization, x_recruiter_id)
    tenant       = load_tenant(tenant_id)
    return {
        "tenant": tenant_as_dict(tenant),
        "available_plans": {
            k: {
                "name":                  v["name"],
                "price_usd":             v.get("price_usd"),
                "description":           v.get("description", ""),
                "features":              v.get("features", []),
                "seat_limit":            v.get("seat_limit"),
                "monthly_quota":         v.get("monthly_quota"),
                "cv_analyses_per_day":   v.get("cv_analyses_per_day"),
                "overage_per_1k_tokens": v.get("overage_per_1k_tokens"),
            }
            for k, v in SAAS_PLANS.items()
        },
        "credit_packs": CREDIT_PACKS,
    }


class BuyCreditsRequest(BaseModel):
    tenant_id: str
    tokens:    int
    pack_id:   Optional[str]   = ""
    price_usd: Optional[float] = None


@hr_router.post("/billing/buy-credits")
async def buy_credits(
    body:           BuyCreditsRequest,
    authorization:  Optional[str] = Header(default=None),
    x_recruiter_id: Optional[str] = Header(default=None),
):
    """
    Purchase additional AI credits.

    Demo mode: tokens added immediately without payment.
    Production: initiate Stripe checkout; credits added via webhook after payment.
    """
    from src.pipeline.hr.tenant_store import purchase_credits, tenant_as_dict  # noqa: PLC0415

    if body.tokens <= 0:
        raise HTTPException(status_code=400, detail="tokens must be > 0")
    if body.tokens > 1_000_000:
        raise HTTPException(status_code=400, detail="tokens exceeds maximum single purchase (1M)")

    # tenant_id from JWT is authoritative; body.tenant_id used only in demo mode
    _, auth_tenant_id = _resolve_auth(authorization, x_recruiter_id)
    purchase_tenant_id = auth_tenant_id  # never trust body.tenant_id in auth mode

    try:
        tenant = purchase_credits(purchase_tenant_id, body.tokens, pack_id=body.pack_id or "")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return {
        "status":           "ok",
        "demo_note":        "Credits added immediately (demo mode — no payment processed)",
        "tokens_added":     body.tokens,
        "extra_credits":    tenant.extra_credits,
        "remaining_tokens": tenant.remaining_tokens,
        "tenant":           tenant_as_dict(tenant),
    }


class UpgradeRequestBody(BaseModel):
    tenant_id:      str
    requested_plan: str = "enterprise"
    reason:         str = ""


@hr_router.post("/billing/upgrade-request")
async def upgrade_request(
    body:           UpgradeRequestBody,
    authorization:  Optional[str] = Header(default=None),
    x_recruiter_id: Optional[str] = Header(default=None),
):
    """
    Log a plan upgrade intent.

    Production: create CRM lead + trigger sales Slack notification.
    """
    from src.pipeline.hr.tenant_store import log_upgrade_request  # noqa: PLC0415
    recruiter_id, tenant_id = _resolve_auth(authorization, x_recruiter_id)
    log_upgrade_request(
        tenant_id,
        body.requested_plan,
        reason=body.reason or recruiter_id,
    )
    return {
        "status":  "ok",
        "message": "Upgrade request received — our team will contact you within 24 hours.",
    }


class ContactSalesBody(BaseModel):
    tenant_id:    str
    recruiter_id: Optional[str] = None
    message:      Optional[str] = None


@hr_router.post("/billing/contact-sales")
async def contact_sales(
    body:           ContactSalesBody,
    authorization:  Optional[str] = Header(default=None),
    x_recruiter_id: Optional[str] = Header(default=None),
):
    """
    Log a sales contact request.

    Production: CRM lead creation + Slack notification to sales team.
    """
    from src.pipeline.hr.tenant_store import load_tenant, _save_tenant, _now_iso  # noqa: PLC0415
    recruiter_id, tenant_id = _resolve_auth(authorization, x_recruiter_id)
    try:
        tenant = load_tenant(tenant_id)
        tenant.quota_events.append({
            "type":      "contact_sales",
            "amount":    0,
            "timestamp": _now_iso(),
            "note":      f"Sales contact request from recruiter={recruiter_id}",
        })
        _save_tenant(tenant)
    except Exception:
        pass  # non-fatal — log best-effort

    return {
        "status":  "ok",
        "message": "Sales request received — a team member will reach out shortly.",
    }


# ── Session-based CV memory ───────────────────────────────────────────────────
#
# Holds extracted CV text per session_id so follow-up questions reuse
# candidate context without re-uploading.
# In-memory only — resets on container restart (fine for demo).
#
# Schema: { session_id: {
#   "cv_text":              str,
#   "filename":             str,
#   "extracted_chars":      int,
#   "github_url_found":     str,
#   "candidate_name_found": str,
#   "recruiter_id":         str,
# }}

_cv_sessions: dict[str, dict] = {}

_CANDIDATE_NAME_RE = re.compile(
    # [ \t] (not \s) for inter-word spacing — \s matches \n and let this
    # regex span line breaks, e.g. "Teknik Yetkinlikler\nJohn Smith" matched
    # as a single 4-word "name", which is the dominant false-positive source.
    r"^([A-ZÇŞÜÖĞİ][a-zçşüöğı]+(?:[ \t]+[A-ZÇŞÜÖĞİ][a-zçşüöğı]+){1,3})[ \t]*$",
    re.MULTILINE,
)

# Section-header phrases that false-positive against _CANDIDATE_NAME_RE
# (capitalized 2-4 word lines that are headers, not the candidate's name).
_CV_SECTION_HEADERS: frozenset[str] = frozenset({
    "özgeçmiş", "iletişim bilgileri", "kişisel bilgiler", "iş deneyimi",
    "çalışma deneyimi", "eğitim bilgileri", "teknik yetkinlikler",
    "teknik beceriler", "yetkinlikler", "projeler", "referanslar",
    "diller", "sertifikalar", "hakkımda", "profil özeti", "deneyimler",
    "curriculum vitae", "contact information", "personal information",
    "work experience", "professional experience", "education",
    "technical skills", "skills", "projects", "references",
    "languages", "certifications", "about me", "summary", "profile",
})

# Detects messages that need candidate data to answer meaningfully.
_NEEDS_CV_RE = re.compile(
    r"\b(analiz|değerlendir|incele|özgeçmiş|aday(?:ın)?|güçlü|eksik|uygun|"
    r"mülakat\s*soru|risk|cv\b|profil(?:ini)?|deneyim(?:i)?|yetkinlik)",
    re.I | re.UNICODE,
)

# Deterministic override: interview question requests while a CV is in session.
# Checked against the ORIGINAL user message (before CV text is prepended) so the
# LLM classifier never sees candidate data + question and misroutes to candidate_match.
_CV_INTERVIEW_QUESTIONS_RE = re.compile(
    r"\bmülakat\s*soru(?:ları?)?(?:\s+hazırla|\s+oluştur|\s+yaz|\s+üret)?|"
    r"\bsoru(?:ları?)?\s*hazırla|"
    r"\bteknik\s+mülakat|"
    r"\binterview\s+question|"
    r"\bbu\s+(?:aday|cv)\s+için\s+(?:mülakat|soru)",
    re.I | re.UNICODE,
)

# Explicit automation keywords — the ONLY phrases that unlock n8n dispatch.
# Every other message defaults to no_automation=True.
_EXPLICIT_AUTOMATION_RE = re.compile(
    r"\b(?:"
    r"sisteme\s*kaydet|başvuru\s*sistemine\s*ekle|sürece\s*al|adayı\s*sürece\s*al|"
    r"kayıt\s*oluştur|ats\s*kayıt|candidate\s*intake|otomasyonu?\s*başlat|"
    r"mail\s*gönder|e.?posta\s*gönder|davet\s*gönder|"
    r"slack\s*bildirim|google\s*sheet|takvime\s*ekle|mülakat\s*planla|"
    r"kısa\s*liste\s*oluştur|shortlist|"
    r"değerlendir\s*ve\s*(?:sisteme\s*kaydet|otomasyonu?\s*başlat|sürece\s*al)"
    r")",
    re.I | re.UNICODE,
)


def _detect_candidate_name(text: str) -> str:
    """Return the first proper-name-looking line from the CV header that
    isn't a known section-header phrase ("Technical Skills", "İş Deneyimi",
    ...) — those are the dominant false-positive source for the bare
    capitalized-words pattern. Pure function of `text`, so the same CV
    always yields the same extracted name (stable identity)."""
    for m in _CANDIDATE_NAME_RE.finditer(text[:2000]):
        candidate = m.group(1).strip()
        if candidate.lower() not in _CV_SECTION_HEADERS:
            return candidate[:60]
    return ""


# ── POST /api/hr/session/upload-cv ────────────────────────────────────────────

@hr_router.post("/session/upload-cv")
async def session_upload_cv(
    file:           UploadFile = File(...),
    session_id:     str        = Form(...),
    authorization:  Optional[str] = Header(default=None),
    x_recruiter_id: Optional[str] = Header(default=None),
):
    """
    Extract PDF text and store it in server-side session memory.

    Subsequent /session/chat calls for the same session_id will automatically
    include the CV text, enabling follow-up questions without re-uploading.

    No n8n automation is triggered on upload.  Automation only fires when the
    recruiter explicitly requests it via a chat message with action keywords
    ("sisteme kaydet", "sürece al", "mail gönder", etc.).
    """
    print(
        f"DEBUG: HR_SESSION_CV_UPLOADED session_id={session_id!r} filename={file.filename!r}",
        flush=True,
    )

    if not session_id:
        raise HTTPException(status_code=400, detail="session_id is required.")

    # Resolve recruiter identity the same way every other HR endpoint does
    # (list_ats_candidates, job_packages_overview, ...). A session-derived
    # synthetic id here would create the ATS candidate under a recruiter_id
    # that GET /ats/candidates never queries with, orphaning the candidate.
    recruiter_id, tenant_id = _resolve_auth(authorization, x_recruiter_id)

    raw          = await file.read()
    size_bytes   = len(raw)
    filename     = file.filename or "unknown"
    content_type = file.content_type or ""

    if size_bytes > _MAX_CV_SIZE:
        raise HTTPException(
            status_code=413,
            detail=f"CV dosyası 10 MB sınırını aşıyor ({size_bytes} bayt).",
        )

    ext    = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
    is_pdf = "pdf" in content_type.lower() or ext == "pdf"
    if not is_pdf:
        raise HTTPException(status_code=415, detail="Only PDF CV uploads are supported.")

    cv_text = _extract_pdf(raw).strip()
    print(f"DEBUG: HR_SESSION_CV_TEXT_EXTRACTED chars={len(cv_text)}", flush=True)

    if not cv_text:
        return _friendly_cv_error()

    found_urls     = _GITHUB_URL_RE.findall(cv_text)
    github_url     = found_urls[0] if found_urls else ""
    candidate_name = _detect_candidate_name(cv_text)

    _cv_sessions[session_id] = {
        "cv_text":              cv_text,
        "filename":             filename,
        "extracted_chars":      len(cv_text),
        "github_url_found":     github_url,
        "candidate_name_found": candidate_name,
        "recruiter_id":         recruiter_id,
    }
    print("DEBUG: CV_UPLOAD_CONTEXT_ONLY no_automation=True", flush=True)

    # ── Create-or-reuse ATS candidate record ──────────────────────────────────
    # get_or_create_candidate matches on email / CV content hash / GitHub URL
    # so the same CV uploaded twice resolves to the same candidate_id instead
    # of creating a duplicate ATS record.
    from src.pipeline.hr.ats_store import get_or_create_candidate as _ats_get_or_create  # noqa: PLC0415
    from src.pipeline.hr.ats_scoring import extract_email_from_cv as _ats_extract_email  # noqa: PLC0415
    _ats_email = _ats_extract_email(cv_text)
    _ats_record = _ats_get_or_create(
        recruiter_id=recruiter_id,
        session_id=session_id,
        cv_text=cv_text,
        tenant_id=tenant_id,
        name=candidate_name,
        email=_ats_email,
        github_url=github_url,
        filename=filename,
    )
    _cv_sessions[session_id]["ats_candidate_id"] = _ats_record["candidate_id"]
    print(
        f"DEBUG: ATS_CANDIDATE_REGISTERED id={_ats_record['candidate_id']!r}"
        f" session={session_id!r}",
        flush=True,
    )

    return {
        "session_id":            session_id,
        "filename":              filename,
        "extracted_text_length": len(cv_text),
        "github_url_found":      github_url,
        "candidate_name_found":  candidate_name,
        "ats_candidate_id":      _ats_record["candidate_id"],
        "status":                "ok",
    }


# ── POST /api/hr/session/chat ─────────────────────────────────────────────────

class SessionChatRequest(BaseModel):
    session_id:   str
    message:      str
    recruiter_id: Optional[str] = None


@hr_router.post("/session/chat")
async def session_chat(
    body:           SessionChatRequest,
    authorization:  Optional[str] = Header(default=None),
    x_recruiter_id: Optional[str] = Header(default=None),
):
    """
    Conversation-aware HR chat.

    When the session has an uploaded CV the extracted text is prepended to the
    user message so the LLM classifier sees full candidate data and routes to
    cv_analyze / candidate_match correctly.

    Follow-up questions reuse the same CV text without re-uploading.

    n8n: suppressed by default (default-deny). Automation only fires when
    the recruiter explicitly uses action keywords ("sisteme kaydet", "mail
    gönder", etc.). CV upload and all follow-up Q&A never trigger n8n.
    """
    from src.pipeline.hr.tenant_store import (  # noqa: PLC0415
        load_tenant, deduct_tokens, tenant_as_dict,
    )

    session_id = body.session_id.strip()
    message    = body.message.strip()

    if not session_id:
        raise HTTPException(status_code=400, detail="session_id is required.")
    if not message:
        raise HTTPException(status_code=400, detail="message is required.")

    # Resolve recruiter identity the same way every other HR endpoint does
    # (list_ats_candidates, job_packages_overview, ...) — JWT when auth
    # enabled, X-Recruiter-ID / "demo-recruiter" default otherwise. body.recruiter_id
    # is intentionally NOT consulted here: it can diverge from x_recruiter_id
    # and would resolve this session's candidate to a different recruiter_id
    # than GET /ats/candidates queries with, orphaning it (see /session/upload-cv).
    recruiter_id, tenant_id = _resolve_auth(authorization, x_recruiter_id)

    # ── SaaS quota gate ───────────────────────────────────────────────────────
    # tenant_id already resolved by _resolve_auth above
    tenant = load_tenant(tenant_id)
    print(
        f"DEBUG: HR_QUOTA_CHECK tenant={tenant_id!r} remaining={tenant.remaining_tokens}",
        flush=True,
    )
    if tenant.is_quota_exhausted:
        return {
            "session_id":    session_id,
            "answer": (
                "Şirketinizin aylık AI token kotası dolmuştur.\n\n"
                "Lütfen yöneticinizle iletişime geçin veya abonelik planınızı yükseltin.\n\n"
                f"(Plan: {tenant.plan_name} · Kota: {tenant.monthly_quota:,} token/ay · "
                f"Yenileme: {tenant.quota_reset_date})"
            ),
            "routing":       {"intent_type": "quota_exceeded", "sub_intent": "quota_exceeded",
                              "n8n_triggered": [], "n8n_enabled": False},
            "token_remaining": 0,
            "quota":           tenant_as_dict(tenant),
            "cv_context":    {
                "active":   bool(_cv_sessions.get(session_id)),
                "filename": (_cv_sessions.get(session_id) or {}).get("filename", ""),
                "chars":    (_cv_sessions.get(session_id) or {}).get("extracted_chars", 0),
            },
        }

    session_cv = _cv_sessions.get(session_id)
    cv_text    = (session_cv or {}).get("cv_text", "")

    print(
        f"DEBUG: HR_SESSION_CHAT_WITH_CV session_id={session_id!r} cv_chars={len(cv_text)}",
        flush=True,
    )

    # ── Automation guard (default-deny) ─────────────────────────────────────────
    # n8n dispatch is suppressed for ALL messages unless the recruiter explicitly
    # uses action keywords ("sisteme kaydet", "sürece al", "mail gönder", …).
    # This ensures that CV Q&A, interview questions, strengths/risks analysis,
    # and role-fit checks never accidentally fire candidate intake or email flows.
    _has_explicit_automation = bool(_EXPLICIT_AUTOMATION_RE.search(message))
    _no_automation           = not _has_explicit_automation
    _automation_reason       = "explicit_keyword" if _has_explicit_automation else "no_explicit_keyword"
    print(
        f"DEBUG: AUTOMATION_ALLOWED={_has_explicit_automation} reason={_automation_reason!r}",
        flush=True,
    )
    if _no_automation:
        print(
            "DEBUG: N8N_SKIPPED reason='cv_upload_or_followup_without_explicit_action'",
            flush=True,
        )

    # Detect: recruiter is asking for interview questions while CV is loaded.
    # Override sub_intent BEFORE the LLM classifier sees the combined
    # CV+question input (which it misroutes to candidate_match/cv_analyze).
    _is_cv_interview_q = (
        bool(cv_text)
        and bool(_CV_INTERVIEW_QUESTIONS_RE.search(message))
    )
    if _is_cv_interview_q:
        print(
            f"DEBUG: CV_INTERVIEW_Q_DETECTED session={session_id!r} — routing to cv_interview_questions",
            flush=True,
        )

    # No CV + candidate-specific question → helpful nudge
    if not cv_text and _NEEDS_CV_RE.search(message):
        return {
            "session_id":    session_id,
            "answer":        (
                "Bu soruyu yanıtlayabilmem için önce bir CV PDF yüklemeniz gerekiyor.\n\n"
                "PDF eklemek için mesaj kutusunun solundaki 📎 düğmesini kullanın."
            ),
            "routing":       {"intent_type": "no_cv", "sub_intent": "no_cv", "n8n_triggered": []},
            "token_remaining": 0,
            "cv_context":    {"active": False, "filename": "", "chars": 0},
        }

    # Build combined prompt — CV appended so classifier sees candidate data
    if cv_text:
        pipeline_input = (
            f"Kullanıcı sorusu:\n{message}\n\n"
            f"Bu oturumda yüklenen CV metni:\n{cv_text}"
        )
    else:
        pipeline_input = message

    attachment_meta: dict = {}
    if session_cv:
        attachment_meta = {
            "filename":      session_cv.get("filename", ""),
            "format":        "pdf",
            "chars":         session_cv.get("extracted_chars", 0),
            "github_urls":   (
                [session_cv["github_url_found"]]
                if session_cv.get("github_url_found") else []
            ),
            "linkedin_urls": [],
        }

    print("DEBUG: HR_SESSION_CHAT_CALLING_PIPELINE", flush=True)

    # Snapshot per-recruiter ledger remaining so we can compute cost after pipeline
    _ledger_before = load_ledger(recruiter_id)
    _prev_remaining = _ledger_before.remaining

    try:
        task = AgentTask(
            session_id=session_id,
            role=AgentRole.HR_AGENT,
            masked_input=pipeline_input,
            metadata={
                "recruiter_id":        recruiter_id,
                "attachment_meta":     attachment_meta,
                "no_automation":       _no_automation,
                "sub_intent_override": "cv_interview_questions" if _is_cv_interview_q else "",
                "ats_candidate_id":    (session_cv or {}).get("ats_candidate_id", ""),
            },
        )
        response = run_hr_pipeline(task)
    except Exception:
        print("=== HR session/chat error ===", flush=True)
        traceback.print_exc()
        raise HTTPException(status_code=500, detail="HR pipeline hatası.")

    meta = response.metadata or {}

    # ── Deduct from tenant quota ───────────────────────────────────────────────
    # Cost = tokens consumed from recruiter ledger during this pipeline run.
    _token_cost = max(0, _prev_remaining - meta.get("token_remaining", _prev_remaining))
    _is_cv = meta.get("sub_intent", "") in (
        "cv_analyze", "candidate_match", "cv_risk", "cv_upload",
    )
    if _token_cost > 0:
        deduct_tokens(
            tenant,
            _token_cost,
            note=f"session_chat sub_intent={meta.get('sub_intent','?')} session={session_id[:12]}",
            is_cv_analysis=_is_cv,
        )
        print(
            f"DEBUG: HR_TOKEN_STATS used={tenant.used_tokens} remaining={tenant.remaining_tokens}",
            flush=True,
        )

    _cand_name = (session_cv or {}).get("candidate_name_found", "")
    _decision  = (meta.get("structured_response") or {}).get("decision", "")

    if meta.get("intent_type") == "operational" and _decision:
        log_candidate_event(
            recruiter_id,
            candidate_name=_cand_name,
            decision=_decision,
        )

    n8n_triggered = meta.get("n8n_triggered", [])
    if n8n_triggered:
        log_automation_event(
            recruiter_id,
            action_type=n8n_triggered[0],
            candidate_name=_cand_name,
            status="triggered",
        )

    return {
        "session_id":    session_id,
        "answer":        response.draft,
        "status":        (
            response.status.value
            if hasattr(response.status, "value")
            else str(response.status)
        ),
        "routing": {
            "intent_type":   meta.get("intent_type", ""),
            "sub_intent":    meta.get("sub_intent", ""),
            "classifier":    meta.get("classifier", "llm"),
            "n8n_triggered": n8n_triggered,
            "n8n_enabled":   meta.get("n8n_enabled", False),
            "n8n_skipped":   meta.get("n8n_skipped", False),
        },
        "token_remaining": meta.get("token_remaining", 0),
        # SaaS quota snapshot — frontend uses this for live token display
        "quota": tenant_as_dict(tenant),
        "cv_context": {
            "active":   bool(session_cv),
            "filename": (session_cv or {}).get("filename", ""),
            "chars":    (session_cv or {}).get("extracted_chars", 0),
        },
        "ats": {
            "candidate_id":       meta.get("ats_candidate_id", ""),
            "score":              meta.get("ats_score", {}),
            "supervisor_blocked": meta.get("supervisor_blocked", []),
        },
    }


# ── ATS Pipeline endpoints ────────────────────────────────────────────────────

@hr_router.get("/ats/candidates")
async def list_ats_candidates(
    authorization:  Optional[str] = Header(default=None),
    x_recruiter_id: Optional[str] = Header(default=None),
):
    """Return all ATS candidates for this tenant (scoped to recruiter when provided)."""
    recruiter_id, tenant_id = _resolve_auth(authorization, x_recruiter_id)
    from src.pipeline.hr.ats_store import list_candidates as _ats_list  # noqa: PLC0415
    return {"candidates": _ats_list(tenant_id=tenant_id, recruiter_id=recruiter_id)}


@hr_router.get("/ats/candidates/{candidate_id}")
async def get_ats_candidate(
    candidate_id:   str,
    authorization:  Optional[str] = Header(default=None),
    x_recruiter_id: Optional[str] = Header(default=None),
):
    """Return a single ATS candidate record by ID (tenant-scoped)."""
    _, tenant_id = _resolve_auth(authorization, x_recruiter_id)
    from src.pipeline.hr.ats_store import get_candidate as _ats_get  # noqa: PLC0415
    record = _ats_get(candidate_id, tenant_id=tenant_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Candidate not found.")
    return record


class ATSStageUpdateRequest(BaseModel):
    stage: str
    notes: Optional[str] = None


@hr_router.patch("/ats/candidates/{candidate_id}/stage")
async def update_ats_stage(
    candidate_id:   str,
    body:           ATSStageUpdateRequest,
    authorization:  Optional[str] = Header(default=None),
    x_recruiter_id: Optional[str] = Header(default=None),
):
    """
    Update the ATS pipeline stage for a candidate (tenant-scoped).

    Valid stages: applied | screening | ai_screening | technical_review |
                  interview_recommended | rejected | hired
    """
    recruiter_id, tenant_id = _resolve_auth(authorization, x_recruiter_id)
    from src.pipeline.hr.ats_store import get_candidate as _ats_get, update_candidate as _ats_upd  # noqa: PLC0415
    record = _ats_get(candidate_id, tenant_id=tenant_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Candidate not found.")
    from_stage = record.get("stage", "")
    updated = _ats_upd(candidate_id, tenant_id=tenant_id, stage=body.stage)

    # ── Footprint (B.2.2): raw pipeline-transition capture ────────────────────
    # Records only the literal from→to stage transition. This is the minimum
    # raw fact needed for footprint_engine to later compute time-in-stage
    # durations and bottleneck statistics — no judgment is made here.
    log_pipeline_event(
        recruiter_id,
        candidate_id=candidate_id,
        candidate_name=record.get("name", ""),
        job_id=record.get("job_id", "") or record.get("requisition_id", ""),
        job_title=record.get("job_title", ""),
        from_stage=from_stage,
        to_stage=body.stage,
        candidate_score=float((record.get("scores") or {}).get("final_score", 0.0)),
    )
    return updated


# Recruiter decision string -> ATS pipeline stage (only for decisions that map
# cleanly onto a stage transition; "review" leaves the stage untouched).
_FEEDBACK_STAGE_MAP = {
    "accepted":    "hired",
    "rejected":    "rejected",
    "shortlisted": "interview_recommended",
}


class RecruiterFeedbackRequest(BaseModel):
    candidate_id: str
    decision:     str                    # accepted | rejected | shortlisted | review
    reason:       str = ""
    job_title:    str = ""
    score:        Optional[float] = None
    # Recruiter Twin recommendation shown to the recruiter for this candidate
    # at the time of this decision (REJECT/SHORTLIST/INTERVIEW/ACCEPT), and
    # its confidence — echoed back so the learning loop can later compute
    # agreement/override rates. Optional: absent for feedback given without
    # a Twin recommendation (e.g. via the legacy quick-decision buttons).
    twin_recommendation: Optional[str]   = None
    twin_confidence:     Optional[float] = None


@hr_router.post("/recruiter-feedback")
async def recruiter_feedback(
    body:           RecruiterFeedbackRequest,
    authorization:  Optional[str] = Header(default=None),
    x_recruiter_id: Optional[str] = Header(default=None),
):
    """
    Record a recruiter's confirmed decision on a candidate (tenant-scoped).

    Writes the raw recruiter-behavior signals that the future digital
    footprint engine will read from: decision_history, shortlist_feedback
    (for shortlist/accept/reject decisions), and the candidate event log.
    Does not overwrite the AI-generated `decision` field on the ATS record
    (POSITIVE/REVIEW/NEGATIVE) — that is a distinct vocabulary from the
    recruiter's confirmed decision (accepted/rejected/shortlisted/review).
    """
    recruiter_id, tenant_id = _resolve_auth(authorization, x_recruiter_id)
    from src.pipeline.hr.ats_store import get_candidate as _ats_get, update_candidate as _ats_upd  # noqa: PLC0415

    record = _ats_get(body.candidate_id, tenant_id=tenant_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Candidate not found.")

    candidate_name = record.get("name") or ""
    job_title      = body.job_title or ""
    final_score    = body.score if body.score is not None else float(
        (record.get("scores") or {}).get("final_score", 0.0)
    )

    new_stage = _FEEDBACK_STAGE_MAP.get(body.decision)
    if new_stage:
        record = _ats_upd(body.candidate_id, tenant_id=tenant_id, stage=new_stage) or record

    # ── Recruiter-facing pipeline_stage (UI grouping only — additive,
    # independent of the ATS `stage`/ATSStage above). Shortlisting also
    # auto-generates an Interview Question Package (best-effort; failures
    # never block the feedback response).
    _PIPELINE_STAGE_MAP = {
        "accepted":    "accepted",
        "rejected":    "rejected",
        "shortlisted": "shortlisted",
    }
    new_pipeline_stage = _PIPELINE_STAGE_MAP.get(body.decision)
    if new_pipeline_stage:
        record = _ats_upd(body.candidate_id, tenant_id=tenant_id, pipeline_stage=new_pipeline_stage) or record

    if body.decision == "shortlisted" and record.get("cv_text"):
        try:
            package = _build_interview_package(record, recruiter_id, tenant_id)
            record = _ats_upd(
                body.candidate_id, tenant_id=tenant_id,
                interview_package=package, pipeline_stage="interview",
            ) or record
        except Exception as exc:
            print(f"DEBUG: AUTO_INTERVIEW_PACKAGE_FAILED candidate={body.candidate_id!r} err={exc!r}", flush=True)

    profile = load_profile(recruiter_id)
    profile = update_from_feedback(
        profile,
        candidate_name=candidate_name,
        decision=body.decision,
        reason=body.reason,
        req_title=job_title,
    )

    if body.decision in ("accepted", "shortlisted", "rejected"):
        accepted_ids = [body.candidate_id] if body.decision in ("accepted", "shortlisted") else []
        rejected_ids = [body.candidate_id] if body.decision == "rejected" else []
        profile = record_shortlist_feedback(
            profile,
            shortlist_id=f"single-{uuid.uuid4().hex[:10]}",
            accepted_ids=accepted_ids,
            rejected_ids=rejected_ids,
            comment=body.reason,
        )

    log_candidate_event(
        recruiter_id,
        candidate_name=candidate_name,
        job_title=job_title,
        decision=body.decision,
        score=final_score,
        action_type="recruiter_feedback",
        score_breakdown=record.get("scores"),
        twin_recommendation=body.twin_recommendation,
        twin_confidence=body.twin_confidence,
    )

    return {
        "candidate":       record,
        "profile_summary": build_profile_summary(profile),
        "decision_count":  len(profile.decision_history),
        "shortlist_count": len(profile.shortlist_feedback),
    }


class ATSSendEmailRequest(BaseModel):
    email_draft: str
    action_type: str = "send_outreach_email"


@hr_router.post("/ats/candidates/{candidate_id}/send-email")
async def ats_send_email(
    candidate_id:   str,
    body:           ATSSendEmailRequest,
    authorization:  Optional[str] = Header(default=None),
    x_recruiter_id: Optional[str] = Header(default=None),
):
    """
    Run Supervisor QA checks on the email draft and — if approved — mark the
    candidate's email_status as 'sent'.  No actual SMTP send is performed here;
    n8n handles delivery when the n8n integration is enabled.

    Returns supervisor result with approved=True|False, risk_level, issues.
    """
    _, tenant_id = _resolve_auth(authorization, x_recruiter_id)
    from src.pipeline.hr.ats_store import get_candidate as _ats_get, update_candidate as _ats_upd  # noqa: PLC0415
    from src.pipeline.hr.supervisor_agent import SupervisorAgent  # noqa: PLC0415

    record = _ats_get(candidate_id, tenant_id=tenant_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Candidate not found.")

    sv = SupervisorAgent().check(
        candidate=record,
        email_draft=body.email_draft,
        action_type=body.action_type,
    )
    _ats_upd(
        candidate_id,
        tenant_id=tenant_id,
        supervisor_status="approved" if sv.approved else "blocked",
        supervisor_issues=sv.issues,
    )
    if sv.approved:
        _ats_upd(candidate_id, tenant_id=tenant_id, email_status="sent")

    return {
        "candidate_id":   candidate_id,
        "approved":       sv.approved,
        "risk_level":     sv.risk_level,
        "recommendation": sv.recommendation,
        "issues":         sv.issues,
    }


# ── Recruiter Digital Footprint (Phase B.1) ──────────────────────────────────
#
# Deterministic, evidence-bounded summary of a recruiter's recorded decisions.
# No LLM, no persona inference, no candidate identity/protected-attribute data
# — see footprint_engine.py for the full guardrail rationale.

@hr_router.get("/recruiter-footprint/summary")
async def get_recruiter_footprint_summary(
    authorization:  Optional[str] = Header(default=None),
    x_recruiter_id: Optional[str] = Header(default=None),
):
    """Return the current deterministic footprint summary for this recruiter."""
    recruiter_id, _ = _resolve_auth(authorization, x_recruiter_id)
    from src.pipeline.hr.footprint_engine import compute_footprint_summary  # noqa: PLC0415
    return compute_footprint_summary(recruiter_id).to_dict()


@hr_router.post("/recruiter-footprint/recompute")
async def recompute_recruiter_footprint_summary(
    authorization:  Optional[str] = Header(default=None),
    x_recruiter_id: Optional[str] = Header(default=None),
):
    """Recompute the footprint summary on demand.

    Phase B.1: the summary is already computed fresh on every read (pure
    function of on-disk state, no caching), so this calls the same
    deterministic engine. Kept as a separate endpoint so a future caching
    layer can be introduced without an API shape change.
    """
    recruiter_id, _ = _resolve_auth(authorization, x_recruiter_id)
    from src.pipeline.hr.footprint_engine import compute_footprint_summary  # noqa: PLC0415
    return compute_footprint_summary(recruiter_id).to_dict()


# ── Recruiter Digital Twin Fidelity (validation-only) ────────────────────────
#
# STRICTLY READ-ONLY validation layer — see recruiter_twin_fidelity.py for
# the full guardrail rationale. These endpoints never alter ATS scoring,
# candidate ranking, or recruiter decisions; they only read recorded events
# and (on /recompute) cache a diagnostic report on the recruiter's own
# profile (RecruiterProfile.twin_fidelity).

@hr_router.get("/recruiter-persona/fidelity")
async def get_recruiter_twin_fidelity(
    authorization:  Optional[str] = Header(default=None),
    x_recruiter_id: Optional[str] = Header(default=None),
):
    """Return the cached Twin Fidelity report, computing one if none cached yet."""
    recruiter_id, tenant_id = _resolve_auth(authorization, x_recruiter_id)
    profile = load_profile(recruiter_id)
    if profile.twin_fidelity:
        return profile.twin_fidelity
    from src.pipeline.hr.recruiter_twin_fidelity import recompute_and_store_fidelity  # noqa: PLC0415
    return recompute_and_store_fidelity(recruiter_id, tenant_id=tenant_id).to_dict()


@hr_router.post("/recruiter-persona/fidelity/recompute")
async def recompute_recruiter_twin_fidelity(
    authorization:  Optional[str] = Header(default=None),
    x_recruiter_id: Optional[str] = Header(default=None),
):
    """Recompute the Twin Fidelity report from current recorded events and cache it."""
    recruiter_id, tenant_id = _resolve_auth(authorization, x_recruiter_id)
    from src.pipeline.hr.recruiter_twin_fidelity import recompute_and_store_fidelity  # noqa: PLC0415
    return recompute_and_store_fidelity(recruiter_id, tenant_id=tenant_id).to_dict()


# ── Recruiter Digital Twin — Persona / Weight Learning (Phase 1) ─────────────
#
# Informational only — `weight_overrides` is NOT consulted by
# ats_scoring.score_candidate() or recruiter_twin_fidelity.py. See
# recruiter_weight_learning.py for the full guardrail rationale. Stored
# separately from RecruiterProfile (recruiter_persona_store.py).

@hr_router.get("/recruiter-persona/me")
async def get_recruiter_persona(
    authorization:  Optional[str] = Header(default=None),
    x_recruiter_id: Optional[str] = Header(default=None),
):
    """Return the cached Recruiter Persona (weight learning), computing one if none cached yet."""
    recruiter_id, tenant_id = _resolve_auth(authorization, x_recruiter_id)
    from src.pipeline.hr.recruiter_persona_store import load_persona  # noqa: PLC0415
    persona = load_persona(recruiter_id, tenant_id=tenant_id)
    if persona.generated_at:
        return asdict(persona)
    from src.pipeline.hr.recruiter_weight_learning import compute_recruiter_persona  # noqa: PLC0415
    return asdict(compute_recruiter_persona(recruiter_id, tenant_id=tenant_id))


@hr_router.post("/recruiter-persona/recompute")
async def recompute_recruiter_persona(
    authorization:  Optional[str] = Header(default=None),
    x_recruiter_id: Optional[str] = Header(default=None),
):
    """Recompute the Recruiter Persona (learned weights) from current recorded events and cache it."""
    recruiter_id, tenant_id = _resolve_auth(authorization, x_recruiter_id)
    from src.pipeline.hr.recruiter_weight_learning import compute_recruiter_persona  # noqa: PLC0415
    return asdict(compute_recruiter_persona(recruiter_id, tenant_id=tenant_id))


# ── n8n tenant configuration endpoints ───────────────────────────────────────

class N8nConfigRequest(BaseModel):
    enabled:                  bool   = False
    candidate_intake_webhook: str    = ""
    email_workflow_webhook:   str    = ""
    webhook_secret:           str    = ""
    mode:                     str    = "shared"


@hr_router.get("/n8n/config")
async def get_n8n_config(
    authorization:  Optional[str] = Header(default=None),
    x_recruiter_id: Optional[str] = Header(default=None),
):
    """Return the current n8n integration config for this tenant."""
    _, tenant_id = _resolve_auth(authorization, x_recruiter_id)
    from src.pipeline.hr.tenant_store import load_tenant  # noqa: PLC0415
    tenant = load_tenant(tenant_id)
    cfg    = tenant.n8n_config
    return {
        "tenant_id":                tenant_id,
        "enabled":                  cfg.get("enabled", False),
        "candidate_intake_webhook": cfg.get("candidate_intake_webhook", ""),
        "email_workflow_webhook":   cfg.get("email_workflow_webhook", ""),
        "webhook_secret_set":       bool(cfg.get("webhook_secret", "")),
        "mode":                     cfg.get("mode", "shared"),
    }


@hr_router.put("/n8n/config")
async def update_n8n_config(
    body:           N8nConfigRequest,
    authorization:  Optional[str] = Header(default=None),
    x_recruiter_id: Optional[str] = Header(default=None),
):
    """Persist per-tenant n8n webhook configuration."""
    _, tenant_id = _resolve_auth(authorization, x_recruiter_id)
    from src.pipeline.hr.tenant_store import update_n8n_config  # noqa: PLC0415
    tenant = update_n8n_config(
        tenant_id,
        {
            "enabled":                  body.enabled,
            "candidate_intake_webhook": body.candidate_intake_webhook,
            "email_workflow_webhook":   body.email_workflow_webhook,
            "webhook_secret":           body.webhook_secret,
            "mode":                     body.mode,
        },
    )
    cfg = tenant.n8n_config
    print(
        f"DEBUG: N8N_TENANT_CONFIG_UPDATED tenant_id={tenant_id!r} enabled={cfg.get('enabled')}",
        flush=True,
    )
    return {
        "status":                   "ok",
        "tenant_id":                tenant_id,
        "enabled":                  cfg.get("enabled", False),
        "candidate_intake_webhook": cfg.get("candidate_intake_webhook", ""),
        "email_workflow_webhook":   cfg.get("email_workflow_webhook", ""),
        "webhook_secret_set":       bool(cfg.get("webhook_secret", "")),
        "mode":                     cfg.get("mode", "shared"),
    }


@hr_router.post("/n8n/test")
async def test_n8n_connection(
    authorization:  Optional[str] = Header(default=None),
    x_recruiter_id: Optional[str] = Header(default=None),
):
    """
    Send a test ping to the tenant's candidate_intake_webhook URL.
    Returns { reachable: bool, status_code: int | None }.
    """
    import urllib.request, urllib.error  # noqa: PLC0415
    _, tenant_id = _resolve_auth(authorization, x_recruiter_id)
    from src.pipeline.hr.tenant_store import load_tenant  # noqa: PLC0415
    tenant = load_tenant(tenant_id)
    url    = tenant.n8n_config.get("candidate_intake_webhook", "")
    if not url:
        return {"reachable": False, "status_code": None, "error": "Webhook URL yapılandırılmamış."}
    try:
        import json as _json  # noqa: PLC0415
        test_payload = _json.dumps({"action_type": "ping", "tenant_id": tenant_id}).encode()
        req  = urllib.request.Request(url, data=test_payload,
                                      headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=5) as resp:
            return {"reachable": True, "status_code": resp.getcode()}
    except urllib.error.URLError as exc:
        return {"reachable": False, "status_code": None, "error": str(exc.reason)}
    except Exception as exc:
        return {"reachable": False, "status_code": None, "error": str(exc)}


# ── Personalization endpoints ─────────────────────────────────────────────────
#
# Phase 1: store & retrieve.
# Phase 2: inject into HR agent prompts.

class CompanyProfileRequest(BaseModel):
    company_name:         Optional[str]        = None
    hiring_criteria:      Optional[List[str]]  = None
    preferred_email_tone: Optional[str]        = None
    remote_work_policy:   Optional[str]        = None
    interview_process:    Optional[str]        = None
    scoring_weights:      Optional[dict]       = None


class RecruiterPrefsRequest(BaseModel):
    preferred_language:      Optional[str] = None
    preferred_response_style: Optional[str] = None
    email_signature:         Optional[str] = None
    favorite_role_focus:     Optional[str] = None


@hr_router.get("/personalization/company")
async def get_company_profile(
    authorization:  Optional[str] = Header(default=None),
    x_recruiter_id: Optional[str] = Header(default=None),
):
    """Return the company hiring profile for the authenticated tenant."""
    _, tenant_id = _resolve_auth(authorization, x_recruiter_id)
    from src.pipeline.hr.personalization_store import load_company_profile  # noqa: PLC0415
    return load_company_profile(tenant_id)


@hr_router.put("/personalization/company")
async def update_company_profile(
    body:           CompanyProfileRequest,
    authorization:  Optional[str] = Header(default=None),
    x_recruiter_id: Optional[str] = Header(default=None),
):
    """Persist company hiring profile settings (partial update supported)."""
    _, tenant_id = _resolve_auth(authorization, x_recruiter_id)
    from src.pipeline.hr.personalization_store import save_company_profile  # noqa: PLC0415
    updates = {k: v for k, v in body.model_dump().items() if v is not None}
    return save_company_profile(tenant_id, updates)


@hr_router.get("/personalization/recruiter")
async def get_recruiter_prefs(
    authorization:  Optional[str] = Header(default=None),
    x_recruiter_id: Optional[str] = Header(default=None),
):
    """Return per-recruiter UX preferences."""
    recruiter_id, _ = _resolve_auth(authorization, x_recruiter_id)
    from src.pipeline.hr.personalization_store import load_recruiter_prefs  # noqa: PLC0415
    return load_recruiter_prefs(recruiter_id)


@hr_router.put("/personalization/recruiter")
async def update_recruiter_prefs(
    body:           RecruiterPrefsRequest,
    authorization:  Optional[str] = Header(default=None),
    x_recruiter_id: Optional[str] = Header(default=None),
):
    """Persist per-recruiter UX preferences (partial update supported)."""
    recruiter_id, _ = _resolve_auth(authorization, x_recruiter_id)
    from src.pipeline.hr.personalization_store import save_recruiter_prefs  # noqa: PLC0415
    updates = {k: v for k, v in body.model_dump().items() if v is not None}
    return save_recruiter_prefs(recruiter_id, updates)


@hr_router.get("/personalization/candidate/{candidate_id}")
async def get_candidate_memory(
    candidate_id:   str,
    authorization:  Optional[str] = Header(default=None),
    x_recruiter_id: Optional[str] = Header(default=None),
):
    """Return the persistent memory for a candidate (notes, evaluations, reviews)."""
    _, tenant_id = _resolve_auth(authorization, x_recruiter_id)
    from src.pipeline.hr.personalization_store import load_candidate_memory  # noqa: PLC0415
    return load_candidate_memory(candidate_id, tenant_id=tenant_id)


class CandidateNoteRequest(BaseModel):
    note: str


@hr_router.post("/personalization/candidate/{candidate_id}/note")
async def add_candidate_note_endpoint(
    candidate_id:   str,
    body:           CandidateNoteRequest,
    authorization:  Optional[str] = Header(default=None),
    x_recruiter_id: Optional[str] = Header(default=None),
):
    """Append a free-text note to a candidate's persistent memory."""
    _, tenant_id = _resolve_auth(authorization, x_recruiter_id)
    from src.pipeline.hr.personalization_store import add_candidate_note  # noqa: PLC0415
    return add_candidate_note(candidate_id, body.note, tenant_id=tenant_id)


# ── Recruiter domain feature endpoints ───────────────────────────────────────
#
# Each of the six specialist modules is wired here as a standalone REST
# endpoint.  The recruiter always supplies a candidate_id so we can fetch
# the ATS record and pass it directly to the module.
#
# LLM helper — single-arg callable that all six modules expect.

import os as _os  # noqa: E402

def _make_llm_fn():
    """Return a (prompt: str) -> str callable backed by the project Ollama instance."""
    from ollama import chat as _chat  # noqa: PLC0415
    _model = _os.environ.get("OLLAMA_MODEL", "llama3.2")

    def _call(prompt: str) -> str:
        resp = _chat(model=_model, messages=[{"role": "user", "content": prompt}])
        return resp.message.content.strip()

    return _call


def _get_ats_or_404(candidate_id: str, tenant_id: str) -> dict:
    from src.pipeline.hr.ats_store import get_candidate as _ats_get  # noqa: PLC0415
    record = _ats_get(candidate_id, tenant_id=tenant_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Candidate not found.")
    return record


# ── Interview Question Package ────────────────────────────────────────────────
# Generates a structured, persisted Interview Question Package per candidate by
# reusing the existing isolated CV-interview prompt/gate (see
# interview_package_generator.py). Stored on the ATS candidate record as
# `interview_package` — additive only, never read by ATS scoring/ranking.

class InterviewPackageRequest(BaseModel):
    job_context: Optional[str] = ""


def _build_interview_package(candidate_data: dict, recruiter_id: str, tenant_id: str, job_context: str = "") -> dict:
    from src.pipeline.hr.interview_package_generator import generate_interview_package  # noqa: PLC0415
    from src.pipeline.hr.recruiter_profile_store import load_profile, build_profile_summary  # noqa: PLC0415

    cv_text = candidate_data.get("cv_text", "")
    job_id  = candidate_data.get("job_id", "")
    job_title = job_context
    if not job_title and job_id:
        from src.pipeline.hr.job_package_store import get_package  # noqa: PLC0415
        pkg = get_package(recruiter_id, job_id)
        if pkg:
            job_title = pkg.title

    profile = load_profile(recruiter_id)
    package = generate_interview_package(
        candidate_id=candidate_data["candidate_id"],
        cv_text=cv_text,
        job_id=job_id,
        job_title=job_title,
        profile_summary=build_profile_summary(profile),
    )
    return package


# ── GET /api/hr/ats/candidates/{candidate_id}/twin-analysis ──────────────────
# Recruiter Twin Candidate Screen orchestration: computes (and persists) the
# Twin recommendation, best-matching job package, and — if the recommendation
# is INTERVIEW/ACCEPT — auto-generates the interview question package and
# scorecard. Reuses twin_decision_engine, job_package_matching.recommend_package,
# and the existing _build_interview_package / interview_scorecard generators;
# never duplicates that logic. Idempotent: interview_package/scorecard are
# only generated once per candidate (subsequent calls return the cached
# versions), but twin_decision/package_recommendation are recomputed every
# call since they're cheap and may change as recruiter feedback accrues.

@hr_router.get("/ats/candidates/{candidate_id}/twin-analysis")
async def get_twin_analysis(
    candidate_id:   str,
    authorization:  Optional[str] = Header(default=None),
    x_recruiter_id: Optional[str] = Header(default=None),
):
    from src.pipeline.hr.ats_store import update_candidate as _ats_upd  # noqa: PLC0415
    from src.pipeline.hr.twin_decision_engine import evaluate_candidate  # noqa: PLC0415
    from src.pipeline.hr.job_package_matching import recommend_package  # noqa: PLC0415
    from src.pipeline.hr.job_package_store import load_packages  # noqa: PLC0415

    recruiter_id, tenant_id = _resolve_auth(authorization, x_recruiter_id)
    record = _get_ats_or_404(candidate_id, tenant_id)

    twin_decision = evaluate_candidate(record, recruiter_id, tenant_id)
    twin_dict = twin_decision.to_dict()

    packages = load_packages(recruiter_id)
    package_recommendation = None
    if packages:
        report = recommend_package(
            candidate_data=record,
            packages=[asdict(p) for p in packages],
            cv_text=record.get("cv_text", ""),
            llm_call_fn=_make_llm_fn(),
        )
        if report is not None:
            package_recommendation = report.to_dict()

    updates = {"twin_decision": twin_dict}
    if package_recommendation is not None:
        updates["package_recommendation"] = package_recommendation

    interview_package = record.get("interview_package")
    scorecard = record.get("scorecard")

    if twin_decision.recommendation in ("INTERVIEW", "ACCEPT") and record.get("cv_text"):
        job_context = (package_recommendation or {}).get("job_title", "")

        if not interview_package:
            try:
                interview_package = _build_interview_package(record, recruiter_id, tenant_id, job_context)
                updates["interview_package"] = interview_package
            except Exception as exc:
                print(f"DEBUG: TWIN_AUTO_INTERVIEW_PACKAGE_FAILED candidate={candidate_id!r} err={exc!r}", flush=True)

        if interview_package and not scorecard:
            try:
                from src.pipeline.hr.interview_scorecard import generate_scorecard  # noqa: PLC0415
                sc = generate_scorecard(
                    interview_questions_text=interview_package.get("raw_markdown", ""),
                    candidate_id=candidate_id,
                    candidate_name=record.get("name", "Aday"),
                    package_id=(package_recommendation or {}).get("package_id", ""),
                    job_context=job_context,
                    llm_call_fn=_make_llm_fn(),
                )
                scorecard = sc.to_dict()
                updates["scorecard"] = scorecard
            except Exception as exc:
                print(f"DEBUG: TWIN_AUTO_SCORECARD_FAILED candidate={candidate_id!r} err={exc!r}", flush=True)

    updated = _ats_upd(candidate_id, tenant_id=tenant_id, **updates) or record

    return {
        "candidate":               updated,
        "twin_decision":           twin_dict,
        "package_recommendation":  package_recommendation,
        "interview_package":       updated.get("interview_package"),
        "scorecard":               updated.get("scorecard"),
    }


@hr_router.get("/ats/candidates/{candidate_id}/interview-package")
async def get_interview_package_endpoint(
    candidate_id:   str,
    authorization:  Optional[str] = Header(default=None),
    x_recruiter_id: Optional[str] = Header(default=None),
):
    """Return the persisted Interview Question Package for a candidate, if any."""
    _, tenant_id = _resolve_auth(authorization, x_recruiter_id)
    candidate_data = _get_ats_or_404(candidate_id, tenant_id)
    package = candidate_data.get("interview_package")
    if not package:
        raise HTTPException(status_code=404, detail="No interview package generated yet.")
    return package


@hr_router.post("/ats/candidates/{candidate_id}/interview-package")
async def generate_interview_package_endpoint(
    candidate_id:   str,
    body:           InterviewPackageRequest,
    authorization:  Optional[str] = Header(default=None),
    x_recruiter_id: Optional[str] = Header(default=None),
):
    """Generate (or regenerate) the Interview Question Package for a candidate.

    Reuses the candidate's persisted cv_text and job package context. Always
    overwrites any previously generated package — regeneration is allowed.
    """
    from src.pipeline.hr.ats_store import update_candidate as _ats_upd  # noqa: PLC0415

    recruiter_id, tenant_id = _resolve_auth(authorization, x_recruiter_id)
    candidate_data = _get_ats_or_404(candidate_id, tenant_id)

    if not candidate_data.get("cv_text"):
        raise HTTPException(status_code=400, detail="Candidate has no stored CV text to generate questions from.")

    package = _build_interview_package(candidate_data, recruiter_id, tenant_id, body.job_context or "")
    updated = _ats_upd(candidate_id, tenant_id=tenant_id, interview_package=package)
    return (updated or candidate_data).get("interview_package", package)


# ── POST /api/hr/ats/candidates/{candidate_id}/interview-evaluation ──────────

class InterviewEvaluationRequest(BaseModel):
    recruiter_notes: str
    job_context:     Optional[str]       = ""
    panel_members:   Optional[List[str]] = None


@hr_router.post("/ats/candidates/{candidate_id}/interview-evaluation")
async def run_interview_evaluation_endpoint(
    candidate_id:   str,
    body:           InterviewEvaluationRequest,
    authorization:  Optional[str] = Header(default=None),
    x_recruiter_id: Optional[str] = Header(default=None),
):
    """
    Generate a post-interview structured evaluation (7 dimensions, BARS 1–5).

    Requires recruiter_notes of at least 50 characters describing the interview.
    Returns composite_score, per-dimension ratings, strengths, development_areas,
    and a three-value recommendation (proceed_to_next_round / recruiter_review_required
    / not_currently_recommended).  Output is validated by the domain supervisor.
    """
    recruiter_id, tenant_id = _resolve_auth(authorization, x_recruiter_id)
    candidate_data = _get_ats_or_404(candidate_id, tenant_id)

    from src.pipeline.hr.interview_evaluation import (  # noqa: PLC0415
        run_interview_evaluation, save_evaluation,
    )
    try:
        result = run_interview_evaluation(
            recruiter_notes = body.recruiter_notes,
            candidate_data  = candidate_data,
            evaluator_id    = recruiter_id,
            job_context     = body.job_context or "",
            panel_members   = body.panel_members,
            llm_call_fn     = _make_llm_fn(),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    save_evaluation(result, tenant_id)

    # ── Footprint (B.2.2): raw evaluation-event capture ───────────────────────
    # Records the literal strengths/weaknesses/recommendation produced by the
    # (human-supervised) evaluation flow exactly as-is — no derived
    # "communication style" or personality classification is stored here.
    log_evaluation_event(
        recruiter_id,
        candidate_id=result.candidate_id,
        job_id=candidate_data.get("job_id", "") or candidate_data.get("requisition_id", ""),
        job_title=candidate_data.get("job_title", "") or (body.job_context or ""),
        strengths=result.strengths,
        weaknesses=result.development_areas,
        recommendation=result.recommendation,
        candidate_score=float((candidate_data.get("scores") or {}).get("final_score", 0.0)),
    )
    return result.to_dict()


# ── POST /api/hr/ats/candidates/{candidate_id}/scorecard ─────────────────────

class ScorecardRequest(BaseModel):
    interview_questions_text: str
    package_id:               Optional[str] = ""
    job_context:              Optional[str] = ""


@hr_router.post("/ats/candidates/{candidate_id}/scorecard")
async def generate_scorecard_endpoint(
    candidate_id:   str,
    body:           ScorecardRequest,
    authorization:  Optional[str] = Header(default=None),
    x_recruiter_id: Optional[str] = Header(default=None),
):
    """
    Generate a BARS interview scorecard from an existing interview question pack.

    Pass the full interview question pack text (from the interview_questions intent or
    the /scorecard endpoint) as interview_questions_text.  Returns per-question
    1–5 anchor descriptors and listening signals for each question.
    """
    recruiter_id, tenant_id = _resolve_auth(authorization, x_recruiter_id)
    candidate_data = _get_ats_or_404(candidate_id, tenant_id)

    from src.pipeline.hr.interview_scorecard import generate_scorecard  # noqa: PLC0415
    scorecard = generate_scorecard(
        interview_questions_text = body.interview_questions_text,
        candidate_id             = candidate_id,
        candidate_name           = candidate_data.get("name", "Aday"),
        package_id               = body.package_id or "",
        job_context              = body.job_context or "",
        llm_call_fn              = _make_llm_fn(),
    )
    return scorecard.to_dict()


# ── POST /api/hr/ats/compare-candidates ──────────────────────────────────────

class CompareCandidatesRequest(BaseModel):
    candidate_ids: List[str]
    job_context:   Optional[str] = ""


@hr_router.post("/ats/compare-candidates")
async def compare_candidates_endpoint(
    body:           CompareCandidatesRequest,
    authorization:  Optional[str] = Header(default=None),
    x_recruiter_id: Optional[str] = Header(default=None),
):
    """
    Compare 2–5 candidates and produce a deterministic ranked report.

    Ranking is rule-based (no LLM hallucination risk): final_score × 60% +
    interview_score × 40% (interview score used if available).  The LLM adds
    a trade-off narrative and recruiter guidance but does not change the rank.
    """
    if len(body.candidate_ids) < 2:
        raise HTTPException(status_code=400, detail="At least 2 candidate_ids required.")
    if len(body.candidate_ids) > 5:
        raise HTTPException(status_code=400, detail="Maximum 5 candidates per comparison.")

    recruiter_id, tenant_id = _resolve_auth(authorization, x_recruiter_id)

    records = [_get_ats_or_404(cid, tenant_id) for cid in body.candidate_ids]

    from src.pipeline.hr.candidate_comparison import run_candidate_comparison  # noqa: PLC0415
    try:
        report = run_candidate_comparison(
            candidate_records = records,
            job_context       = body.job_context or "",
            llm_call_fn       = _make_llm_fn(),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return report.to_dict()


# ── POST /api/hr/ats/candidates/{candidate_id}/competency-assessment ─────────

class CompetencyAssessmentRequest(BaseModel):
    cv_text:         Optional[str] = ""
    interview_notes: Optional[str] = ""
    job_context:     Optional[str] = ""


@hr_router.post("/ats/candidates/{candidate_id}/competency-assessment")
async def run_competency_assessment_endpoint(
    candidate_id:   str,
    body:           CompetencyAssessmentRequest,
    authorization:  Optional[str] = Header(default=None),
    x_recruiter_id: Optional[str] = Header(default=None),
):
    """
    Generate an evidence-based competency profile across 7 dimensions.

    NOT a clinical or psychometric assessment.  Every output carries a mandatory
    disclaimer.  Accepts CV text and/or post-interview notes as input.
    Output includes dimension levels (Low/Medium/High), evidence statements,
    gaps, and probe areas for follow-up interviews.
    """
    recruiter_id, tenant_id = _resolve_auth(authorization, x_recruiter_id)
    candidate_data = _get_ats_or_404(candidate_id, tenant_id)

    from src.pipeline.hr.competency_assessment import run_competency_assessment  # noqa: PLC0415
    profile = run_competency_assessment(
        candidate_data  = candidate_data,
        assessor_id     = recruiter_id,
        cv_text         = body.cv_text or "",
        interview_notes = body.interview_notes or "",
        job_context     = body.job_context or "",
        llm_call_fn     = _make_llm_fn(),
    )
    return profile.to_dict()


# ── GET  /api/hr/personality-inventory/questionnaire ─────────────────────────
# ── POST /api/hr/ats/candidates/{candidate_id}/personality-inventory ─────────

@hr_router.get("/personality-inventory/questionnaire")
async def get_personality_questionnaire():
    """
    Return the 25-question workplace behaviour questionnaire structure.

    The frontend renders this to collect recruiter-proxy or self-report answers.
    Pass the collected answers to the POST endpoint to generate preference profiles.
    """
    from src.pipeline.hr.personality_inventory import get_questionnaire  # noqa: PLC0415
    return get_questionnaire()


class PersonalityInventoryRequest(BaseModel):
    answers:         dict
    completion_mode: Optional[str] = "recruiter_proxy"   # self_report | recruiter_proxy | interview_guide
    job_context:     Optional[str] = ""


@hr_router.post("/ats/candidates/{candidate_id}/personality-inventory")
async def analyse_personality_inventory_endpoint(
    candidate_id:   str,
    body:           PersonalityInventoryRequest,
    authorization:  Optional[str] = Header(default=None),
    x_recruiter_id: Optional[str] = Header(default=None),
):
    """
    Analyse questionnaire answers and generate five workplace preference profiles.

    NOT MBTI.  Does NOT produce personality types.  Outputs preference labels
    (e.g. "Doğrudan İletişimci") with recruiter insights and a mandatory disclaimer.
    Supervisor gate blocks forbidden personality-type labels and non-compliant insights.
    """
    recruiter_id, tenant_id = _resolve_auth(authorization, x_recruiter_id)
    candidate_data = _get_ats_or_404(candidate_id, tenant_id)

    from src.pipeline.hr.personality_inventory import analyse_responses  # noqa: PLC0415
    result = analyse_responses(
        answers         = body.answers,
        candidate_data  = candidate_data,
        completed_by    = recruiter_id,
        completion_mode = body.completion_mode or "recruiter_proxy",
        job_context     = body.job_context or "",
        llm_call_fn     = _make_llm_fn(),
    )
    return result.to_dict()


# ── POST /api/hr/ats/candidates/{candidate_id}/job-match ─────────────────────

class JobMatchRequest(BaseModel):
    package_id: str
    cv_text:    Optional[str] = ""


@hr_router.post("/ats/candidates/{candidate_id}/job-match")
async def run_job_match_endpoint(
    candidate_id:   str,
    body:           JobMatchRequest,
    authorization:  Optional[str] = Header(default=None),
    x_recruiter_id: Optional[str] = Header(default=None),
):
    """
    Match a candidate against a job package.

    Deterministic: required-skills coverage %, experience alignment, seniority match.
    LLM adds strength areas, risk areas, and a role-fit narrative but does not
    change the recommendation.  Recommendation: proceed_to_screening | review_needed
    | likely_misaligned.
    """
    recruiter_id, tenant_id = _resolve_auth(authorization, x_recruiter_id)
    candidate_data = _get_ats_or_404(candidate_id, tenant_id)

    pkg = get_package(recruiter_id, body.package_id)
    if pkg is None:
        raise HTTPException(status_code=404, detail=f"Job package '{body.package_id}' not found.")

    from src.pipeline.hr.job_package_matching import run_job_match  # noqa: PLC0415
    report = run_job_match(
        candidate_data = candidate_data,
        package_data   = asdict(pkg),
        cv_text        = body.cv_text or "",
        llm_call_fn    = _make_llm_fn(),
    )
    return report.to_dict()
