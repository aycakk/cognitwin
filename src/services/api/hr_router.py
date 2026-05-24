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
import uuid
from dataclasses import asdict
from typing import List, Optional

from fastapi import APIRouter, File, Header, HTTPException, UploadFile
from pydantic import BaseModel

from src.core.schemas import AgentRole, AgentTask
from src.pipeline.hr.audit_logger import (
    read_audit_tail,
    log_candidate_event,
    log_automation_event,
    read_candidate_events,
    read_automation_events,
)
from src.pipeline.hr.recruiter_profile_store import load_profile, save_profile, update_preferences
from src.pipeline.hr.token_ledger import load_ledger
from src.pipeline.hr_runner import run_hr_pipeline
from src.pipeline.hr.job_package_store import save_package, load_packages, get_package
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
            session_id=session_id,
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
            session_id=session_id,
            actions=n8n_triggered,
            sub_intent=meta.get("sub_intent", ""),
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


# ── GET /api/hr/dashboard/me ──────────────────────────────────────────────────

@hr_router.get("/dashboard/me")
async def dashboard_me(
    x_recruiter_id: Optional[str] = Header(default=None),
):
    """Return token usage summary and recent activity for the caller."""
    recruiter_id = _require_recruiter_id(x_recruiter_id)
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
    x_recruiter_id: Optional[str] = Header(default=None),
):
    """Return this recruiter's candidate evaluation log."""
    recruiter_id = _require_recruiter_id(x_recruiter_id)
    return {
        "recruiter_id": recruiter_id,
        "candidates":   read_candidate_events(recruiter_id),
    }


# ── GET /api/hr/automation-history/me ────────────────────────────────────────

@hr_router.get("/automation-history/me")
async def automation_history_me(
    x_recruiter_id: Optional[str] = Header(default=None),
    n: int = 20,
):
    """Return the last n automation dispatches for this recruiter."""
    recruiter_id = _require_recruiter_id(x_recruiter_id)
    return {
        "recruiter_id":       recruiter_id,
        "automation_history": read_automation_events(recruiter_id, n=n),
    }


# ── GET /api/hr/recruiter-profile/me ─────────────────────────────────────────

@hr_router.get("/recruiter-profile/me")
async def get_recruiter_profile(
    x_recruiter_id: Optional[str] = Header(default=None),
):
    """Return the full recruiter profile."""
    recruiter_id = _require_recruiter_id(x_recruiter_id)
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
    body: ProfileUpdateRequest,
    x_recruiter_id: Optional[str] = Header(default=None),
):
    """Patch recruiter preferences and persist them."""
    recruiter_id = _require_recruiter_id(x_recruiter_id)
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
    x_recruiter_id: Optional[str] = Header(default=None),
    n: int = 20,
):
    """Return the last n audit entries for this recruiter."""
    recruiter_id = _require_recruiter_id(x_recruiter_id)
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
    x_recruiter_id: Optional[str] = Header(default=None),
):
    """Create a job package from a structured request body."""
    recruiter_id = _require_recruiter_id(x_recruiter_id)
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
    x_recruiter_id: Optional[str] = Header(default=None),
):
    """Return all active job packages for the recruiter."""
    recruiter_id = _require_recruiter_id(x_recruiter_id)
    return {"packages": [asdict(p) for p in load_packages(recruiter_id)]}


@hr_router.get("/job-packages/{package_id}")
async def get_job_package(
    package_id: str,
    x_recruiter_id: Optional[str] = Header(default=None),
):
    """Return a single job package by ID, or 404 if not found."""
    recruiter_id = _require_recruiter_id(x_recruiter_id)
    pkg = get_package(recruiter_id, package_id)
    if pkg is None:
        raise HTTPException(status_code=404, detail="Job package not found.")
    return asdict(pkg)


# ── CV upload & parsing ───────────────────────────────────────────────────────

def _extract_txt(raw: bytes) -> str:
    try:
        return raw.decode("utf-8", errors="replace")
    except Exception:
        return ""


def _extract_pdf(raw: bytes) -> str:
    try:
        import pypdf
        reader = pypdf.PdfReader(io.BytesIO(raw))
        return "\n".join(p.extract_text() or "" for p in reader.pages)
    except Exception:
        return ""


def _extract_docx(raw: bytes) -> str:
    try:
        import docx
        doc = docx.Document(io.BytesIO(raw))
        return "\n".join(p.text for p in doc.paragraphs)
    except Exception:
        return ""


_CV_META_PATTERNS = {
    "candidate_name": [r"^([A-ZÇŞÜÖĞİ][a-zçşüöğı]+(?: [A-ZÇŞÜÖĞİ][a-zçşüöğı]+)+)", r"Ad Soyad\s*[:\-]\s*(.+)"],
    "email":          [r"([a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,})"],
    "phone":          [r"(\+?\d[\d\s\-\(\)]{7,15}\d)"],
    "location":       [r"(?:Konum|Şehir|Adres)\s*[:\-]\s*(.+)", r"\b(İstanbul|Ankara|İzmir|Bursa|Antalya)\b"],
}


def _parse_cv_metadata(text: str) -> dict:
    result = {k: "" for k in _CV_META_PATTERNS}
    result["skills"] = []
    result["experience_summary"] = ""
    result["likely_position"] = ""
    for field, patterns in _CV_META_PATTERNS.items():
        for pat in patterns:
            m = re.search(pat, text, re.I | re.MULTILINE)
            if m:
                result[field] = m.group(1).strip()
                break
    return result


def _friendly_cv_error() -> dict:
    return {
        "status": "error",
        "detail": "CV dosyasından metin çıkarılamadı. Lütfen metin tabanlı bir PDF veya .docx yükleyin.",
    }


@hr_router.post("/upload-cv")
async def upload_cv(
    file: UploadFile = File(...),
    x_recruiter_id: Optional[str] = Header(default=None),
):
    """
    Accept a CV file (txt / pdf / docx), extract its text, and return
    a structured preview.  The extracted text can be pasted into a chat
    message for subsequent CV analysis by the HR agent.
    """
    _require_recruiter_id(x_recruiter_id)

    raw          = await file.read()
    size_bytes   = len(raw)
    filename     = file.filename or "unknown"
    content_type = file.content_type or ""

    if size_bytes > _MAX_CV_SIZE:
        raise HTTPException(status_code=413, detail=f"CV dosyası 10 MB sınırını aşıyor ({size_bytes} bayt).")

    ext = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
    if ext == "txt":
        extracted = _extract_txt(raw)
    elif ext == "pdf":
        extracted = _extract_pdf(raw)
    elif ext == "docx":
        extracted = _extract_docx(raw)
    else:
        extracted = ""

    extracted = (extracted or "").strip()
    if not extracted:
        return _friendly_cv_error()

    meta = _parse_cv_metadata(extracted)
    return {
        "filename":           filename,
        "size_bytes":         size_bytes,
        "content_type":       content_type,
        "extracted_text":     extracted,
        "text_preview":       extracted[:400],
        "candidate_name":     meta["candidate_name"],
        "likely_position":    meta["likely_position"],
        "email":              meta["email"],
        "phone":              meta["phone"],
        "location":           meta["location"],
        "skills":             meta["skills"],
        "experience_summary": meta["experience_summary"],
        "status":             "ok",
    }
