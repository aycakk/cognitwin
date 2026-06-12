"""pipeline/hr/audit_logger.py — Immutable audit trail for HR agent actions.

Each HR action is appended to a JSONL file (one JSON object per line).
JSONL is append-only, human-readable, and trivially parseable.

Storage: data/hr_profiles/audit_<recruiter_id>.jsonl
"""
from __future__ import annotations

import json
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_DATA_DIR = Path("data/hr_profiles")
_lock = threading.Lock()


def _audit_path(recruiter_id: str) -> Path:
    return _DATA_DIR / f"audit_{recruiter_id}.jsonl"


def _ensure_dir() -> None:
    _DATA_DIR.mkdir(parents=True, exist_ok=True)


def log_action(
    recruiter_id: str,
    action: str,
    session_id: str = "",
    details: dict[str, Any] | None = None,
    token_cost: int = 0,
    token_remaining: int = 0,
    result_summary: str = "",
) -> None:
    """Append one audit record.  Never raises — failures are logged and swallowed."""
    _ensure_dir()
    entry = {
        "ts":              datetime.now(timezone.utc).isoformat(),
        "recruiter_id":    recruiter_id,
        "session_id":      session_id,
        "action":          action,
        "token_cost":      token_cost,
        "token_remaining": token_remaining,
        "result_summary":  result_summary[:200],
        "details":         details or {},
    }
    try:
        with _lock:
            with open(_audit_path(recruiter_id), "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception as exc:
        logger.error("audit write failed: %s", exc)


def read_audit_tail(recruiter_id: str, n: int = 20) -> list[dict]:
    """Return the last n audit entries for a recruiter (for transparency reports)."""
    path = _audit_path(recruiter_id)
    if not path.exists():
        return []
    try:
        lines = path.read_text(encoding="utf-8").strip().splitlines()
        tail = lines[-n:] if len(lines) >= n else lines
        return [json.loads(l) for l in tail]
    except Exception as exc:
        logger.warning("audit read failed: %s", exc)
        return []


# ── Per-recruiter scoped JSONL stores ─────────────────────────────────────────
# Stored under data/hr_profiles/<recruiter_id>/ (subdirectory per recruiter).
# Existing flat files (profile JSON, ledger JSON, audit JSONL) are unaffected.

def _recruiter_dir(recruiter_id: str) -> Path:
    d = _DATA_DIR / recruiter_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def _append_jsonl(path: Path, record: dict) -> None:
    """Append one JSON record to a JSONL file. Never raises."""
    try:
        with _lock:
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception as exc:
        logger.error("jsonl write failed (%s): %s", path, exc)


def _read_jsonl_tail(path: Path, n: int) -> list[dict]:
    """Return last n records from a JSONL file."""
    if not path.exists():
        return []
    try:
        lines = path.read_text(encoding="utf-8").strip().splitlines()
        tail = lines[-n:] if len(lines) >= n else lines
        return [json.loads(ln) for ln in tail if ln.strip()]
    except Exception as exc:
        logger.warning("jsonl read failed (%s): %s", path, exc)
        return []


def log_candidate_event(
    recruiter_id: str,
    *,
    candidate_name: str = "",
    job_title: str = "",
    decision: str = "",
    score: float = 0.0,
    action_type: str = "",
    automation_status: str = "",
    token_cost: int = 0,
    remaining_budget: int = 0,
    score_breakdown: dict[str, float] | None = None,
    twin_recommendation: str | None = None,
    twin_confidence: float | None = None,
) -> None:
    """Append one candidate evaluation record to <recruiter_id>/candidates.jsonl.

    `score_breakdown` is an optional dict of the per-dimension ATS scores
    (technical_score, experience_score, role_fit_score, communication_score,
    project_score, github_score, final_score) for the candidate at the time
    of this event. Used by recruiter_twin_fidelity.py to recompute a "twin"
    prediction; absent for events logged before this field existed.

    `twin_recommendation`/`twin_confidence` record the Recruiter Twin's
    recommendation (REJECT/SHORTLIST/INTERVIEW/ACCEPT + confidence) that was
    shown to the recruiter for this candidate, if any — lets the learning
    loop later compute agreement/override rates. Absent for events logged
    before the Twin Decision Engine existed.
    """
    record = {
        "created_at":       datetime.now(timezone.utc).isoformat(),
        "recruiter_id":     recruiter_id,
        "candidate_name":   candidate_name,
        "job_title":        job_title,
        "decision":         decision,
        "score":            score,
        "action_type":      action_type,
        "automation_status": automation_status,
        "token_cost":       token_cost,
        "remaining_budget": remaining_budget,
        "score_breakdown":  score_breakdown,
        "twin_recommendation": twin_recommendation,
        "twin_confidence":  twin_confidence,
    }
    path = _recruiter_dir(recruiter_id) / "candidates.jsonl"
    _append_jsonl(path, record)


def log_automation_event(
    recruiter_id: str,
    *,
    action_type: str = "",
    candidate_name: str = "",
    job_title: str = "",
    status: str = "",
    n8n_status: str = "",
) -> None:
    """Append one n8n automation dispatch record to <recruiter_id>/automation_log.jsonl."""
    record = {
        "created_at":     datetime.now(timezone.utc).isoformat(),
        "recruiter_id":   recruiter_id,
        "action_type":    action_type,
        "candidate_name": candidate_name,
        "job_title":      job_title,
        "status":         status,
        "n8n_status":     n8n_status,
    }
    path = _recruiter_dir(recruiter_id) / "automation_log.jsonl"
    _append_jsonl(path, record)


def read_candidate_events(recruiter_id: str, n: int = 50) -> list[dict]:
    """Return the last n candidate events for a recruiter."""
    path = _recruiter_dir(recruiter_id) / "candidates.jsonl"
    return _read_jsonl_tail(path, n)


def read_recruiter_feedback_events(recruiter_id: str, n: int = 500) -> list[dict]:
    """Return the last n recruiter-confirmed feedback events (decision + score)."""
    events = _read_jsonl_tail(_recruiter_dir(recruiter_id) / "candidates.jsonl", n)
    return [e for e in events if e.get("action_type") == "recruiter_feedback"]


def read_automation_events(recruiter_id: str, n: int = 50) -> list[dict]:
    """Return the last n automation events for a recruiter."""
    path = _recruiter_dir(recruiter_id) / "automation_log.jsonl"
    return _read_jsonl_tail(path, n)


# ── Phase B.2 — Digital Footprint raw-event stores ───────────────────────────
#
# Philosophy (binding for every function below): STORE RAW FACTS, NOT
# INTERPRETATIONS. e.g. {email_length: 420, contains_next_steps: true} is
# correct; {tone: "warm"} is not. Tone/style/ratio classifications are
# computed later, deterministically, by footprint_engine — never here.
#
# Every event additionally carries `job_id` / `job_title` (and, where known,
# `candidate_score`) because recruiter behavior is role-dependent: mixing a
# Backend-shortlist pattern with an HR-Specialist-shortlist pattern would
# corrupt any future per-role footprint analysis.
#
# All four stores reuse the exact same _recruiter_dir / _append_jsonl /
# _read_jsonl_tail helpers as log_candidate_event — no parallel storage
# format is introduced.

def log_communication_event(
    recruiter_id: str,
    *,
    candidate_id: str = "",
    candidate_name: str = "",
    job_id: str = "",
    job_title: str = "",
    email_type: str = "",
    email_length: int = 0,
    contains_greeting: bool = False,
    contains_next_steps: bool = False,
    contains_schedule: bool = False,
    contains_feedback: bool = False,
    candidate_score: float = 0.0,
) -> None:
    """Append one raw communication-event record to <recruiter_id>/communication_events.jsonl.

    Stores only observable facts about the message that was sent (its type,
    length, and the presence/absence of certain content markers). It does
    NOT store any inferred tone or personality reading — those are computed
    later by footprint_engine from these raw facts.
    """
    record = {
        "created_at":          datetime.now(timezone.utc).isoformat(),
        "recruiter_id":        recruiter_id,
        "candidate_id":        candidate_id,
        "candidate_name":      candidate_name,
        "job_id":              job_id,
        "job_title":           job_title,
        "email_type":          email_type,
        "email_length":        email_length,
        "contains_greeting":   bool(contains_greeting),
        "contains_next_steps": bool(contains_next_steps),
        "contains_schedule":   bool(contains_schedule),
        "contains_feedback":   bool(contains_feedback),
        "candidate_score":     candidate_score,
        "timestamp":           datetime.now(timezone.utc).isoformat(),
    }
    path = _recruiter_dir(recruiter_id) / "communication_events.jsonl"
    _append_jsonl(path, record)


def log_interview_event(
    recruiter_id: str,
    *,
    candidate_id: str = "",
    job_id: str = "",
    job_title: str = "",
    generated_questions: list[str] | None = None,
    candidate_score: float = 0.0,
) -> None:
    """Append one raw interview-event record to <recruiter_id>/interview_events.jsonl.

    Stores the literal generated question list and its count. It does NOT
    store any technical/behavioral/STAR ratio — those are computed later by
    footprint_engine by re-reading `generated_questions`.
    """
    questions = list(generated_questions or [])
    record = {
        "created_at":          datetime.now(timezone.utc).isoformat(),
        "recruiter_id":        recruiter_id,
        "candidate_id":        candidate_id,
        "job_id":              job_id,
        "job_title":           job_title,
        "generated_questions": questions,
        "question_count":      len(questions),
        "candidate_score":     candidate_score,
        "timestamp":           datetime.now(timezone.utc).isoformat(),
    }
    path = _recruiter_dir(recruiter_id) / "interview_events.jsonl"
    _append_jsonl(path, record)


def log_evaluation_event(
    recruiter_id: str,
    *,
    candidate_id: str = "",
    job_id: str = "",
    job_title: str = "",
    strengths: list[str] | None = None,
    weaknesses: list[str] | None = None,
    recommendation: str = "",
    candidate_score: float = 0.0,
) -> None:
    """Append one raw evaluation-event record to <recruiter_id>/evaluation_events.jsonl.

    Stores the literal strengths/weaknesses lists and the chosen
    recommendation label exactly as produced by the (human-supervised)
    evaluation flow — no derived "communication style" classification.
    """
    record = {
        "created_at":      datetime.now(timezone.utc).isoformat(),
        "recruiter_id":    recruiter_id,
        "candidate_id":    candidate_id,
        "job_id":          job_id,
        "job_title":       job_title,
        "strengths":       list(strengths or []),
        "weaknesses":      list(weaknesses or []),
        "recommendation":  recommendation,
        "candidate_score": candidate_score,
        "timestamp":       datetime.now(timezone.utc).isoformat(),
    }
    path = _recruiter_dir(recruiter_id) / "evaluation_events.jsonl"
    _append_jsonl(path, record)


def log_pipeline_event(
    recruiter_id: str,
    *,
    candidate_id: str = "",
    candidate_name: str = "",
    job_id: str = "",
    job_title: str = "",
    from_stage: str = "",
    to_stage: str = "",
    candidate_score: float = 0.0,
) -> None:
    """Append one raw pipeline-transition record to <recruiter_id>/pipeline_events.jsonl.

    Stores only the raw from→to stage transition and its timestamp. This is
    deliberately the minimum needed to later (deterministically) compute
    time-in-stage durations and bottleneck statistics — no bottleneck
    judgment is made here.
    """
    record = {
        "created_at":      datetime.now(timezone.utc).isoformat(),
        "recruiter_id":    recruiter_id,
        "candidate_id":    candidate_id,
        "candidate_name":  candidate_name,
        "job_id":          job_id,
        "job_title":       job_title,
        "from_stage":      from_stage,
        "to_stage":        to_stage,
        "candidate_score": candidate_score,
        "timestamp":       datetime.now(timezone.utc).isoformat(),
    }
    path = _recruiter_dir(recruiter_id) / "pipeline_events.jsonl"
    _append_jsonl(path, record)


def read_communication_events(recruiter_id: str, n: int = 50) -> list[dict]:
    """Return the last n communication events for a recruiter."""
    return _read_jsonl_tail(_recruiter_dir(recruiter_id) / "communication_events.jsonl", n)


def read_interview_events(recruiter_id: str, n: int = 50) -> list[dict]:
    """Return the last n interview events for a recruiter."""
    return _read_jsonl_tail(_recruiter_dir(recruiter_id) / "interview_events.jsonl", n)


def read_evaluation_events(recruiter_id: str, n: int = 50) -> list[dict]:
    """Return the last n evaluation events for a recruiter."""
    return _read_jsonl_tail(_recruiter_dir(recruiter_id) / "evaluation_events.jsonl", n)


def read_pipeline_events(recruiter_id: str, n: int = 50) -> list[dict]:
    """Return the last n pipeline-transition events for a recruiter."""
    return _read_jsonl_tail(_recruiter_dir(recruiter_id) / "pipeline_events.jsonl", n)


def read_tool_usage_events(recruiter_id: str, n: int = 200) -> list[dict]:
    """Derive tool-usage events from the existing audit trail — no new store.

    Per the Phase B.2 spec: "Prefer deriving tool usage from audit logs. Do
    NOT create tool_usage_events.jsonl unless absolutely required." Every
    token-costed agent action is already appended to audit_<recruiter_id>.jsonl
    by log_action(); we simply read that full trail and keep the entries whose
    `action` is a known billable tool (i.e. present in TOKEN_ACTION_COSTS),
    normalizing the field names to the footprint-engine-friendly shape.
    """
    from src.pipeline.hr.hr_schemas import TOKEN_ACTION_COSTS

    path = _audit_path(recruiter_id)
    if not path.exists():
        return []
    try:
        lines = path.read_text(encoding="utf-8").strip().splitlines()
    except Exception as exc:
        logger.warning("audit read failed (%s): %s", path, exc)
        return []

    events: list[dict] = []
    for line in lines:
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except Exception:
            continue
        action = entry.get("action", "")
        if action not in TOKEN_ACTION_COSTS:
            continue
        events.append({
            "created_at":   entry.get("ts", ""),
            "recruiter_id": entry.get("recruiter_id", recruiter_id),
            "session_id":   entry.get("session_id", ""),
            "tool_name":    action,
            "token_cost":   entry.get("token_cost", 0),
            "timestamp":    entry.get("ts", ""),
        })

    return events[-n:] if len(events) > n else events
