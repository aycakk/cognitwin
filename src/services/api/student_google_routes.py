"""services/api/student_google_routes.py — Academic Digital Twin endpoints.

Additive Google integration for the EXISTING Student Agent — no new agent, no
new orchestration layer. Endpoints live under /api/student/agent/google/* plus
the academic dashboard and calendar-approval routes. The router is included in
app.py alongside the existing student_agent_router.

Endpoints
---------
  GET  /api/student/agent/google/connect      → consent-screen URL
  GET  /api/student/agent/google/callback      → exchange code, store tokens, redirect
  GET  /api/student/agent/google/status        → {configured, connected, scopes, last_sync}
  POST /api/student/agent/google/disconnect     → forget stored tokens
  POST /api/student/agent/google/sync           → read 6mo Gmail → extract → store
  GET  /api/student/agent/dashboard             → upcoming exams/assignments/deadlines + procrastination
  POST /api/student/agent/calendar/add          → preview+confirm calendar event for one task

Reuses:
  src.auth.google_oauth                 (OAuth flow + credentials)
  src.tools.gmail_tool.GmailTool        (read)
  src.tools.calendar_tool.CalendarTool  (write, idempotent)
  src.ingestion.academic_email_extractor (hybrid extraction)
  src.services.api.student_profile_store (task storage + dashboard)
  src.services.api.student_live_footprint.record_live_footprint (ChromaDB academic ns)
  src.services.api.procrastination       (score)
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from fastapi import APIRouter, HTTPException
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from src.auth import google_oauth
from src.services.api import student_profile_store

logger = logging.getLogger(__name__)

student_google_router = APIRouter()

# Where the callback bounces the browser back to (the portal Student Agent page).
_PORTAL_RETURN = "/student_agent.html?google=connected"
_PORTAL_RETURN_ERR = "/student_agent.html?google=error"


# ─────────────────────────────────────────────────────────────────────────────
#  Request models
# ─────────────────────────────────────────────────────────────────────────────

class SyncRequest(BaseModel):
    months: int = Field(default=6, ge=1, le=24)
    max_results: int = Field(default=200, ge=1, le=500)
    use_llm: bool = True


class CalendarAddRequest(BaseModel):
    task_id: str = Field(..., min_length=1)


class SaveConfigRequest(BaseModel):
    client_id: str = Field(..., min_length=1)
    client_secret: str = Field(..., min_length=1)
    redirect_uri: Optional[str] = None
    scopes: Optional[str] = None


# ─────────────────────────────────────────────────────────────────────────────
#  OAuth lifecycle
# ─────────────────────────────────────────────────────────────────────────────

@student_google_router.get("/api/student/agent/google/connect")
async def google_connect() -> dict[str, Any]:
    """Return the Google consent-screen URL for the UI to open."""
    try:
        return {"auth_url": google_oauth.build_auth_url()}
    except google_oauth.GoogleAuthError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@student_google_router.get("/api/student/agent/google/callback")
async def google_callback(code: Optional[str] = None, error: Optional[str] = None):
    """OAuth redirect target: exchange the code and bounce back to the portal."""
    if error or not code:
        logger.warning("[GOOGLE] callback error=%r", error)
        return RedirectResponse(url=_PORTAL_RETURN_ERR)
    try:
        google_oauth.exchange_code(code)
    except Exception as exc:
        logger.warning("[GOOGLE] token exchange failed: %s", exc)
        return RedirectResponse(url=_PORTAL_RETURN_ERR)
    return RedirectResponse(url=_PORTAL_RETURN)


@student_google_router.get("/api/student/agent/google/config")
async def google_get_config() -> dict[str, Any]:
    """Return non-secret OAuth config for the UI setup form.

    Never returns the client secret — only whether one is set. Surfaces the
    redirect_uri the user must paste into the Google Cloud Console.
    """
    cfg = google_oauth.get_config()
    return {
        "configured": google_oauth.is_configured(),
        "client_id": cfg["client_id"],          # not secret; safe to echo
        "has_client_secret": bool(cfg["client_secret"]),
        "redirect_uri": cfg["redirect_uri"],
        "scopes": cfg["scopes"],
    }


@student_google_router.post("/api/student/agent/google/config")
async def google_save_config(req: SaveConfigRequest) -> dict[str, Any]:
    """Persist OAuth Client ID/Secret entered from the UI (no .env editing).

    redirect_uri/scopes default to the current resolved values when omitted.
    """
    from src.auth import google_token_store
    current = google_oauth.get_config()
    google_token_store.save_settings(
        client_id=req.client_id.strip(),
        client_secret=req.client_secret.strip(),
        redirect_uri=(req.redirect_uri or current["redirect_uri"]).strip(),
        scopes=(req.scopes or " ".join(current["scopes"])).strip(),
    )
    cfg = google_oauth.get_config()
    return {
        "ok": True,
        "configured": google_oauth.is_configured(),
        "redirect_uri": cfg["redirect_uri"],
    }


@student_google_router.get("/api/student/agent/google/status")
async def google_status() -> dict[str, Any]:
    return google_oauth.status()


@student_google_router.post("/api/student/agent/google/disconnect")
async def google_disconnect() -> dict[str, Any]:
    from src.auth import google_token_store
    removed = google_token_store.clear_tokens()
    return {"ok": True, "disconnected": removed}


# ─────────────────────────────────────────────────────────────────────────────
#  Sync — Gmail → extract → store (profile + ChromaDB academic footprint)
# ─────────────────────────────────────────────────────────────────────────────

@student_google_router.post("/api/student/agent/google/sync")
async def google_sync(req: SyncRequest) -> dict[str, Any]:
    """Read recent academic mail, extract tasks, and persist them.

    Dual-write: tasks go into the Lumi profile (drives the dashboard/planner)
    AND the academic ChromaDB footprint (drives retrieval/grounding).
    """
    from src.auth import google_token_store
    from src.tools.gmail_tool import GmailTool
    from src.ingestion.academic_email_extractor import extract_tasks_from_messages
    from src.services.api.student_live_footprint import record_live_footprint

    # 1) Read Gmail.
    try:
        messages = GmailTool().list_recent(months=req.months, max_results=req.max_results)
    except google_oauth.GoogleAuthError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        logger.warning("[GOOGLE] Gmail read failed: %s", exc)
        raise HTTPException(status_code=502, detail=f"Gmail read failed: {exc}") from exc

    # 2) Extract structured academic tasks (hybrid).
    tasks = extract_tasks_from_messages(messages, use_llm=req.use_llm)

    # 3) Persist into the Lumi profile (dashboard/planner source of truth).
    merge_summary = student_profile_store.merge_academic_tasks(tasks)

    # 4) Mirror each task into the academic ChromaDB footprint (dedupe inside).
    footprint_written = 0
    for t in tasks:
        try:
            text = (
                f"Academic {t['type']}: {t['title']}"
                + (f" (course: {t['course']})" if t.get("course") else "")
                + (f" due {t['due_date']}" if t.get("due_date") else "")
            )
            rec = record_live_footprint(
                text=text,
                kind="academic_task",
                source="gmail_sync",
                occurred_at=t.get("due_date"),
                derived_from=t.get("email_id"),
                metadata={"type": t["type"], "course": t.get("course", ""),
                          "confidence": t.get("confidence", "low")},
            )
            if rec is not None:
                footprint_written += 1
        except Exception as exc:
            logger.info("[GOOGLE] footprint write skipped: %s", exc)

    # 5) Stamp last sync.
    try:
        google_token_store.set_last_sync()
    except Exception as exc:
        logger.info("[GOOGLE] set_last_sync failed: %s", exc)

    by_type: dict[str, int] = {}
    for t in tasks:
        by_type[t["type"]] = by_type.get(t["type"], 0) + 1

    return {
        "ok": True,
        "emails_scanned": len(messages),
        "tasks_found": len(tasks),
        "by_type": by_type,
        "profile": merge_summary,
        "footprint_written": footprint_written,
    }


# ─────────────────────────────────────────────────────────────────────────────
#  Academic dashboard
# ─────────────────────────────────────────────────────────────────────────────

@student_google_router.post("/api/student/agent/academic/reset")
async def academic_reset() -> dict[str, Any]:
    """Wipe mail-imported academic tasks (profile + ChromaDB footprints).

    Clears tasks with source gmail/imap from the Lumi profile AND the
    academic_task live footprints from ChromaDB + the JSONL log. Seeded/demo
    items are kept. Use before re-syncing a different connected mailbox.
    """
    profile_removed = student_profile_store.clear_tasks_by_source(("gmail", "imap"))
    footprint_removed: dict[str, Any] = {}
    try:
        from src.services.api.student_live_footprint import clear_live_footprints
        footprint_removed = clear_live_footprints(kind="academic_task")
    except Exception as exc:
        logger.warning("academic reset footprint clear failed: %s", exc)
    return {"ok": True, "profile": profile_removed, "footprints": footprint_removed}


@student_google_router.get("/api/student/agent/dashboard")
async def academic_dashboard() -> dict[str, Any]:
    """Upcoming Exams / Assignments / Deadlines + procrastination score.

    Built entirely from the materialized profile — works with seeded data and
    is enriched automatically once Gmail sync has run.
    """
    from src.services.api import procrastination

    profile = student_profile_store.materialize_dates(
        student_profile_store.load_profile()
    )

    deadlines = profile.get("deadlines", []) or []

    def _upcoming(d) -> bool:
        return d.get("days_left") is not None and d["days_left"] >= 0

    def _overdue(d) -> bool:
        return d.get("days_left") is not None and d["days_left"] < 0

    upcoming_exams = [d for d in deadlines if d.get("kind") == "exam" and _upcoming(d)]
    upcoming_assignments = [d for d in deadlines if d.get("kind") == "assignment" and _upcoming(d)]
    upcoming_all = [d for d in deadlines if _upcoming(d)]
    # Past deadlines (most academic-mail archives skew past) — surfaced so the
    # dashboard isn't empty and the student can see what was imported.
    overdue = [d for d in deadlines if _overdue(d)]
    overdue.sort(key=lambda d: d["days_left"], reverse=True)  # most recent first

    return {
        "today": profile.get("today"),
        "upcoming_exams": upcoming_exams,
        "upcoming_assignments": upcoming_assignments,
        "deadlines": upcoming_all,
        "overdue": overdue,
        "pending_count": profile.get("pending_count", 0),
        "procrastination": procrastination.compute_score(profile),
        "google": google_oauth.status(),
    }


# ─────────────────────────────────────────────────────────────────────────────
#  Calendar — preview + confirm
# ─────────────────────────────────────────────────────────────────────────────

def _find_task(profile: dict, task_id: str) -> Optional[dict]:
    for coll in ("assignments", "exams"):
        for item in profile.get(coll, []) or []:
            if item.get("id") == task_id:
                return item
    return None


@student_google_router.post("/api/student/agent/calendar/add")
async def calendar_add(req: CalendarAddRequest) -> dict[str, Any]:
    """Confirm step: create/update the Google Calendar event for one task.

    The dashboard is the preview; this endpoint performs the actual write only
    when the student explicitly confirms (preview+confirm policy). Idempotent.
    """
    from src.tools.calendar_tool import CalendarTool

    profile = student_profile_store.materialize_dates(
        student_profile_store.load_profile()
    )
    task = _find_task(profile, req.task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="Task not found.")
    if not task.get("due_date"):
        raise HTTPException(status_code=400, detail="Task has no due date to schedule.")

    summary = task.get("title", "Academic task")
    course = task.get("course") or ""
    description = f"CogniTwin academic task ({task.get('kind_detected') or 'task'})"
    if course:
        description += f" — {course}"

    try:
        event = CalendarTool().upsert_event(
            task_id=req.task_id,
            summary=summary,
            start_date=str(task["due_date"])[:10],
            description=description,
        )
    except google_oauth.GoogleAuthError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        logger.warning("[GOOGLE] calendar add failed: %s", exc)
        raise HTTPException(status_code=502, detail=f"Calendar write failed: {exc}") from exc

    return {
        "ok": True,
        "task_id": req.task_id,
        "event_id": event.get("id"),
        "html_link": event.get("htmlLink"),
        "summary": summary,
        "date": str(task["due_date"])[:10],
    }
