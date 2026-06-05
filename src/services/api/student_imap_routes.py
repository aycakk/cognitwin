"""services/api/student_imap_routes.py — school mailbox (IMAP) endpoints.

Additive connector so the Student Agent can read a NON-Google mailbox
(e.g. Office 365) and feed the SAME academic-task pipeline as Gmail. No new
agent, no new orchestration — the only thing that changes vs the Google path
is the "read mail" step (ImapTool instead of GmailTool). Extraction, profile
merge, ChromaDB footprint, dashboard, and procrastination are all reused.

Endpoints
---------
  POST /api/student/agent/imap/config       → save host/port/email/password
  GET  /api/student/agent/imap/status        → {configured, email, host, last_sync}
  POST /api/student/agent/imap/test          → verify login without syncing
  POST /api/student/agent/imap/disconnect     → forget stored credentials
  POST /api/student/agent/imap/sync           → read 6mo → extract → store
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from src.auth import imap_store
from src.services.api import student_profile_store

logger = logging.getLogger(__name__)

student_imap_router = APIRouter()


class ImapConfigRequest(BaseModel):
    email: str = Field(..., min_length=3)
    password: str = Field(..., min_length=1)
    host: str = Field(default=imap_store.DEFAULT_HOST)
    port: int = Field(default=imap_store.DEFAULT_PORT, ge=1, le=65535)


class ImapSyncRequest(BaseModel):
    months: int = Field(default=6, ge=1, le=24)
    max_results: int = Field(default=200, ge=1, le=500)
    use_llm: bool = True


@student_imap_router.post("/api/student/agent/imap/config")
async def imap_save_config(req: ImapConfigRequest) -> dict[str, Any]:
    imap_store.save_account(
        email=req.email.strip(), password=req.password,
        host=req.host.strip() or imap_store.DEFAULT_HOST, port=req.port,
    )
    return {"ok": True, "configured": imap_store.is_configured(),
            "email": req.email.strip(), "host": req.host.strip()}


@student_imap_router.get("/api/student/agent/imap/status")
async def imap_status() -> dict[str, Any]:
    return imap_store.status()


@student_imap_router.post("/api/student/agent/imap/test")
async def imap_test() -> dict[str, Any]:
    from src.tools.imap_tool import ImapTool
    ok, detail = ImapTool().test_connection()
    return {"ok": ok, "detail": detail}


@student_imap_router.post("/api/student/agent/imap/disconnect")
async def imap_disconnect() -> dict[str, Any]:
    return {"ok": True, "disconnected": imap_store.clear_account()}


@student_imap_router.post("/api/student/agent/imap/sync")
async def imap_sync(req: ImapSyncRequest) -> dict[str, Any]:
    """Read the school mailbox, extract academic tasks, and persist them.

    Identical downstream to the Gmail sync: tasks → Lumi profile (dashboard)
    AND academic ChromaDB footprint. Only the reader differs (ImapTool).
    """
    from src.tools.imap_tool import ImapTool, ImapAuthError
    from src.ingestion.academic_email_extractor import extract_tasks_from_messages
    from src.services.api.student_live_footprint import record_live_footprint

    if not imap_store.is_configured():
        raise HTTPException(status_code=409, detail="School mailbox not configured.")

    try:
        messages = ImapTool().list_recent(months=req.months, max_results=req.max_results)
    except ImapAuthError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        logger.warning("[IMAP] read failed: %s", exc)
        raise HTTPException(status_code=502, detail=f"IMAP read failed: {exc}") from exc

    tasks = extract_tasks_from_messages(messages, use_llm=req.use_llm)
    merge_summary = student_profile_store.merge_academic_tasks(tasks)

    footprint_written = 0
    for t in tasks:
        try:
            text = (
                f"Academic {t['type']}: {t['title']}"
                + (f" (course: {t['course']})" if t.get("course") else "")
                + (f" due {t['due_date']}" if t.get("due_date") else "")
            )
            rec = record_live_footprint(
                text=text, kind="academic_task", source="imap_sync",
                occurred_at=t.get("due_date"), derived_from=t.get("email_id"),
                metadata={"type": t["type"], "course": t.get("course", ""),
                          "confidence": t.get("confidence", "low"), "mailbox": "school"},
            )
            if rec is not None:
                footprint_written += 1
        except Exception as exc:
            logger.info("[IMAP] footprint write skipped: %s", exc)

    try:
        imap_store.set_last_sync()
    except Exception as exc:
        logger.info("[IMAP] set_last_sync failed: %s", exc)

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
