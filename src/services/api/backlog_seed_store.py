"""services/api/backlog_seed_store.py — in-memory registry of backlog seed jobs.

Tracks each async Discovery job started via POST /api/projects/{id}/backlog/seed.
Ephemeral — not persisted across server restarts (seed jobs are short-lived).

Pattern mirrors sprint_run_registry.py.
"""

from __future__ import annotations

import threading
from datetime import datetime, timezone
from typing import Optional


_registry: dict[str, dict] = {}
_lock: threading.Lock = threading.Lock()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def register(job_id: str, project_id: str) -> dict:
    entry = {
        "job_id":     job_id,
        "project_id": project_id,
        "status":     "running",
        "events":     [],
        "epics":      [],
        "items":      [],
        "started_at": _now(),
    }
    with _lock:
        _registry[job_id] = entry
    return entry


def get(job_id: str) -> Optional[dict]:
    with _lock:
        return _registry.get(job_id)


def append_event(job_id: str, agent: str, message: str) -> None:
    with _lock:
        entry = _registry.get(job_id)
        if entry:
            entry["events"].append({
                "agent":   agent,
                "message": message,
                "ts":      _now(),
            })


def store_epics(job_id: str, epics: list[dict]) -> None:
    """Store stakeholder needs (epics) for artifact-centric Discovery display."""
    with _lock:
        entry = _registry.get(job_id)
        if entry:
            entry["epics"] = epics


def mark_done(job_id: str, items: list[dict]) -> None:
    with _lock:
        entry = _registry.get(job_id)
        if entry:
            entry["status"] = "done"
            entry["items"]  = items


def mark_failed(job_id: str, error: str) -> None:
    with _lock:
        entry = _registry.get(job_id)
        if entry:
            entry["status"] = "failed"
            entry["error"]  = error
