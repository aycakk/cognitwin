"""services/api/generated_project_store.py — Persistent GeneratedProject index.

Mirrors project_index.py: thread-safe read-modify-write JSON file at
data/generated_projects/index.json.  Never raises on I/O — failures are
logged and swallowed so a disk problem cannot kill an API request.

Under Phase 1B Model B there is exactly one GeneratedProject per Project
(generated_project_id == "gp-{project_id}").  The store enforces no such
constraint — that invariant lives in ProjectMaterializer.  The store only
provides clean CRUD.

Design decisions
----------------
* Same locking pattern as project_index.py: module-level threading.Lock +
  atomic write via .tmp then .replace().
* create(record) takes a full pre-built record dict (unlike project_index
  which takes individual fields).  The materializer builds the record and
  hands it in wholesale; the store just persists it.
* get_for_project() returns the first non-archived record for a project_id.
  Under Model B this is the one GeneratedProject for that project.
* count_for_project() excludes archived records.
"""

from __future__ import annotations

import json
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

_INDEX_PATH = Path("data/generated_projects/index.json")
_lock = threading.Lock()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load() -> list[dict]:
    try:
        if _INDEX_PATH.exists():
            with open(_INDEX_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, list) else []
    except Exception as exc:
        logger.warning("generated_project_store: load failed: %s", exc)
    return []


def _save(entries: list[dict]) -> None:
    try:
        _INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = _INDEX_PATH.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(entries, f, indent=2, default=str)
        tmp.replace(_INDEX_PATH)
    except Exception as exc:
        logger.error("generated_project_store: save failed: %s", exc)


# ─────────────────────────────────────────────────────────────────────────────
#  CRUD
# ─────────────────────────────────────────────────────────────────────────────

def create(record: dict) -> dict:
    """Persist a new GeneratedProject record.  Returns the stored record.

    The caller (ProjectMaterializer) is responsible for building the full
    record dict including the generated_project_id, project_id, timestamps,
    and sprint_contributions list.  The store writes it without modification.
    """
    entry = dict(record)
    entry.setdefault("created_at", _now())
    entry.setdefault("updated_at", _now())
    entry.setdefault("status", "generated")
    with _lock:
        entries = _load()
        entries.insert(0, entry)
        _save(entries)
    return dict(entry)


def get(generated_project_id: str) -> dict | None:
    """Return a GeneratedProject record by its ID, or None if not found."""
    with _lock:
        for e in _load():
            if e.get("generated_project_id") == generated_project_id:
                return dict(e)
    return None


def get_for_project(project_id: str) -> dict | None:
    """Return the active (non-archived) GeneratedProject for a project.

    Under Model B there is at most one per project.  Returns the first
    non-archived record found, or None.
    """
    with _lock:
        for e in _load():
            if (
                e.get("project_id") == project_id
                and e.get("status") != "archived"
            ):
                return dict(e)
    return None


def read_all(*, project_id: str = "", archived: bool = False) -> list[dict]:
    """Return GeneratedProject records.

    Parameters
    ----------
    project_id : str
        When non-empty, filter to records for this project only.
    archived : bool
        When False (default), exclude archived records.
    """
    with _lock:
        entries = _load()
    if not archived:
        entries = [e for e in entries if e.get("status") != "archived"]
    if project_id:
        entries = [e for e in entries if e.get("project_id") == project_id]
    return entries


def update(generated_project_id: str, updates: dict) -> dict | None:
    """Merge updates into a GeneratedProject record.

    Returns the updated record, or None if not found.
    """
    with _lock:
        entries = _load()
        for e in entries:
            if e.get("generated_project_id") == generated_project_id:
                e.update(updates)
                e["updated_at"] = _now()
                _save(entries)
                return dict(e)
    return None


def archive(generated_project_id: str) -> bool:
    """Set status to 'archived'.  Returns True if the record was found."""
    with _lock:
        entries = _load()
        for e in entries:
            if e.get("generated_project_id") == generated_project_id:
                e["status"]     = "archived"
                e["updated_at"] = _now()
                _save(entries)
                return True
    return False


def count_for_project(project_id: str) -> int:
    """Return the number of non-archived GeneratedProjects for a project."""
    with _lock:
        entries = _load()
    return sum(
        1 for e in entries
        if e.get("project_id") == project_id and e.get("status") != "archived"
    )
