"""services/api/discovery_store.py — per-project Discovery artifact persistence.

One JSON file per project at data/projects/discovery/{project_id}.json.
Mirrors the locking + swallow-on-IO-failure pattern of product_backlog_store.py.

Traceability chain:
    Stakeholder Need (SN-001)
        └─ Story (US-001, need_id=SN-001)
               └─ PB Item (PB-001)  ← linked via link_pb_item()

Status lifecycle:
    pending     — goal set, no artifacts yet
    in_progress — seeding running
    complete    — artifacts generated, not yet approved
    approved    — user approved, sprint planning unlocked
"""

from __future__ import annotations

import json
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

_DISCOVERY_DIR = Path("data/projects/discovery")
_lock = threading.Lock()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _path_for(project_id: str) -> Path:
    return _DISCOVERY_DIR / f"{project_id}.json"


def _empty(project_id: str, goal: str = "") -> dict:
    return {
        "project_id":        project_id,
        "goal":              goal,
        "created_at":        _now(),
        "updated_at":        _now(),
        "status":            "pending",
        "stakeholder_needs": [],
        "stories":           [],
    }


def _load(project_id: str) -> dict:
    path = _path_for(project_id)
    try:
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return data
    except Exception as exc:
        logger.warning("discovery_store: load failed for %s: %s", project_id, exc)
    return _empty(project_id)


def _save(project_id: str, data: dict) -> None:
    path = _path_for(project_id)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        data["updated_at"] = _now()
        tmp = path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False, default=str)
        tmp.replace(path)
    except Exception as exc:
        logger.error("discovery_store: save failed for %s: %s", project_id, exc)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load(project_id: str) -> dict:
    """Return the full discovery artifact document for a project."""
    with _lock:
        return _load(project_id)


def exists(project_id: str) -> bool:
    return _path_for(project_id).exists()


def save_needs(project_id: str, goal: str, epics: list[dict]) -> None:
    """Persist stakeholder needs (epics) from PO decomposition."""
    with _lock:
        data = _load(project_id)
        data["goal"]   = goal or data.get("goal", "")
        data["status"] = "in_progress"
        data["stakeholder_needs"] = [
            {
                "need_id":     f"SN-{i+1:03d}",
                "title":       e.get("title", ""),
                "description": e.get("description", ""),
            }
            for i, e in enumerate(epics or [])
        ]
        _save(project_id, data)


def save_stories(project_id: str, stories: list[dict]) -> None:
    """Persist stories linked to stakeholder needs via epic title matching."""
    with _lock:
        data = _load(project_id)
        needs = {n["title"]: n["need_id"] for n in data.get("stakeholder_needs", [])}
        data["stories"] = [
            {
                "story_id":            f"US-{i+1:03d}",
                "need_id":             needs.get(s.get("epic", ""), ""),
                "title":               s.get("title", ""),
                "description":         s.get("description", ""),
                "acceptance_criteria": s.get("acceptance_criteria", []),
                "priority":            s.get("priority", "medium"),
                "story_points":        s.get("story_points", 2),
                "pb_item_id":          "",   # filled by link_pb_item()
            }
            for i, s in enumerate(stories or [])
        ]
        _save(project_id, data)


def link_pb_item(project_id: str, story_id: str, pb_item_id: str) -> None:
    """Record the PB item generated from a story (traceability link)."""
    with _lock:
        data = _load(project_id)
        for story in data.get("stories", []):
            if story["story_id"] == story_id:
                story["pb_item_id"] = pb_item_id
                break
        _save(project_id, data)


def mark_complete(project_id: str) -> None:
    """Mark Discovery as complete (artifacts generated, awaiting approval)."""
    with _lock:
        data = _load(project_id)
        data["status"] = "complete"
        _save(project_id, data)


def approve(project_id: str) -> None:
    """Mark Discovery as approved (sprint planning unlocked)."""
    with _lock:
        data = _load(project_id)
        data["status"] = "approved"
        _save(project_id, data)


def get_status(project_id: str) -> str:
    """Return current status string."""
    return _load(project_id).get("status", "pending")
