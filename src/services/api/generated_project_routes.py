"""services/api/generated_project_routes.py — GeneratedProject read-only API.

Routes
------
GET /api/generated-projects                    — list all active GeneratedProjects
GET /api/generated-projects/{project_id}       — single GP for a project (Model B)

Design notes
------------
Under Phase 1B Model B there is exactly one GeneratedProject per Project
(generated_project_id == "gp-{project_id}").  The GET /{project_id} endpoint
queries by project_id rather than generated_project_id because the cockpit
dashboard navigates by project context.

Read-only.  No write, archive, or delete endpoints in this module.

Access
------
No authentication required on these routes — they return metadata (no file
content).  The generated_files are served separately through sprint_files.py.
"""

from __future__ import annotations

import logging
import re

from fastapi import APIRouter, HTTPException

from src.services.api import generated_project_store

logger = logging.getLogger(__name__)

generated_project_router = APIRouter()

_PROJECT_ID_RE = re.compile(r"^[a-zA-Z0-9_\-]{1,80}$")


def _validate_project_id(project_id: str) -> None:
    if not _PROJECT_ID_RE.match(project_id or ""):
        raise HTTPException(status_code=400, detail="Invalid project_id.")


# ───────────────────────────────────────────��─────────────────────────────────
#  Routes
# ─��────────────────────���──────────────────────────────��───────────────────────

@generated_project_router.get("/api/generated-projects")
async def list_generated_projects(project_id: str = ""):
    """Return all active (non-archived) GeneratedProject records.

    Optional query parameter:
      project_id — when supplied, filter to records for that project only.

    Response: ``{"generated_projects": [...]}``
    """
    try:
        records = generated_project_store.read_all(
            project_id=project_id.strip(),
            archived=False,
        )
        return {"generated_projects": records}
    except Exception as exc:
        logger.error("generated_project_routes: list failed: %s", exc)
        raise HTTPException(status_code=500, detail="Failed to retrieve GeneratedProjects.")


@generated_project_router.get("/api/generated-projects/{project_id}")
async def get_generated_project(project_id: str):
    """Return the active GeneratedProject for a given project_id.

    Under Model B there is at most one GeneratedProject per Project.  Returns
    the first non-archived record found, or 404 if none exists yet.

    Response: the GeneratedProject record dict (same shape as metadata.json).
    """
    _validate_project_id(project_id)
    try:
        record = generated_project_store.get_for_project(project_id)
    except Exception as exc:
        logger.error(
            "generated_project_routes: get failed project_id=%s: %s", project_id, exc,
        )
        raise HTTPException(status_code=500, detail="Failed to retrieve GeneratedProject.")

    if record is None:
        raise HTTPException(
            status_code=404,
            detail=f"No GeneratedProject found for project_id='{project_id}'.",
        )
    return record
