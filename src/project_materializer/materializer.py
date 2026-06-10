"""project_materializer/materializer.py — Copy sprint-generated files into
the persistent GeneratedProject directory tree.

The ``ProjectMaterializer`` class implements the Model-B GeneratedProject
pattern: one GeneratedProject per Project that evolves across sprints.

Storage layout
--------------
::

    generated_projects/
      {project_id}/
        current/              ← accumulated latest state
          frontend/
          backend/
          database/
          <root files>
          README.md
          metadata.json
        sprint_history/
          {sprint_id}/        ← immutable snapshot per sprint
            frontend/
            backend/
            database/
            <root files>

The ``current/`` tree is the living artifact.  The ``sprint_history/``
snapshots are append-only; a sprint once materialised is never overwritten.

GeneratedProject ID is deterministic: ``"gp-{project_id}"``.

Fail-safe: :py:meth:`ProjectMaterializer.materialize` wraps all work in a
broad ``try/except`` and returns ``None`` on any failure so the caller
(cockpit_routes) never gets an unhandled exception from a materialisation
attempt.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

from src.core.technology_stack import TechnologyStack
from src.project_materializer.file_router import route_file
from src.project_materializer.readme_builder import build_readme
from src.services.api import generated_project_store as _gp_store
from src.services.api import project_index as _project_index
from src.loop import sprint_index as _sprint_index
from src.pipeline.scrum_team.sprint_state_store import SprintStateStore

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_RUNTIME_BASE = _PROJECT_ROOT / "runtime" / "sprint_runs"
_GP_ROOT       = _PROJECT_ROOT / "generated_projects"

_LAYERS = ("frontend", "backend", "database")


# ──────────────────────────────────────────────────────────────────────────────
#  Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _slugify(text: str) -> str:
    """Turn a project title into a filesystem-safe slug.

    "Chat Website" -> "chat-website".  Empty/garbage input yields "".
    """
    s = (text or "").strip().lower()
    s = re.sub(r"[^a-z0-9]+", "-", s).strip("-")
    return s[:48]


def _project_dirname(project_id: str, title: str) -> str:
    """Human-readable, deterministic, collision-safe folder name.

    Format: ``{slug(title)}-{short_id}`` (e.g. ``chat-website-0d0a75``).
    The short id is the last token of project_id, so the same project always
    maps to the same folder while the title stays readable.  Falls back to the
    raw project_id when the title produces an empty slug.
    """
    slug = _slugify(title)
    short = (project_id or "").rsplit("-", 1)[-1][:8]
    if not slug:
        return project_id
    return f"{slug}-{short}" if short else slug


def _write_text(path: Path, content: str) -> None:
    """Atomic-ish write: create parents, write file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _read_source(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


# ──────────────────────────────────────────────────────────────────────────────
#  Main class
# ──────────────────────────────────────────────────────────────────────────────

class ProjectMaterializer:
    """Materialise sprint-generated files into the GeneratedProject tree.

    Parameters
    ----------
    runtime_base:
        Override path to ``runtime/sprint_runs/`` — used in tests to redirect
        to ``tmp_path``.  Defaults to the project-root-relative standard path.
    gp_root:
        Override path to ``generated_projects/`` — used in tests.  Defaults to
        the project-root-relative standard path.
    """

    def __init__(
        self,
        runtime_base: Path | None = None,
        gp_root: Path | None = None,
    ) -> None:
        self._runtime_base: Path = runtime_base if runtime_base is not None else _RUNTIME_BASE
        self._gp_root: Path = gp_root if gp_root is not None else _GP_ROOT

    # ──────────────────────────────────────────────────────────────────────
    #  Public
    # ──────────────────────────────────────────────────────────────────────

    def materialize(self, sprint_id: str, project_id: str) -> str | None:
        """Copy files from the sprint run into the GeneratedProject tree.

        Returns the ``generated_project_id`` (``"gp-{project_id}"``) on
        success, or ``None`` on any failure.
        """
        try:
            return self._do_materialize(sprint_id, project_id)
        except Exception as exc:
            logger.error(
                "materializer: failed sprint=%s project=%s — %s: %s",
                sprint_id, project_id, type(exc).__name__, exc,
            )
            return None

    # ──────────────────────────────────────────────────────────────────────
    #  Internal orchestration
    # ──────────────────────────────────────────────────────────────────────

    def _do_materialize(self, sprint_id: str, project_id: str) -> str | None:
        # 1. Locate source files
        source_dir = self._runtime_base / sprint_id / "generated_files"
        if not source_dir.exists():
            logger.info("materializer: source dir absent sprint=%s", sprint_id)
            return None

        source_files = [f for f in source_dir.iterdir() if f.is_file()]
        if not source_files:
            logger.info("materializer: no source files sprint=%s", sprint_id)
            return None

        # 2. Load project record
        project = _project_index.get(project_id)
        if not project:
            logger.warning("materializer: project not found project_id=%s", project_id)
            return None

        # 3. Read technology stack from sprint state
        try:
            state_store = SprintStateStore.for_sprint(sprint_id)
            state = state_store.load()
            raw_stack   = state.get("technology_stack") or {}
            sprint_goal = state.get("sprint", {}).get("goal") or ""
        except Exception as exc:
            logger.warning("materializer: sprint state unavailable sprint=%s: %s", sprint_id, exc)
            raw_stack   = {}
            sprint_goal = ""

        # Fallback goal from sprint index
        if not sprint_goal:
            entry = _sprint_index.get_entry(sprint_id) or {}
            sprint_goal = entry.get("goal", "")

        stack = TechnologyStack.from_dict(raw_stack)

        # 4. Route source files to layers
        routed: dict[str, list[Path]] = {"frontend": [], "backend": [], "database": [], "": []}
        for src in source_files:
            layer = route_file(src.name, stack)
            routed.setdefault(layer, []).append(src)

        # 5. Determine first vs subsequent sprint
        gp_id    = f"gp-{project_id}"
        existing = _gp_store.get_for_project(project_id)

        # Idempotency: if this sprint was already materialised, skip silently.
        if existing:
            already_done = any(
                c.get("sprint_id") == sprint_id
                for c in existing.get("sprint_contributions", [])
            )
            if already_done:
                logger.info(
                    "materializer: sprint %s already materialised into %s — skipping",
                    sprint_id, gp_id,
                )
                return gp_id

        if existing is None:
            return self._first_sprint(
                sprint_id, project_id, gp_id, project, stack, sprint_goal, routed
            )
        else:
            return self._subsequent_sprint(
                sprint_id, project_id, gp_id, existing, stack, sprint_goal, routed
            )

    # ──────────────────────────────────────────────────────────────────────
    #  First sprint: create folder structure and GP record
    # ──────────────────────────────────────────────────────────────────────

    def _first_sprint(
        self,
        sprint_id: str,
        project_id: str,
        gp_id: str,
        project: dict,
        stack: TechnologyStack,
        sprint_goal: str,
        routed: dict[str, list[Path]],
    ) -> str:
        dir_name     = _project_dirname(project_id, project.get("title", ""))
        project_dir  = self._gp_root / dir_name
        current_dir  = project_dir / "current"
        history_dir  = project_dir / "sprint_history" / sprint_id

        # Pre-create layer sub-directories
        for layer in _LAYERS:
            (current_dir / layer).mkdir(parents=True, exist_ok=True)
            (history_dir / layer).mkdir(parents=True, exist_ok=True)

        # Copy files; track inventory
        current_files: dict[str, list[str]] = {
            "frontend": [], "backend": [], "database": [], "root": []
        }
        files_added: list[str] = []

        for layer, src_list in routed.items():
            label = layer if layer else "root"
            for src in src_list:
                content = _read_source(src)
                dest_c = (current_dir / layer / src.name) if layer else (current_dir / src.name)
                dest_h = (history_dir / layer / src.name) if layer else (history_dir / src.name)
                _write_text(dest_c, content)
                _write_text(dest_h, content)
                current_files[label].append(src.name)
                files_added.append(src.name)

        # Write README
        readme = build_readme(
            project_name=project.get("title", project_id),
            sprint_goal=sprint_goal,
            technology_stack=stack,
            file_summary={k: v for k, v in current_files.items() if v},
        )
        _write_text(current_dir / "README.md", readme)

        # Build record
        now = _now_iso()
        sprint_contribution = {
            "sprint_id":        sprint_id,
            "sprint_goal":      sprint_goal,
            "files_added":      files_added,
            "files_updated":    [],
            "materialized_at":  now,
        }
        record: dict = {
            "generated_project_id": gp_id,
            "project_id":           project_id,
            "project_name":         project.get("title", project_id),
            "dir_name":             dir_name,
            "technology_stack":     stack.to_dict(),
            "sprint_contributions": [sprint_contribution],
            "current_files":        current_files,
            "status":               "generated",
            "created_at":           now,
            "updated_at":           now,
        }

        # Write metadata.json to current/
        _write_text(
            current_dir / "metadata.json",
            json.dumps(record, indent=2, ensure_ascii=False),
        )

        # Persist to store and update project counter
        _gp_store.create(record)
        _project_index.update(project_id, {"generated_project_count": 1})

        logger.info("materializer: first sprint done gp_id=%s sprint=%s", gp_id, sprint_id)
        return gp_id

    # ──────────────────────────────────────────────────────────────────────
    #  Subsequent sprint: update current/, append history snapshot
    # ──────────────────────────────────────────────────────────────────────

    def _subsequent_sprint(
        self,
        sprint_id: str,
        project_id: str,
        gp_id: str,
        existing: dict,
        stack: TechnologyStack,
        sprint_goal: str,
        routed: dict[str, list[Path]],
    ) -> str:
        # Reuse the folder chosen on the first sprint.  Legacy records have no
        # dir_name: if their original project_id folder still exists, keep using
        # it (don't orphan it); otherwise adopt the new readable name.
        dir_name = existing.get("dir_name")
        if not dir_name:
            if (self._gp_root / project_id).exists():
                dir_name = project_id
            else:
                dir_name = _project_dirname(project_id, existing.get("project_name", ""))
        project_dir = self._gp_root / dir_name
        current_dir = project_dir / "current"
        history_dir = project_dir / "sprint_history" / sprint_id

        # Pre-create history layer sub-directories
        for layer in _LAYERS:
            (history_dir / layer).mkdir(parents=True, exist_ok=True)

        # Existing file inventory — flat set for "updated vs added" detection
        existing_current: dict[str, list[str]] = existing.get("current_files", {})
        flat_existing: set[str] = {
            fname for files in existing_current.values() for fname in files
        }

        # Working copy of current_files (start from existing, grow it)
        updated_current: dict[str, list[str]] = {
            "frontend": list(existing_current.get("frontend", [])),
            "backend":  list(existing_current.get("backend",  [])),
            "database": list(existing_current.get("database", [])),
            "root":     list(existing_current.get("root",     [])),
        }

        files_added:   list[str] = []
        files_updated: list[str] = []

        for layer, src_list in routed.items():
            label = layer if layer else "root"
            for src in src_list:
                content = _read_source(src)

                # Write to history
                dest_h = (history_dir / layer / src.name) if layer else (history_dir / src.name)
                _write_text(dest_h, content)

                # Write to current (overwrite or create)
                dest_c = (current_dir / layer / src.name) if layer else (current_dir / src.name)
                _write_text(dest_c, content)

                if src.name in flat_existing:
                    files_updated.append(src.name)
                else:
                    files_added.append(src.name)
                    if src.name not in updated_current[label]:
                        updated_current[label].append(src.name)

        # Rewrite README
        readme = build_readme(
            project_name=existing.get("project_name", project_id),
            sprint_goal=sprint_goal,
            technology_stack=stack,
            file_summary={k: v for k, v in updated_current.items() if v},
        )
        _write_text(current_dir / "README.md", readme)

        # Build updated record
        now = _now_iso()
        sprint_contribution = {
            "sprint_id":        sprint_id,
            "sprint_goal":      sprint_goal,
            "files_added":      files_added,
            "files_updated":    files_updated,
            "materialized_at":  now,
        }
        updated_record: dict = {
            **existing,
            "dir_name":             dir_name,
            "technology_stack":     stack.to_dict(),
            "sprint_contributions": [
                *existing.get("sprint_contributions", []),
                sprint_contribution,
            ],
            "current_files":        updated_current,
            "updated_at":           now,
        }

        # Rewrite metadata.json
        _write_text(
            current_dir / "metadata.json",
            json.dumps(updated_record, indent=2, ensure_ascii=False),
        )

        # Update store
        _gp_store.update(gp_id, updated_record)
        _project_index.update(
            project_id,
            {"generated_project_count": _gp_store.count_for_project(project_id)},
        )

        logger.info(
            "materializer: subsequent sprint done gp_id=%s sprint=%s added=%d updated=%d",
            gp_id, sprint_id, len(files_added), len(files_updated),
        )
        return gp_id
