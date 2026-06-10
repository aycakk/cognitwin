"""
tests/test_project_materializer/test_materializer.py
====================================================
Wave 3 integration tests for ProjectMaterializer.

Filesystem is fully redirected to ``tmp_path``:
  - runtime_base = tmp_path / "runtime" / "sprint_runs"
  - gp_root      = tmp_path / "generated_projects"

External store calls (_project_index, _gp_store, _sprint_index,
SprintStateStore) are monkeypatched at the materializer module level so no
real I/O reaches the project-level data store.

Test groups
-----------
  TestMaterializeEdgeCases         — no source dir / no source files → None
  TestFirstSprintFolderStructure   — directory layout after first sprint
  TestFirstSprintFileContents      — files routed and stored correctly
  TestFirstSprintMetadata          — metadata.json and store calls
  TestSubsequentSprint             — Sprint 2 updates, history, tracking
  TestFailSafe                     — store failure → returns None
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.project_materializer.materializer as _mat_mod   # noqa: E402
from src.project_materializer.materializer import ProjectMaterializer  # noqa: E402
from src.pipeline.scrum_team.sprint_state_store import (              # noqa: E402
    DEFAULT_SPRINT_STATE,
    SprintStateStore,
)


# ─────────────────────────────────────────────────────────────────────────────
#  Fixture helpers
# ─────────────────────────────────────────────────────────────────────────────

_DEFAULT_PROJECT = {
    "project_id": "proj-test",
    "title":      "Test Project",
    "technology_stack": {},
}

# Expected on-disk folder name: slug(title)-shortid (e.g. "test-project-test")
from src.project_materializer.materializer import _project_dirname as _pdn  # noqa: E402
_GP_DIR = _pdn(_DEFAULT_PROJECT["project_id"], _DEFAULT_PROJECT["title"])

_DEFAULT_STACK = {
    "frontend": "html_css_js",
    "backend":  "fastapi",
    "database": "sqlite",
}


def _make_source(runtime_base: Path, sprint_id: str, files: dict[str, str]) -> None:
    """Write ``files`` (name → content) into the sprint's generated_files dir."""
    gen_dir = runtime_base / sprint_id / "generated_files"
    gen_dir.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        (gen_dir / name).write_text(content, encoding="utf-8")


def _make_state_store(tmp_path: Path, sprint_id: str, goal: str = "Test goal",
                      stack: dict | None = None) -> SprintStateStore:
    """Return a real SprintStateStore pre-populated with sprint state."""
    state_file = tmp_path / f"{sprint_id}_state.json"
    store = SprintStateStore(state_path=state_file)
    state = copy.deepcopy(DEFAULT_SPRINT_STATE)
    state["sprint"]["id"]   = sprint_id
    state["sprint"]["goal"] = goal
    state["technology_stack"] = stack if stack is not None else dict(_DEFAULT_STACK)
    store.save(state)
    return store


# ─────────────────────────────────────────────────────────────────────────────
#  Shared fixture
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture()
def env(tmp_path, monkeypatch):
    """Isolated materializer environment.

    Returns a namespace with:
      - mat:          ProjectMaterializer (redirected to tmp_path)
      - runtime_base: Path
      - gp_root:      Path
      - gp_records:   dict[gp_id -> record] — stateful GP store simulation
      - mock_pi:      mock project_index module
      - mock_si:      mock sprint_index module
    """
    runtime_base = tmp_path / "runtime" / "sprint_runs"
    gp_root      = tmp_path / "generated_projects"

    # ── Stateful GP store simulation ─────────────────────────────────────
    gp_records: dict = {}

    mock_gps = MagicMock()
    mock_gps.get_for_project.side_effect = lambda pid: (
        next((r for r in gp_records.values() if r.get("project_id") == pid
              and r.get("status") != "archived"), None)
    )
    mock_gps.get.side_effect = lambda gid: gp_records.get(gid)
    mock_gps.create.side_effect = lambda rec: gp_records.update(
        {rec["generated_project_id"]: dict(rec)}
    ) or dict(rec)
    mock_gps.update.side_effect = lambda gid, upd: gp_records[gid].update(upd) or gp_records[gid]
    mock_gps.count_for_project.return_value = 1

    # ── project_index mock ───────────────────────────────────────────────
    mock_pi = MagicMock()
    mock_pi.get.return_value = dict(_DEFAULT_PROJECT)
    mock_pi.update.return_value = None

    # ── sprint_index mock ────────────────────────────────────────────────
    mock_si = MagicMock()
    mock_si.get_entry.return_value = {"sprint_id": "sprint-1", "goal": "Test goal"}

    # ── Patch materializer module-level names ────────────────────────────
    monkeypatch.setattr(_mat_mod, "_gp_store",       mock_gps)
    monkeypatch.setattr(_mat_mod, "_project_index",  mock_pi)
    monkeypatch.setattr(_mat_mod, "_sprint_index",   mock_si)

    # ── Helper: register a per-sprint state store ─────────────────────────
    _stores: dict[str, SprintStateStore] = {}

    def _for_sprint(sprint_id: str) -> SprintStateStore:
        if sprint_id not in _stores:
            _stores[sprint_id] = _make_state_store(tmp_path, sprint_id)
        return _stores[sprint_id]

    mock_sss_class = MagicMock()
    mock_sss_class.for_sprint.side_effect = _for_sprint
    monkeypatch.setattr(_mat_mod, "SprintStateStore", mock_sss_class)

    mat = ProjectMaterializer(runtime_base=runtime_base, gp_root=gp_root)

    class Env:
        pass

    e = Env()
    e.mat          = mat
    e.runtime_base = runtime_base
    e.gp_root      = gp_root
    e.gp_records   = gp_records
    e.mock_gps     = mock_gps
    e.mock_pi      = mock_pi
    e.mock_si      = mock_si
    e.stores       = _stores
    e.tmp_path     = tmp_path
    e.for_sprint   = _for_sprint
    return e


# ─────────────────────────────────────────────────────────────────────────────
#  Edge cases
# ─────────────────────────────────────────────────────────────────────────────

class TestMaterializeEdgeCases:

    def test_no_source_dir_returns_none(self, env):
        """If the sprint generated_files directory does not exist → None."""
        result = env.mat.materialize("sprint-missing", "proj-test")
        assert result is None

    def test_no_source_files_returns_none(self, env):
        """If the sprint generated_files directory exists but is empty → None."""
        gen_dir = env.runtime_base / "sprint-empty" / "generated_files"
        gen_dir.mkdir(parents=True)
        result = env.mat.materialize("sprint-empty", "proj-test")
        assert result is None

    def test_unknown_project_returns_none(self, env):
        """If project_index.get() returns None → None."""
        _make_source(env.runtime_base, "sprint-1", {"main.py": "# code"})
        env.mock_pi.get.return_value = None
        result = env.mat.materialize("sprint-1", "proj-ghost")
        assert result is None


# ─────────────────────────────────────────────────────────────────────────────
#  First sprint: folder structure
# ─────────────────────────────────────────────────────────────────────────────

class TestFirstSprintFolderStructure:

    def test_current_directory_created(self, env):
        _make_source(env.runtime_base, "sprint-1", {"main.py": "# app"})
        env.mat.materialize("sprint-1", "proj-test")

        assert (env.gp_root / _GP_DIR / "current").is_dir()

    def test_history_directory_created(self, env):
        _make_source(env.runtime_base, "sprint-1", {"main.py": "# app"})
        env.mat.materialize("sprint-1", "proj-test")

        assert (env.gp_root / _GP_DIR / "sprint_history" / "sprint-1").is_dir()

    def test_layer_subdirectories_created_in_current(self, env):
        _make_source(env.runtime_base, "sprint-1", {
            "main.py":    "# backend",
            "index.html": "<html/>",
            "schema.sql": "CREATE TABLE t (id INT);",
        })
        env.mat.materialize("sprint-1", "proj-test")

        current = env.gp_root / _GP_DIR / "current"
        assert (current / "backend").is_dir()
        assert (current / "frontend").is_dir()
        assert (current / "database").is_dir()

    def test_returns_gp_id(self, env):
        _make_source(env.runtime_base, "sprint-1", {"main.py": "# app"})
        result = env.mat.materialize("sprint-1", "proj-test")
        assert result == "gp-proj-test"


# ─────────────────────────────────────────────────────────────────────────────
#  First sprint: files routed and stored correctly
# ─────────────────────────────────────────────────────────────────────────────

class TestFirstSprintFileContents:

    def test_backend_file_in_current_backend(self, env):
        _make_source(env.runtime_base, "sprint-1", {"main.py": "# fastapi app"})
        env.mat.materialize("sprint-1", "proj-test")

        dest = env.gp_root / _GP_DIR / "current" / "backend" / "main.py"
        assert dest.exists()
        assert dest.read_text(encoding="utf-8") == "# fastapi app"

    def test_frontend_file_in_current_frontend(self, env):
        _make_source(env.runtime_base, "sprint-1", {"index.html": "<html/>"})
        env.mat.materialize("sprint-1", "proj-test")

        dest = env.gp_root / _GP_DIR / "current" / "frontend" / "index.html"
        assert dest.exists()

    def test_database_file_in_current_database(self, env):
        _make_source(env.runtime_base, "sprint-1", {"schema.sql": "CREATE TABLE t (id INT);"})
        env.mat.materialize("sprint-1", "proj-test")

        dest = env.gp_root / _GP_DIR / "current" / "database" / "schema.sql"
        assert dest.exists()

    def test_root_file_in_current_root(self, env):
        _make_source(env.runtime_base, "sprint-1", {"package.json": '{"name": "app"}'})
        env.mat.materialize("sprint-1", "proj-test")

        dest = env.gp_root / _GP_DIR / "current" / "package.json"
        assert dest.exists()

    def test_file_also_in_history(self, env):
        _make_source(env.runtime_base, "sprint-1", {"main.py": "# code"})
        env.mat.materialize("sprint-1", "proj-test")

        hist = env.gp_root / _GP_DIR / "sprint_history" / "sprint-1" / "backend" / "main.py"
        assert hist.exists()
        assert hist.read_text(encoding="utf-8") == "# code"

    def test_readme_written_to_current(self, env):
        _make_source(env.runtime_base, "sprint-1", {"main.py": "# app"})
        env.mat.materialize("sprint-1", "proj-test")

        readme = env.gp_root / _GP_DIR / "current" / "README.md"
        assert readme.exists()
        assert "Test Project" in readme.read_text(encoding="utf-8")


# ─────────────────────────────────────────────────────────────────────────────
#  First sprint: metadata and store calls
# ─────────────────────────────────────────────────────────────────────────────

class TestFirstSprintMetadata:

    def test_metadata_json_written(self, env):
        _make_source(env.runtime_base, "sprint-1", {"main.py": "# app"})
        env.mat.materialize("sprint-1", "proj-test")

        meta_path = env.gp_root / _GP_DIR / "current" / "metadata.json"
        assert meta_path.exists()

    def test_metadata_contains_gp_id(self, env):
        _make_source(env.runtime_base, "sprint-1", {"main.py": "# app"})
        env.mat.materialize("sprint-1", "proj-test")

        meta = json.loads(
            (env.gp_root / _GP_DIR / "current" / "metadata.json")
            .read_text(encoding="utf-8")
        )
        assert meta["generated_project_id"] == "gp-proj-test"

    def test_store_create_called_once(self, env):
        _make_source(env.runtime_base, "sprint-1", {"main.py": "# app"})
        env.mat.materialize("sprint-1", "proj-test")

        env.mock_gps.create.assert_called_once()

    def test_first_sprint_contribution_in_store_record(self, env):
        _make_source(env.runtime_base, "sprint-1", {"main.py": "# app"})
        env.mat.materialize("sprint-1", "proj-test")

        record = env.gp_records.get("gp-proj-test")
        assert record is not None
        contribs = record.get("sprint_contributions", [])
        assert len(contribs) == 1
        assert contribs[0]["sprint_id"] == "sprint-1"
        assert "main.py" in contribs[0]["files_added"]


# ─────────────────────────────────────────────────────────────────────────────
#  Subsequent sprint
# ─────────────────────────────────────────────────────────────────────────────

class TestSubsequentSprint:

    def _run_two_sprints(self, env):
        """Helper: materialise sprint-1 then sprint-2."""
        _make_source(env.runtime_base, "sprint-1", {"main.py": "# sprint 1 code"})
        env.mat.materialize("sprint-1", "proj-test")

        _make_source(env.runtime_base, "sprint-2", {
            "main.py":    "# sprint 2 code",
            "models.py":  "# new model",
        })
        env.mat.materialize("sprint-2", "proj-test")

    def test_second_sprint_updates_current(self, env):
        self._run_two_sprints(env)
        current_main = env.gp_root / _GP_DIR / "current" / "backend" / "main.py"
        assert current_main.read_text(encoding="utf-8") == "# sprint 2 code"

    def test_second_sprint_creates_history(self, env):
        self._run_two_sprints(env)
        hist = env.gp_root / _GP_DIR / "sprint_history" / "sprint-2"
        assert hist.is_dir()
        assert (hist / "backend" / "main.py").exists()

    def test_sprint1_history_preserved(self, env):
        """Sprint 1's history directory must not be modified by Sprint 2."""
        self._run_two_sprints(env)
        hist1_main = (
            env.gp_root / _GP_DIR / "sprint_history" / "sprint-1" / "backend" / "main.py"
        )
        assert hist1_main.read_text(encoding="utf-8") == "# sprint 1 code"

    def test_second_sprint_contribution_appended(self, env):
        self._run_two_sprints(env)
        record = env.gp_records.get("gp-proj-test")
        contribs = record.get("sprint_contributions", [])
        assert len(contribs) == 2
        sprint_ids = [c["sprint_id"] for c in contribs]
        assert "sprint-1" in sprint_ids
        assert "sprint-2" in sprint_ids

    def test_second_sprint_files_updated_tracked(self, env):
        """main.py existed after sprint-1 so it must appear in files_updated."""
        self._run_two_sprints(env)
        record  = env.gp_records.get("gp-proj-test")
        contrib = next(c for c in record["sprint_contributions"] if c["sprint_id"] == "sprint-2")
        assert "main.py" in contrib["files_updated"]

    def test_second_sprint_files_added_tracked(self, env):
        """models.py is brand-new in sprint-2 so it must appear in files_added."""
        self._run_two_sprints(env)
        record  = env.gp_records.get("gp-proj-test")
        contrib = next(c for c in record["sprint_contributions"] if c["sprint_id"] == "sprint-2")
        assert "models.py" in contrib["files_added"]

    def test_second_sprint_models_in_current_database(self, env):
        """New file from sprint-2 must appear in current/database/."""
        self._run_two_sprints(env)
        dest = env.gp_root / _GP_DIR / "current" / "database" / "models.py"
        assert dest.exists()


# ─────────────────────────────────────────────────────────────────────────────
#  Fail-safe
# ─────────────────────────────────────────────────────────────────────────────

class TestFailSafe:

    def test_materializer_fails_gracefully(self, env):
        """If _gp_store.create() raises, materialize() must return None."""
        _make_source(env.runtime_base, "sprint-1", {"main.py": "# code"})
        env.mock_gps.create.side_effect = OSError("disk full")
        result = env.mat.materialize("sprint-1", "proj-test")
        assert result is None

    def test_idempotent_repeated_sprint(self, env):
        """Calling materialize() twice for the same sprint returns gp_id without duplicates."""
        _make_source(env.runtime_base, "sprint-1", {"main.py": "# code"})
        r1 = env.mat.materialize("sprint-1", "proj-test")
        r2 = env.mat.materialize("sprint-1", "proj-test")

        assert r1 == r2 == "gp-proj-test"
        record = env.gp_records.get("gp-proj-test")
        # Sprint contributions must not be duplicated
        sprint_1_entries = [
            c for c in record.get("sprint_contributions", [])
            if c["sprint_id"] == "sprint-1"
        ]
        assert len(sprint_1_entries) == 1
