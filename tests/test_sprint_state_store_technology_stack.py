"""
tests/test_sprint_state_store_technology_stack.py
=================================================
Wave 2 extension tests for SprintStateStore — technology_stack field.

All tests are I/O-isolated via tmp_path: each test instance gets a fresh
SprintStateStore backed by a temporary file.  No network, no LLM.

Test groups
-----------
  TestDefaultStateHasTechnologyStackKey
      DEFAULT_SPRINT_STATE contains the technology_stack key.

  TestSetTechnologyStack
      set_technology_stack() persists and normalises the stack.

  TestReadContextBlockStackBlock
      read_context_block() prepends the TECHNOLOGY STACK block correctly.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline.scrum_team.sprint_state_store import (  # noqa: E402
    DEFAULT_SPRINT_STATE,
    SprintStateStore,
)
from src.core.technology_stack import (  # noqa: E402
    TechnologyStack,
    BACKEND_OPTIONS,
    DATABASE_OPTIONS,
)


# ─────────────────────────────────────────────────────────────────────────────
#  Fixture
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture()
def store(tmp_path) -> SprintStateStore:
    """Fresh SprintStateStore backed by a temp file."""
    return SprintStateStore(state_path=tmp_path / "sprint_state.json")


# ─────────────────────────────────────────────────────────────────────────────
#  1. DEFAULT_SPRINT_STATE has technology_stack key
# ─────────────────────────────────────────────────────────────────────────────

class TestDefaultStateHasTechnologyStackKey:

    def test_key_present(self):
        assert "technology_stack" in DEFAULT_SPRINT_STATE

    def test_default_value_is_empty_dict(self):
        assert DEFAULT_SPRINT_STATE["technology_stack"] == {}

    def test_default_value_is_dict_type(self):
        assert isinstance(DEFAULT_SPRINT_STATE["technology_stack"], dict)


# ─────────────────────────────────────────────────────────────────────────────
#  2. set_technology_stack
# ─────────────────────────────────────────────────────────────────────────────

class TestSetTechnologyStack:

    def test_persists_valid_stack(self, store):
        store.set_technology_stack(
            {"frontend": "react", "backend": "flask", "database": "postgresql"}
        )
        state = store.load()
        assert state["technology_stack"]["frontend"] == "react"
        assert state["technology_stack"]["backend"]  == "flask"
        assert state["technology_stack"]["database"] == "postgresql"

    def test_unknown_values_coerced_to_defaults(self, store):
        """Unknown stack values must be silently replaced with defaults."""
        store.set_technology_stack({"frontend": "UNKNOWN", "backend": "UNKNOWN", "database": "UNKNOWN"})
        state = store.load()
        ts = TechnologyStack.from_dict(state["technology_stack"])
        assert ts.validate() == []  # all values are valid after coercion

    def test_empty_dict_stores_defaults(self, store):
        store.set_technology_stack({})
        state = store.load()
        ts = TechnologyStack.from_dict(state["technology_stack"])
        assert ts.frontend == "html_css_js"
        assert ts.backend  == "fastapi"
        assert ts.database == "sqlite"

    def test_none_treated_as_empty(self, store):
        store.set_technology_stack(None)  # type: ignore[arg-type]
        state = store.load()
        assert "technology_stack" in state

    def test_partial_stack_fills_missing_with_defaults(self, store):
        store.set_technology_stack({"backend": "flask"})
        state = store.load()
        ts = TechnologyStack.from_dict(state["technology_stack"])
        assert ts.backend  == "flask"
        assert ts.frontend == "html_css_js"  # default
        assert ts.database == "sqlite"        # default

    def test_state_file_updated_on_disk(self, store):
        """Verify the change is written to disk, not just in memory."""
        store.set_technology_stack({"backend": "nodejs"})
        # Create a fresh store instance pointing at the same file
        store2 = SprintStateStore(state_path=store._path)
        state = store2.load()
        assert state["technology_stack"]["backend"] == "nodejs"

    def test_stored_as_dict_not_dataclass(self, store):
        store.set_technology_stack({"frontend": "vue"})
        state = store.load()
        assert isinstance(state["technology_stack"], dict)


# ─────────────────────────────────────────────────────────────────────────────
#  3. read_context_block — stack block integration
# ─────────────────────────────────────────────────────────────────────────────

class TestReadContextBlockStackBlock:

    def test_contains_technology_stack_open_marker(self, store):
        block = store.read_context_block()
        assert "=== TECHNOLOGY STACK ===" in block

    def test_contains_technology_stack_close_marker(self, store):
        block = store.read_context_block()
        assert "=== END TECHNOLOGY STACK ===" in block

    def test_stack_block_before_sprint_goal(self, store):
        block = store.read_context_block()
        stack_pos = block.index("=== TECHNOLOGY STACK ===")
        goal_pos  = block.index("Sprint Goal:")
        assert stack_pos < goal_pos

    def test_default_stack_labels_present(self, store):
        """With no explicit stack set, default labels must appear."""
        block = store.read_context_block()
        assert "FastAPI" in block    # default backend label contains "FastAPI"
        assert "SQLite"  in block    # default database label

    def test_set_stack_labels_appear_in_block(self, store):
        store.set_technology_stack({"backend": "flask", "database": "postgresql"})
        block = store.read_context_block()
        assert BACKEND_OPTIONS["flask"]       in block
        assert DATABASE_OPTIONS["postgresql"] in block

    def test_sprint_context_still_present(self, store):
        """The SPRINT CONTEXT block must still appear after the stack block."""
        block = store.read_context_block()
        assert "=== SPRINT CONTEXT ===" in block
        assert "=== END SPRINT CONTEXT ===" in block

    def test_sprint_goal_still_present(self, store):
        block = store.read_context_block()
        assert "Sprint Goal:" in block
