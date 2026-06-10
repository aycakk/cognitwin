"""
tests/test_sprint_index_gp_id.py
================================
Wave 2 tests for sprint_index.write_entry() — generated_project_id field.

All tests are I/O-isolated: _INDEX_PATH is redirected to tmp_path via
monkeypatch.  No network, no LLM.

Test groups
-----------
  TestWriteEntryGeneratedProjectId
      write_entry() for new records:  generated_project_id initialised to "".
      write_entry() for updates:      generated_project_id preserved.
      Callers that supply the field:  value kept as-is.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.loop.sprint_index as _idx  # noqa: E402


# ─────────────────────────────────────────────────────────────────────────────
#  Fixture
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def redirect(tmp_path, monkeypatch):
    monkeypatch.setattr(_idx, "_INDEX_PATH", tmp_path / "sprint_index.json")


def _entry(sprint_id: str = "sprint-001", **extra) -> dict:
    return {"sprint_id": sprint_id, "goal": "Test goal", **extra}


# ─────────────────────────────────────────────────────────────────────────────
#  Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestWriteEntryGeneratedProjectId:

    def test_new_entry_gets_generated_project_id_field(self):
        _idx.write_entry(_entry())
        stored = _idx.get_entry("sprint-001")
        assert "generated_project_id" in stored

    def test_new_entry_generated_project_id_is_empty_string(self):
        _idx.write_entry(_entry())
        stored = _idx.get_entry("sprint-001")
        assert stored["generated_project_id"] == ""

    def test_caller_supplied_gp_id_is_kept(self):
        _idx.write_entry(_entry(generated_project_id="gp-proj-abc"))
        stored = _idx.get_entry("sprint-001")
        assert stored["generated_project_id"] == "gp-proj-abc"

    def test_update_preserves_existing_gp_id(self):
        """Upsert on an existing record must not overwrite generated_project_id
        when the update dict does not include it."""
        _idx.write_entry(_entry(generated_project_id="gp-proj-abc"))
        # Second write for the same sprint_id — simulates a status update
        _idx.write_entry(_entry(phase="complete"))  # no generated_project_id
        stored = _idx.get_entry("sprint-001")
        assert stored["generated_project_id"] == "gp-proj-abc"

    def test_update_overwrites_gp_id_when_supplied(self):
        """An explicit update to generated_project_id must be honoured."""
        _idx.write_entry(_entry())
        _idx.write_entry(_entry(generated_project_id="gp-proj-xyz"))
        stored = _idx.get_entry("sprint-001")
        assert stored["generated_project_id"] == "gp-proj-xyz"

    def test_two_distinct_new_entries_both_get_field(self):
        _idx.write_entry(_entry("sprint-001"))
        _idx.write_entry(_entry("sprint-002"))
        for sid in ("sprint-001", "sprint-002"):
            s = _idx.get_entry(sid)
            assert "generated_project_id" in s

    def test_original_entry_dict_not_mutated(self):
        """write_entry() must not add generated_project_id to the caller's dict."""
        e = _entry()
        original_keys = set(e.keys())
        _idx.write_entry(e)
        assert set(e.keys()) == original_keys
