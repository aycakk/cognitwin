"""
tests/test_services/test_generated_project_store.py
====================================================
Unit tests for src/services/api/generated_project_store.py.

All tests are I/O-isolated: _INDEX_PATH is redirected to a tmp_path
directory via monkeypatch so no test writes to the real data/ folder.
No network, no LLM, no Docker.

Test groups
-----------
  TestCreate         — create() stores and returns records correctly.
  TestGet            — get() retrieves by ID; returns None for missing.
  TestGetForProject  — get_for_project() returns first non-archived record.
  TestReadAll        — read_all() filtering by archived / project_id.
  TestUpdate         — update() merges delta without dropping other fields.
  TestArchive        — archive() sets status; visibility rules enforced.
  TestCountForProject — count_for_project() arithmetic.
  TestThreadSafety   — 10 concurrent create() calls produce no data corruption.
"""

from __future__ import annotations

import sys
import threading
from pathlib import Path
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.services.api.generated_project_store as _store  # noqa: E402


# ─────────────────────────────────────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _redirect(tmp_path: Path, monkeypatch) -> None:
    """Redirect _INDEX_PATH to an isolated temp directory."""
    index = tmp_path / "data" / "generated_projects" / "index.json"
    monkeypatch.setattr(_store, "_INDEX_PATH", index)


def _sample(n: int = 1, project_id: str = "proj-test") -> dict:
    return {
        "generated_project_id": f"gp-{project_id}-{n}",
        "project_id":           project_id,
        "title":                f"Test Project {n}",
        "technology_stack":     {"frontend": "react", "backend": "fastapi", "database": "sqlite"},
        "sprint_contributions": [],
        "status":               "generated",
    }


# ─────────────────────────────────────────────────────────────────────────────
#  1. create
# ─────────────────────────────────────────────────────────────────────────────

class TestCreate:

    def test_returns_dict(self, tmp_path, monkeypatch):
        _redirect(tmp_path, monkeypatch)
        result = _store.create(_sample())
        assert isinstance(result, dict)

    def test_returns_same_gp_id(self, tmp_path, monkeypatch):
        _redirect(tmp_path, monkeypatch)
        rec = _sample()
        result = _store.create(rec)
        assert result["generated_project_id"] == rec["generated_project_id"]

    def test_created_at_added_when_missing(self, tmp_path, monkeypatch):
        _redirect(tmp_path, monkeypatch)
        rec = {k: v for k, v in _sample().items() if k != "created_at"}
        result = _store.create(rec)
        assert "created_at" in result

    def test_updated_at_added_when_missing(self, tmp_path, monkeypatch):
        _redirect(tmp_path, monkeypatch)
        rec = {k: v for k, v in _sample().items() if k != "updated_at"}
        result = _store.create(rec)
        assert "updated_at" in result

    def test_status_defaults_to_generated(self, tmp_path, monkeypatch):
        _redirect(tmp_path, monkeypatch)
        rec = {k: v for k, v in _sample().items() if k != "status"}
        result = _store.create(rec)
        assert result["status"] == "generated"

    def test_explicit_status_preserved(self, tmp_path, monkeypatch):
        _redirect(tmp_path, monkeypatch)
        rec = {**_sample(), "status": "archived"}
        result = _store.create(rec)
        assert result["status"] == "archived"

    def test_index_file_created(self, tmp_path, monkeypatch):
        _redirect(tmp_path, monkeypatch)
        _store.create(_sample())
        assert _store._INDEX_PATH.exists()

    def test_two_creates_both_stored(self, tmp_path, monkeypatch):
        _redirect(tmp_path, monkeypatch)
        _store.create(_sample(1))
        _store.create(_sample(2))
        assert len(_store.read_all()) == 2

    def test_does_not_mutate_input(self, tmp_path, monkeypatch):
        _redirect(tmp_path, monkeypatch)
        rec = _sample()
        original_keys = set(rec.keys())
        _store.create(rec)
        assert set(rec.keys()) == original_keys


# ─────────────────────────────────────────────────────────────────────────────
#  2. get
# ─────────────────────────────────────────────────────────────────────────────

class TestGet:

    def test_returns_record_by_id(self, tmp_path, monkeypatch):
        _redirect(tmp_path, monkeypatch)
        rec = _sample()
        _store.create(rec)
        result = _store.get(rec["generated_project_id"])
        assert result is not None
        assert result["generated_project_id"] == rec["generated_project_id"]

    def test_returns_none_for_missing_id(self, tmp_path, monkeypatch):
        _redirect(tmp_path, monkeypatch)
        assert _store.get("gp-nonexistent") is None

    def test_returns_none_on_empty_store(self, tmp_path, monkeypatch):
        _redirect(tmp_path, monkeypatch)
        assert _store.get("anything") is None

    def test_returns_copy_not_reference(self, tmp_path, monkeypatch):
        _redirect(tmp_path, monkeypatch)
        rec = _sample()
        _store.create(rec)
        result = _store.get(rec["generated_project_id"])
        result["title"] = "MUTATED"
        # Second read should be unaffected
        fresh = _store.get(rec["generated_project_id"])
        assert fresh["title"] != "MUTATED"


# ─────────────────────────────────────────────────────────────────────────────
#  3. get_for_project
# ─────────────────────────────────────────────────────────────────────────────

class TestGetForProject:

    def test_returns_record_for_project(self, tmp_path, monkeypatch):
        _redirect(tmp_path, monkeypatch)
        rec = _sample(project_id="proj-abc")
        _store.create(rec)
        result = _store.get_for_project("proj-abc")
        assert result is not None
        assert result["project_id"] == "proj-abc"

    def test_returns_none_when_no_record(self, tmp_path, monkeypatch):
        _redirect(tmp_path, monkeypatch)
        assert _store.get_for_project("proj-missing") is None

    def test_returns_none_when_only_archived(self, tmp_path, monkeypatch):
        _redirect(tmp_path, monkeypatch)
        rec = {**_sample(project_id="proj-x"), "status": "archived"}
        _store.create(rec)
        assert _store.get_for_project("proj-x") is None

    def test_ignores_other_projects(self, tmp_path, monkeypatch):
        _redirect(tmp_path, monkeypatch)
        _store.create(_sample(project_id="proj-a"))
        _store.create(_sample(project_id="proj-b"))
        result = _store.get_for_project("proj-a")
        assert result["project_id"] == "proj-a"


# ─────────────────────────────────────────────────────────────────────────────
#  4. read_all
# ─────────────────────────────────────────────────────────────────────────────

class TestReadAll:

    def test_empty_store_returns_empty_list(self, tmp_path, monkeypatch):
        _redirect(tmp_path, monkeypatch)
        assert _store.read_all() == []

    def test_returns_all_non_archived_by_default(self, tmp_path, monkeypatch):
        _redirect(tmp_path, monkeypatch)
        _store.create(_sample(1))
        _store.create(_sample(2))
        assert len(_store.read_all()) == 2

    def test_archived_excluded_by_default(self, tmp_path, monkeypatch):
        _redirect(tmp_path, monkeypatch)
        _store.create(_sample(1))
        r2 = _store.create(_sample(2))
        _store.archive(r2["generated_project_id"])
        assert len(_store.read_all()) == 1

    def test_archived_included_when_flag_set(self, tmp_path, monkeypatch):
        _redirect(tmp_path, monkeypatch)
        _store.create(_sample(1))
        r2 = _store.create(_sample(2))
        _store.archive(r2["generated_project_id"])
        assert len(_store.read_all(archived=True)) == 2

    def test_project_id_filter(self, tmp_path, monkeypatch):
        _redirect(tmp_path, monkeypatch)
        _store.create(_sample(project_id="proj-a"))
        _store.create(_sample(project_id="proj-b"))
        results = _store.read_all(project_id="proj-a")
        assert len(results) == 1
        assert results[0]["project_id"] == "proj-a"

    def test_project_id_filter_returns_empty_when_no_match(self, tmp_path, monkeypatch):
        _redirect(tmp_path, monkeypatch)
        _store.create(_sample(project_id="proj-a"))
        assert _store.read_all(project_id="proj-z") == []


# ─────────────────────────────────────────────────────────────────────────────
#  5. update
# ─────────────────────────────────────────────────────────────────────────────

class TestUpdate:

    def test_returns_updated_record(self, tmp_path, monkeypatch):
        _redirect(tmp_path, monkeypatch)
        rec = _store.create(_sample())
        result = _store.update(rec["generated_project_id"], {"title": "New Title"})
        assert result is not None
        assert result["title"] == "New Title"

    def test_preserves_other_fields(self, tmp_path, monkeypatch):
        _redirect(tmp_path, monkeypatch)
        rec = _store.create(_sample())
        _store.update(rec["generated_project_id"], {"title": "New Title"})
        fresh = _store.get(rec["generated_project_id"])
        assert fresh["project_id"] == rec["project_id"]

    def test_updates_updated_at(self, tmp_path, monkeypatch):
        _redirect(tmp_path, monkeypatch)
        rec = _store.create(_sample())
        original_updated = rec.get("updated_at", "")
        result = _store.update(rec["generated_project_id"], {"title": "X"})
        assert result["updated_at"] >= original_updated

    def test_returns_none_for_missing_id(self, tmp_path, monkeypatch):
        _redirect(tmp_path, monkeypatch)
        assert _store.update("gp-nonexistent", {"title": "X"}) is None

    def test_sprint_contributions_can_be_appended(self, tmp_path, monkeypatch):
        _redirect(tmp_path, monkeypatch)
        rec = _store.create(_sample())
        contribs = [{"sprint_id": "s1", "files_added": ["main.py"]}]
        _store.update(rec["generated_project_id"], {"sprint_contributions": contribs})
        fresh = _store.get(rec["generated_project_id"])
        assert len(fresh["sprint_contributions"]) == 1


# ─────────────────────────────────────────────────────────────────────────────
#  6. archive
# ─────────────────────────────────────────────────────────────────────────────

class TestArchive:

    def test_archive_sets_status_archived(self, tmp_path, monkeypatch):
        _redirect(tmp_path, monkeypatch)
        rec = _store.create(_sample())
        _store.archive(rec["generated_project_id"])
        fresh = _store.get(rec["generated_project_id"])
        assert fresh["status"] == "archived"

    def test_archive_returns_true_when_found(self, tmp_path, monkeypatch):
        _redirect(tmp_path, monkeypatch)
        rec = _store.create(_sample())
        assert _store.archive(rec["generated_project_id"]) is True

    def test_archive_returns_false_when_not_found(self, tmp_path, monkeypatch):
        _redirect(tmp_path, monkeypatch)
        assert _store.archive("gp-nonexistent") is False

    def test_archived_record_excluded_from_read_all(self, tmp_path, monkeypatch):
        _redirect(tmp_path, monkeypatch)
        rec = _store.create(_sample())
        _store.archive(rec["generated_project_id"])
        assert _store.read_all() == []

    def test_archived_record_visible_with_flag(self, tmp_path, monkeypatch):
        _redirect(tmp_path, monkeypatch)
        rec = _store.create(_sample())
        _store.archive(rec["generated_project_id"])
        assert len(_store.read_all(archived=True)) == 1


# ─────────────────────────────────────────────────────────────────────────────
#  7. count_for_project
# ─────────────────────────────────────────────────────────────────────────────

class TestCountForProject:

    def test_zero_when_empty_store(self, tmp_path, monkeypatch):
        _redirect(tmp_path, monkeypatch)
        assert _store.count_for_project("proj-x") == 0

    def test_one_after_create(self, tmp_path, monkeypatch):
        _redirect(tmp_path, monkeypatch)
        _store.create(_sample(project_id="proj-x"))
        assert _store.count_for_project("proj-x") == 1

    def test_excludes_other_projects(self, tmp_path, monkeypatch):
        _redirect(tmp_path, monkeypatch)
        _store.create(_sample(project_id="proj-x"))
        _store.create(_sample(project_id="proj-y"))
        assert _store.count_for_project("proj-x") == 1

    def test_excludes_archived_records(self, tmp_path, monkeypatch):
        _redirect(tmp_path, monkeypatch)
        rec = _store.create(_sample(project_id="proj-x"))
        _store.archive(rec["generated_project_id"])
        assert _store.count_for_project("proj-x") == 0

    def test_zero_for_unknown_project(self, tmp_path, monkeypatch):
        _redirect(tmp_path, monkeypatch)
        _store.create(_sample(project_id="proj-x"))
        assert _store.count_for_project("proj-unknown") == 0


# ─────────────────────────────────────────────────────────────────────────────
#  8. thread safety
# ─────────────────────────────────────────────────────────────────────────────

class TestThreadSafety:

    def test_ten_concurrent_creates_produce_ten_distinct_records(
        self, tmp_path, monkeypatch
    ):
        _redirect(tmp_path, monkeypatch)
        errors: list[Exception] = []

        def worker(n: int) -> None:
            try:
                _store.create({
                    "generated_project_id": f"gp-proj-{n:03d}",
                    "project_id":           f"proj-{n:03d}",
                    "title":                f"Project {n}",
                    "sprint_contributions": [],
                })
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert errors == [], f"Thread errors: {errors}"
        records = _store.read_all()
        assert len(records) == 10

        ids = {r["generated_project_id"] for r in records}
        assert len(ids) == 10  # all distinct, no data corruption
