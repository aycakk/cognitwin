"""tests/pipeline/hr/test_job_package_store_seed.py — Phase 3 mock seeding.

Covers seed_default_packages(): creates the 4 example packages (Backend
Developer, Frontend Developer, DevOps Engineer, Data Engineer) for a new
recruiter, is idempotent, and never overwrites manually created packages.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest

from src.pipeline.hr import job_package_store as pkg_store
from src.pipeline.hr.hr_schemas import JobPackage


@pytest.fixture
def isolated_store(tmp_path, monkeypatch):
    monkeypatch.setattr(pkg_store, "_DATA_DIR", tmp_path / "hr_packages")
    return tmp_path


def test_seed_creates_four_default_packages(isolated_store):
    packages = pkg_store.seed_default_packages("rec-1")
    titles = {p.title for p in packages}
    assert titles == {"Backend Developer", "Frontend Developer", "DevOps Engineer", "Data Engineer"}
    assert all(p.status == "active" for p in packages)
    assert all(p.required_skills for p in packages)


def test_seed_is_idempotent(isolated_store):
    first = pkg_store.seed_default_packages("rec-1")
    second = pkg_store.seed_default_packages("rec-1")
    assert {p.package_id for p in first} == {p.package_id for p in second}
    assert len(pkg_store.load_packages("rec-1")) == 4


def test_seed_does_not_run_if_recruiter_already_has_packages(isolated_store):
    custom = JobPackage(recruiter_id="rec-1", title="Custom Role", seniority="senior")
    pkg_store.save_package("rec-1", custom)

    packages = pkg_store.seed_default_packages("rec-1")
    titles = {p.title for p in packages}
    assert titles == {"Custom Role"}
