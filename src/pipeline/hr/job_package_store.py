"""pipeline/hr/job_package_store.py — Persistent JSONL store for job packages.

Each recruiter's packages are stored in one JSONL file:
  data/hr_packages/{recruiter_id}.jsonl

Packages are append-only on save; load reads all lines and deduplicates by
package_id so that the latest write for a given ID wins.  This is intentionally
simple — no locking needed for the current single-process deployment.

Public API
----------
save_package(recruiter_id, pkg)            → None
load_packages(recruiter_id)                → list[JobPackage]   (active only by default)
get_package(recruiter_id, package_id)      → JobPackage | None
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from src.pipeline.hr.hr_schemas import JobPackage

logger = logging.getLogger(__name__)

_DATA_DIR = Path("data/hr_packages")


def _packages_path(recruiter_id: str) -> Path:
    return _DATA_DIR / f"{recruiter_id}.jsonl"


def _ensure_dir() -> None:
    _DATA_DIR.mkdir(parents=True, exist_ok=True)


def _pkg_from_dict(d: dict) -> Optional[JobPackage]:
    try:
        return JobPackage(
            package_id=d.get("package_id", ""),
            recruiter_id=d.get("recruiter_id", ""),
            title=d.get("title", ""),
            seniority=d.get("seniority", "mid"),
            required_skills=d.get("required_skills", []),
            nice_to_have=d.get("nice_to_have", []),
            work_mode=d.get("work_mode", "hybrid"),
            location=d.get("location", ""),
            years_experience=int(d.get("years_experience", 0)),
            salary_range=d.get("salary_range", ""),
            created_at=d.get("created_at", ""),
            source=d.get("source", "natural_language"),
            status=d.get("status", "active"),
        )
    except Exception as exc:
        logger.warning("job_package_store: skipping malformed record: %s", exc)
        return None


def save_package(recruiter_id: str, pkg: JobPackage) -> None:
    """Append *pkg* to the recruiter's JSONL file.

    Sets created_at to UTC now if not already set.  Never raises — errors are
    logged and swallowed so a storage failure never crashes the agent pipeline.
    """
    _ensure_dir()
    if not pkg.created_at:
        pkg.created_at = datetime.now(timezone.utc).isoformat()
    pkg.recruiter_id = recruiter_id
    record = asdict(pkg)
    try:
        with open(_packages_path(recruiter_id), "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception as exc:
        logger.error("job_package_store: write failed for recruiter=%s: %s", recruiter_id, exc)


def load_packages(
    recruiter_id: str,
    *,
    include_archived: bool = False,
) -> list[JobPackage]:
    """Return all job packages for *recruiter_id*.

    Deduplicates by package_id — the last written record for each ID wins.
    By default only active packages are returned; pass include_archived=True
    to get everything.
    """
    path = _packages_path(recruiter_id)
    if not path.exists():
        return []
    try:
        lines = path.read_text(encoding="utf-8").strip().splitlines()
    except Exception as exc:
        logger.warning("job_package_store: read failed for recruiter=%s: %s", recruiter_id, exc)
        return []

    seen: dict[str, JobPackage] = {}
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        pkg = _pkg_from_dict(d)
        if pkg and pkg.package_id:
            seen[pkg.package_id] = pkg

    packages = list(seen.values())
    if not include_archived:
        packages = [p for p in packages if p.status == "active"]
    packages.sort(key=lambda p: p.created_at, reverse=True)
    return packages


def get_package(recruiter_id: str, package_id: str) -> Optional[JobPackage]:
    """Return a single package by ID, or None if not found."""
    for pkg in load_packages(recruiter_id, include_archived=True):
        if pkg.package_id == package_id:
            return pkg
    return None


# ── Default mock packages (Phase 3 seeding) ──────────────────────────────────
# Seeded once per recruiter on first access to /job-packages so a recruiter
# never starts from an empty workspace. Manual creation (save_package via the
# API) remains fully available afterwards.

_DEFAULT_PACKAGES: list[dict] = [
    {
        "title":            "Backend Developer",
        "seniority":        "mid",
        "required_skills":  ["Python", "FastAPI", "PostgreSQL", "REST API", "Docker"],
        "nice_to_have":     ["Kubernetes", "Redis", "CI/CD", "Microservices"],
        "work_mode":        "hybrid",
        "location":         "İstanbul",
        "years_experience": 3,
        "salary_range":     "₺60.000 - ₺90.000",
    },
    {
        "title":            "Frontend Developer",
        "seniority":        "mid",
        "required_skills":  ["React", "TypeScript", "JavaScript", "HTML/CSS", "REST API"],
        "nice_to_have":     ["Next.js", "Redux", "Testing (Jest/RTL)", "Accessibility"],
        "work_mode":        "hybrid",
        "location":         "İstanbul",
        "years_experience": 2,
        "salary_range":     "₺50.000 - ₺80.000",
    },
    {
        "title":            "DevOps Engineer",
        "seniority":        "senior",
        "required_skills":  ["Docker", "Kubernetes", "CI/CD", "Linux", "Terraform"],
        "nice_to_have":     ["AWS", "Prometheus/Grafana", "Ansible", "GitOps"],
        "work_mode":        "remote",
        "location":         "Uzaktan",
        "years_experience": 4,
        "salary_range":     "₺80.000 - ₺120.000",
    },
    {
        "title":            "Data Engineer",
        "seniority":        "mid",
        "required_skills":  ["Python", "SQL", "Apache Spark", "Airflow", "ETL"],
        "nice_to_have":     ["dbt", "Kafka", "Cloud Data Warehouses", "Data Modeling"],
        "work_mode":        "hybrid",
        "location":         "İstanbul",
        "years_experience": 3,
        "salary_range":     "₺65.000 - ₺95.000",
    },
]


def seed_default_packages(recruiter_id: str) -> list[JobPackage]:
    """Create the 4 default mock job packages for *recruiter_id* if they have
    no packages yet (active or archived). Returns the recruiter's active
    packages afterwards (existing or newly seeded).

    Idempotent: if the recruiter already has any package on disk, this is a
    no-op and the existing packages are returned unchanged.
    """
    existing = load_packages(recruiter_id, include_archived=True)
    if existing:
        return [p for p in existing if p.status == "active"]

    for spec in _DEFAULT_PACKAGES:
        pkg = JobPackage(
            recruiter_id=recruiter_id,
            title=spec["title"],
            seniority=spec["seniority"],
            required_skills=list(spec["required_skills"]),
            nice_to_have=list(spec["nice_to_have"]),
            work_mode=spec["work_mode"],
            location=spec["location"],
            years_experience=spec["years_experience"],
            salary_range=spec["salary_range"],
            source="seed",
            status="active",
        )
        save_package(recruiter_id, pkg)

    return load_packages(recruiter_id)
