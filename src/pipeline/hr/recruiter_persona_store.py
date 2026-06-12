"""pipeline/hr/recruiter_persona_store.py — Persistent RecruiterPersona storage.

Stores the Recruiter Digital Twin Phase-1 "persona" (learned scoring-dimension
weight preferences — see recruiter_weight_learning.py) as its own JSON file,
separate from RecruiterProfile (recruiter_profile_store.py) and from the
Twin Fidelity report cached on RecruiterProfile.twin_fidelity
(recruiter_twin_fidelity.py).

Storage: data/hr_profiles/<recruiter_id>_persona.json
One file per recruiter_id. Thread-safe for single-process use.

This module is pure storage: load/save only. It never reads
recruiter_feedback events itself and never writes to RecruiterProfile.
"""
from __future__ import annotations

import json
import logging
import threading
from dataclasses import asdict
from pathlib import Path

from src.pipeline.hr.hr_schemas import RecruiterPersona

logger = logging.getLogger(__name__)

_DATA_DIR = Path("data/hr_profiles")
_lock = threading.Lock()


def _persona_path(recruiter_id: str) -> Path:
    return _DATA_DIR / f"{recruiter_id}_persona.json"


def _ensure_dir() -> None:
    _DATA_DIR.mkdir(parents=True, exist_ok=True)


def load_persona(recruiter_id: str, tenant_id: str = "demo-company") -> RecruiterPersona:
    """Load a recruiter's persona from disk, or return a fresh default."""
    path = _persona_path(recruiter_id)
    if path.exists():
        try:
            with open(path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            persona = RecruiterPersona(**{
                k: v for k, v in raw.items()
                if k in RecruiterPersona.__dataclass_fields__
            })
            persona.recruiter_id = recruiter_id
            return persona
        except Exception as exc:
            logger.warning("persona load failed for %s: %s — using default", recruiter_id, exc)
    return RecruiterPersona(recruiter_id=recruiter_id, tenant_id=tenant_id)


def save_persona(persona: RecruiterPersona) -> None:
    """Persist a recruiter's persona to disk."""
    _ensure_dir()
    path = _persona_path(persona.recruiter_id)
    with _lock:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(persona), f, ensure_ascii=False, indent=2)
