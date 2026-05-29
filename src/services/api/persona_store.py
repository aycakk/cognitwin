"""services/api/persona_store.py — SQLite-backed persistent persona profile store.

Persists per-user behavioral persona dimensions across sessions.  Each request
that yields a fresh PersonaProfile extraction updates the stored record using
Exponential Moving Average (EMA) confidence tracking.  One row per user_hash.

EMA rule per dimension
  same value   →  new_conf = round(0.7 * old_conf + 0.3 * 1.0, 6)   (reinforce)
  value change →  new_conf = 0.5, new_value = fresh_value            (reset + adopt)

Storage path: $COGNITWIN_DATA_DIR/persona_profiles.db
              (default: data/persona_profiles.db)

The COGNITWIN_DATA_DIR env-var override lets a Docker deployment mount a
writable volume at an absolute path — identical to student_profile_store.py.

Locking: module-level threading.Lock (serialises writes within one process).
         Each public function opens a fresh sqlite3 connection inside the lock
         and closes it in a finally-block.  No module-level connection — that
         would require check_same_thread=False and is harder to mock in tests.

Test monkeypatching: override _DB_PATH before calling any public function, e.g.
    import src.services.api.persona_store as _ps
    _ps._DB_PATH = Path(tmpdir) / "test.db"
"""

from __future__ import annotations

import logging
import os
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from src.ingestion.persona_profiler import PersonaProfile

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
#  Module-level state  (monkeypatchable in tests)
# ─────────────────────────────────────────────────────────────────────────────

_DATA_DIR = Path(os.environ.get("COGNITWIN_DATA_DIR", "data"))
_DB_PATH: Path = _DATA_DIR / "persona_profiles.db"
_lock = threading.Lock()

_EMA_KEEP: float = 0.7   # weight applied to current stored confidence
_EMA_NEW: float  = 0.3   # weight applied to a fresh confirming signal

# Default values written when a new user row is created.
_DEFAULTS: dict[str, object] = {
    "answer_style":       "detailed",
    "answer_style_conf":  0.5,
    "study_behavior":     "regular",
    "study_behavior_conf": 0.5,
    "planning_pref":      "weekly_distributed",
    "planning_pref_conf": 0.5,
    "learning_style":     "concept_focused",
    "learning_style_conf": 0.5,
    "interaction_count":  0,
}

_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS persona_profiles (
    user_hash              TEXT    PRIMARY KEY,
    answer_style           TEXT    NOT NULL DEFAULT 'detailed',
    answer_style_conf      REAL    NOT NULL DEFAULT 0.5,
    study_behavior         TEXT    NOT NULL DEFAULT 'regular',
    study_behavior_conf    REAL    NOT NULL DEFAULT 0.5,
    planning_pref          TEXT    NOT NULL DEFAULT 'weekly_distributed',
    planning_pref_conf     REAL    NOT NULL DEFAULT 0.5,
    learning_style         TEXT    NOT NULL DEFAULT 'concept_focused',
    learning_style_conf    REAL    NOT NULL DEFAULT 0.5,
    interaction_count      INTEGER NOT NULL DEFAULT 0,
    last_updated           TEXT    NOT NULL
)
"""

# ─────────────────────────────────────────────────────────────────────────────
#  Private helpers
# ─────────────────────────────────────────────────────────────────────────────

def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _ensure_dir() -> None:
    """Create the data directory (and parents) if absent."""
    try:
        _DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise RuntimeError(
            f"persona_store: cannot create data dir {_DB_PATH.parent!r}: {exc}. "
            "Set COGNITWIN_DATA_DIR to a writable path."
        ) from exc


def _get_conn() -> sqlite3.Connection:
    """Open a new sqlite3 connection with Row factory enabled."""
    conn = sqlite3.connect(str(_DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def _ensure_table(conn: sqlite3.Connection) -> None:
    """Create the persona_profiles table if it does not already exist."""
    conn.execute(_CREATE_TABLE_SQL)
    conn.commit()


def _ema(stored_val: str, stored_conf: float, fresh_val: str) -> tuple[str, float]:
    """Apply EMA update to a single persona dimension.

    Returns (new_value, new_confidence).
    """
    if fresh_val == stored_val:
        return stored_val, round(_EMA_KEEP * stored_conf + _EMA_NEW * 1.0, 6)
    # Contradiction: accept new signal, reset confidence to neutral.
    return fresh_val, 0.5


def _row_to_dict(row: sqlite3.Row) -> dict:
    """Convert a sqlite3.Row to a plain Python dict."""
    return dict(row)


def _default_row(user_hash: str) -> dict:
    """Return a defaults dict for a new user (not yet in DB)."""
    return {
        "user_hash":           user_hash,
        "answer_style":        "detailed",
        "answer_style_conf":   0.5,
        "study_behavior":      "regular",
        "study_behavior_conf": 0.5,
        "planning_pref":       "weekly_distributed",
        "planning_pref_conf":  0.5,
        "learning_style":      "concept_focused",
        "learning_style_conf": 0.5,
        "interaction_count":   0,
        "last_updated":        _now_iso(),
    }


# ─────────────────────────────────────────────────────────────────────────────
#  Public API
# ─────────────────────────────────────────────────────────────────────────────

def get_or_create_persona(user_hash: str) -> dict:
    """Return the stored persona for *user_hash*, creating a default row if absent.

    Thread-safe.  Raises RuntimeError if the data directory cannot be created.

    Return dict keys:
        user_hash, answer_style, answer_style_conf,
        study_behavior, study_behavior_conf,
        planning_pref, planning_pref_conf,
        learning_style, learning_style_conf,
        interaction_count, last_updated
    """
    with _lock:
        _ensure_dir()
        conn = _get_conn()
        try:
            _ensure_table(conn)
            row = conn.execute(
                "SELECT * FROM persona_profiles WHERE user_hash = ?",
                (user_hash,),
            ).fetchone()
            if row is not None:
                return _row_to_dict(row)
            # New user — insert defaults and return them.
            now = _now_iso()
            conn.execute(
                """INSERT INTO persona_profiles
                   (user_hash,
                    answer_style, answer_style_conf,
                    study_behavior, study_behavior_conf,
                    planning_pref, planning_pref_conf,
                    learning_style, learning_style_conf,
                    interaction_count, last_updated)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                (user_hash,
                 "detailed",            0.5,
                 "regular",             0.5,
                 "weekly_distributed",  0.5,
                 "concept_focused",     0.5,
                 0, now),
            )
            conn.commit()
            return {
                "user_hash":           user_hash,
                "answer_style":        "detailed",
                "answer_style_conf":   0.5,
                "study_behavior":      "regular",
                "study_behavior_conf": 0.5,
                "planning_pref":       "weekly_distributed",
                "planning_pref_conf":  0.5,
                "learning_style":      "concept_focused",
                "learning_style_conf": 0.5,
                "interaction_count":   0,
                "last_updated":        now,
            }
        finally:
            conn.close()


def update_persona(user_hash: str, fresh: "PersonaProfile") -> dict:
    """EMA-update the stored persona with a freshly extracted PersonaProfile.

    - If the stored value equals the fresh value: confidence increases.
    - If they differ: value changes to fresh, confidence resets to 0.5.
    - interaction_count is incremented on every call.
    - last_updated is set to now (UTC ISO-8601).

    NOTE: does NOT call get_or_create_persona() internally — that would
    deadlock on _lock.  The fetch is duplicated inline.

    Returns the updated row dict (same schema as get_or_create_persona).
    """
    with _lock:
        _ensure_dir()
        conn = _get_conn()
        try:
            _ensure_table(conn)
            row = conn.execute(
                "SELECT * FROM persona_profiles WHERE user_hash = ?",
                (user_hash,),
            ).fetchone()
            stored = _row_to_dict(row) if row is not None else _default_row(user_hash)

            new_answer,  new_answer_conf  = _ema(
                stored["answer_style"],  stored["answer_style_conf"],
                fresh.preferred_answer_style,
            )
            new_study,   new_study_conf   = _ema(
                stored["study_behavior"], stored["study_behavior_conf"],
                fresh.study_behavior,
            )
            new_plan,    new_plan_conf    = _ema(
                stored["planning_pref"],  stored["planning_pref_conf"],
                fresh.planning_preference,
            )
            new_learn,   new_learn_conf   = _ema(
                stored["learning_style"], stored["learning_style_conf"],
                fresh.learning_style,
            )
            now       = _now_iso()
            new_count = stored["interaction_count"] + 1

            conn.execute(
                """INSERT OR REPLACE INTO persona_profiles
                   (user_hash,
                    answer_style, answer_style_conf,
                    study_behavior, study_behavior_conf,
                    planning_pref, planning_pref_conf,
                    learning_style, learning_style_conf,
                    interaction_count, last_updated)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                (user_hash,
                 new_answer, new_answer_conf,
                 new_study,  new_study_conf,
                 new_plan,   new_plan_conf,
                 new_learn,  new_learn_conf,
                 new_count,  now),
            )
            conn.commit()
            return {
                "user_hash":           user_hash,
                "answer_style":        new_answer,
                "answer_style_conf":   new_answer_conf,
                "study_behavior":      new_study,
                "study_behavior_conf": new_study_conf,
                "planning_pref":       new_plan,
                "planning_pref_conf":  new_plan_conf,
                "learning_style":      new_learn,
                "learning_style_conf": new_learn_conf,
                "interaction_count":   new_count,
                "last_updated":        now,
            }
        finally:
            conn.close()


def stored_to_persona_profile(row: dict) -> "PersonaProfile":
    """Convert a stored persona row back to a PersonaProfile dataclass.

    Used to pass the stored profile into pipeline functions that expect a
    PersonaProfile (e.g. to_full_block(), _build_study_output()).
    """
    from src.ingestion.persona_profiler import PersonaProfile  # lazy import — avoids circulars
    return PersonaProfile(
        preferred_answer_style=row["answer_style"],
        study_behavior=row["study_behavior"],
        planning_preference=row["planning_pref"],
        learning_style=row["learning_style"],
    )


def nudge_confidence_down(user_hash: str, threshold: float = 0.7, decay: float = 0.15) -> bool:
    """Lower confidence on dimensions above *threshold* by *decay*.

    Called by the feedback endpoint on rejection to allow EMA to re-learn.
    Thread-safe.  Returns True if at least one dimension was adjusted.
    """
    dims = ("answer_style", "study_behavior", "planning_pref", "learning_style")
    with _lock:
        _ensure_dir()
        conn = _get_conn()
        _ensure_table(conn)
        row = conn.execute(
            "SELECT * FROM persona_profiles WHERE user_hash = ?", (user_hash,)
        ).fetchone()
        if row is None:
            return False
        stored = _row_to_dict(row)
        set_clauses, params = [], []
        for dim in dims:
            conf_key = f"{dim}_conf"
            if stored.get(conf_key, 0.5) > threshold:
                new_conf = round(max(0.5, stored[conf_key] - decay), 3)
                set_clauses.append(f"{conf_key} = ?")
                params.append(new_conf)
        if not set_clauses:
            return False
        conn.execute(
            f"UPDATE persona_profiles SET {', '.join(set_clauses)} WHERE user_hash = ?",
            params + [user_hash],
        )
        conn.commit()
    return True


def serialize_persona_row(row: Optional[dict]) -> Optional[dict]:
    """Return a JSON-safe subset of a stored row for the API response.

    Omits confidence fields (internal state) and exposes only what the UI needs.
    Returns None when *row* is None (no stored profile for this user).
    """
    if row is None:
        return None
    return {
        "answer_style":      row["answer_style"],
        "study_behavior":    row["study_behavior"],
        "planning_pref":     row["planning_pref"],
        "learning_style":    row["learning_style"],
        "interaction_count": row["interaction_count"],
        "last_updated":      row["last_updated"],
    }
