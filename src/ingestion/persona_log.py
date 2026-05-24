"""src/ingestion/persona_log.py — lightweight JSONL observability for the persona pipeline.

Writes append-only JSONL records to data/student_persona_logs/.
Never raises — logging failure must never block the main pipeline.

Usage:
    from src.ingestion.persona_log import append_log
    append_log("footprint_ingestion.jsonl", {"event": "footprint_ingested", ...})
    append_log("personal_retrieval.jsonl",  {"event": "personal_retrieval", ...})

Rules:
- Do NOT log raw footprint content.
- Do NOT log raw user_id — only user_hash.
- Create parent directory automatically.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone

_LOG_DIR = os.path.join(
    os.path.dirname(  # src/ingestion  → src
        os.path.dirname(
            os.path.abspath(__file__)
        )
    ),
    os.pardir,        # src → project root
    "data",
    "student_persona_logs",
)
# Normalise the path so ".." doesn't appear in log output
_LOG_DIR = os.path.normpath(_LOG_DIR)

_logger = logging.getLogger(__name__)


def now_iso() -> str:
    """Return current UTC time as ISO-8601 string."""
    return datetime.now(tz=timezone.utc).isoformat()


def append_log(filename: str, record: dict) -> None:
    """Append *record* as one JSON line to data/student_persona_logs/<filename>.

    *filename* should be one of:
        "footprint_ingestion.jsonl"
        "personal_retrieval.jsonl"

    All failures are swallowed; a WARNING is emitted via the module logger.
    """
    try:
        os.makedirs(_LOG_DIR, exist_ok=True)
        path = os.path.join(_LOG_DIR, filename)
        line = json.dumps(record, ensure_ascii=False, default=str)
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except Exception as exc:  # noqa: BLE001
        _logger.warning("[PERSONA_LOG] Failed to write %s: %s", filename, exc)


def log_feedback(
    user_hash: str,
    message_id: str,
    accepted: bool,
    docs_updated: int,
    persona_updated: bool,
    comment: str = "",
) -> None:
    """Append one feedback event to feedback.jsonl.

    Rules:
    - Never log raw comment text if it contains PII (caller's responsibility).
    - Never log raw user_id — only user_hash.
    """
    append_log("feedback.jsonl", {
        "timestamp": now_iso(),
        "event": "student_feedback",
        "user_hash": user_hash,
        "message_id": message_id,
        "accepted": accepted,
        "docs_updated": docs_updated,
        "persona_updated": persona_updated,
        "has_comment": bool(comment),
    })
