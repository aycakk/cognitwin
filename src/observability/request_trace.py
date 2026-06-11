"""observability/request_trace.py — per-request trace for the student chat.

Goal: during a demo, if anything goes wrong for a given user/request, you can
follow it from the logs. Every chat request gets a short `trace_id` that is:
  • returned to the client in the response body and the `X-Trace-Id` header,
  • written as ONE structured JSON line to data/student_trace.jsonl,
  • emitted as one readable line in the container logs.

So you can `grep <trace_id> data/student_trace.jsonl` (or scan docker logs) and
see exactly what happened: which path ran, what was retrieved, which gates
passed, how long it took, and — on failure — the error and traceback.

Defensive by design: tracing must never break a response.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger("student.trace")

# The app configures no root logging, so INFO-level app logs are otherwise
# swallowed. Give this logger its own stdout handler so the human-readable
# trace line ALWAYS shows up in `docker logs cognitwin-api` — that's the whole
# point of being able to follow a request from the logs during a demo.
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(asctime)s [student.trace] %(message)s"))
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False


def _trace_path() -> Path:
    # src/observability/request_trace.py → project root is 2 levels up.
    return Path(__file__).resolve().parents[2] / "data" / "student_trace.jsonl"


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_trace(record: dict[str, Any]) -> None:
    """Append one trace line (JSONL) and emit a readable log line. Never raises."""
    try:
        record.setdefault("ts", now_iso())
        path = _trace_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception as exc:  # pragma: no cover - defensive
        logger.info("trace write failed: %s", exc)

    # Human-followable one-liner for `docker logs`.
    try:
        status = record.get("status", "?")
        emoji = "✅" if status == "ok" else "❌"
        logger.info(
            "%s [TRACE %s] status=%s path=%s intent=%s/%s sources=%s "
            "gates=%s conf=%s redo=%s dur=%sms user=%s%s",
            emoji,
            record.get("trace_id"),
            status,
            record.get("path"),
            record.get("intent"), record.get("subintent"),
            record.get("sources"),
            "PASS" if record.get("gate_conjunction") else record.get("failing_gates"),
            record.get("confidence"),
            record.get("redo_count"),
            record.get("duration_ms"),
            record.get("user_hash"),
            (f" ERROR={record.get('error')}" if status != "ok" else ""),
        )
    except Exception:  # pragma: no cover
        pass
