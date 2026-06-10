"""observability/gate_metrics.py — per-turn gate + REDO metrics (JSONL sink).

Records one JSON line per student turn so operators can answer questions the
system could not before:
  • Which gates fail most often / trigger REDO?
  • How often does retrieval come up empty (blindspot rate)?
  • What is the average gate confidence per turn?
  • How frequently does the REDO loop run?

Self-contained and defensive: any failure is swallowed (metrics must never
break a chat response). The output path is overridable in tests.
"""

from __future__ import annotations

import datetime
import json
import logging
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)


def _metrics_path() -> Path:
    # src/observability/gate_metrics.py → project root is 2 levels up.
    return Path(__file__).resolve().parents[2] / "data" / "gate_metrics.jsonl"


def summarize_gate_report(gate_report: dict[str, Any]) -> dict[str, Any]:
    """Flatten a (rich or plain) gate report into a compact metrics dict.

    Works with both evaluate_all_gates() and evaluate_all_gates_rich() output —
    avg_confidence is included only when the rich variant supplied it.
    """
    gates = gate_report.get("gates", {}) or {}
    passes = {gid: bool(info.get("pass")) for gid, info in gates.items()}
    failing = [gid for gid, ok in passes.items() if not ok]
    out: dict[str, Any] = {
        "conjunction": bool(gate_report.get("conjunction", False)),
        "gate_pass": passes,
        "failing_gates": failing,
        "active_gates": list(gate_report.get("active_gates", list(gates.keys()))),
    }
    if "avg_confidence" in gate_report:
        out["avg_confidence"] = gate_report["avg_confidence"]
    return out


def record_gate_metrics(
    *,
    agent_role: str,
    intent: str,
    subintent: str,
    gate_report: dict[str, Any],
    redo_count: int,
    blindspot: bool,
    session_id: Optional[str] = None,
) -> None:
    """Append one metrics line for a completed turn. Never raises."""
    try:
        record = {
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "agent_role": agent_role,
            "intent": intent,
            "subintent": subintent,
            "redo_count": redo_count,
            "blindspot": blindspot,
            "session_id": session_id,
            **summarize_gate_report(gate_report),
        }
        path = _metrics_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception as exc:  # pragma: no cover - defensive
        logger.info("gate metrics record failed: %s", exc)
