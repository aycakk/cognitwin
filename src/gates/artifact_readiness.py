"""gates/artifact_readiness.py — CogniTwin Artifact Readiness Check.

This is a CogniTwin-specific quality mechanism, NOT a Scrum Definition of Done.
It runs after the Gate Array (C1-C7) passes and before AC Validation (C8).

Checks:
  1. artifact_exists        — final_result is non-empty
  2. no_critical_violations — C1 (PII) and C4 (hallucination) gates passed
                              (only when those gates are present in the report)

Note: C8 (AC validation) is intentionally excluded — it runs as a
separate, explicit step after this check in sprint_loop.py.
"""

from __future__ import annotations


def check_artifact_readiness(
    final_result: str,
    gate_report: dict,
) -> tuple[bool, list[str]]:
    """Return (ready, failed_checks).

    Parameters
    ----------
    final_result : str
        The developer's output text.
    gate_report : dict
        The structured report from evaluate_all_gates().
    """
    failed: list[str] = []
    gates = gate_report.get("gates", {})

    if not (final_result or "").strip():
        failed.append("artifact_exists")

    for critical_gate in ("C1", "C4"):
        info = gates.get(critical_gate)
        if info is not None and not info.get("pass", True):
            failed.append(f"no_critical_violations ({critical_gate})")

    return (len(failed) == 0, failed)
