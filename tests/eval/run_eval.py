#!/usr/bin/env python3
"""tests/eval/run_eval.py — student-agent evaluation harness.

Two layers:

  1. INTENT (always runnable, no heavy deps)
     Runs the hybrid classifier over the golden set and reports intent /
     subintent / exact-match accuracy. With STUDENT_INTENT_LLM unset this
     measures the pure-regex baseline; set STUDENT_INTENT_LLM=1 to measure the
     hybrid path and see the gap the LLM fallback closes.

  2. PIPELINE (opt-in via --full; needs ChromaDB + an LLM provider)
     Runs each case through run_pipeline and reports blindspot precision/recall
     and gate-pass rate. Skipped automatically when the stack is unavailable.

Usage:
    python tests/eval/run_eval.py [--full] [--threshold 0.70]

Exits non-zero when intent accuracy is below --threshold (CI gate).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Allow running as a bare script (`python tests/eval/run_eval.py`) by putting
# the project root on sys.path before importing `src.*`.
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

_GOLDEN = Path(__file__).resolve().parent / "student_golden.jsonl"


def _load_cases() -> list[dict]:
    cases: list[dict] = []
    with _GOLDEN.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                cases.append(json.loads(line))
    return cases


def eval_intent(cases: list[dict]) -> dict:
    """Classify every case and tally intent / subintent / exact-match accuracy."""
    from src.services.api.student_intent import classify_message

    n = len(cases)
    intent_hits = sub_hits = exact_hits = 0
    misses: list[str] = []
    for c in cases:
        intent, sub = classify_message(c["message"], c.get("mode"))
        i_ok = intent == c["expected_intent"]
        s_ok = sub == c["expected_subintent"]
        intent_hits += i_ok
        sub_hits += s_ok
        exact_hits += i_ok and s_ok
        if not (i_ok and s_ok):
            misses.append(
                f"  {c['message'][:46]!r:50} got=({intent},{sub}) "
                f"exp=({c['expected_intent']},{c['expected_subintent']})"
            )
    return {
        "n": n,
        "intent_accuracy": intent_hits / n if n else 0.0,
        "subintent_accuracy": sub_hits / n if n else 0.0,
        "exact_accuracy": exact_hits / n if n else 0.0,
        "misses": misses,
    }


def eval_pipeline(cases: list[dict]) -> dict | None:
    """Run the full pipeline and tally blindspot + gate metrics. None if unavailable."""
    try:
        from src.core.schemas import AgentTask, AgentRole
        from src.pipeline.student_runner import run_pipeline
    except Exception as exc:
        print(f"[pipeline] unavailable ({exc}); skipping --full layer")
        return None

    tp = fp = fn = gate_pass = 0
    ran = 0
    for c in cases:
        try:
            task = AgentTask(
                session_id="eval",
                role=AgentRole.STUDENT,
                masked_input=c["message"],
                intent=c["expected_intent"],
                subintent=c["expected_subintent"],
            )
            resp = run_pipeline(task)
        except Exception as exc:
            print(f"[pipeline] case failed ({exc}); skipping --full layer")
            return None
        ran += 1
        said_blindspot = "bulamadım" in (resp.draft or "").lower()
        expect_blindspot = bool(c.get("expect_blindspot"))
        tp += said_blindspot and expect_blindspot
        fp += said_blindspot and not expect_blindspot
        fn += (not said_blindspot) and expect_blindspot
        gate_pass += resp.status.value == "COMPLETED"
    precision = tp / (tp + fp) if (tp + fp) else 1.0
    recall = tp / (tp + fn) if (tp + fn) else 1.0
    return {
        "ran": ran,
        "blindspot_precision": precision,
        "blindspot_recall": recall,
        "gate_pass_rate": gate_pass / ran if ran else 0.0,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="also run the live pipeline layer")
    ap.add_argument("--threshold", type=float, default=0.70, help="min intent accuracy")
    args = ap.parse_args()

    cases = _load_cases()
    print(f"=== Student Agent Eval — {len(cases)} cases ===")
    hybrid = os.environ.get("STUDENT_INTENT_LLM", "").lower() in {"1", "true", "yes"}
    print(f"intent mode: {'hybrid (regex+LLM)' if hybrid else 'regex-only baseline'}")

    intent = eval_intent(cases)
    print("\n-- INTENT --")
    print(f"  intent accuracy   : {intent['intent_accuracy']:.2%}")
    print(f"  subintent accuracy: {intent['subintent_accuracy']:.2%}")
    print(f"  exact match       : {intent['exact_accuracy']:.2%}")
    if intent["misses"]:
        print("  misses:")
        for m in intent["misses"]:
            print(m)

    if args.full:
        print("\n-- PIPELINE --")
        pipe = eval_pipeline(cases)
        if pipe:
            print(f"  ran               : {pipe['ran']}")
            print(f"  blindspot precision: {pipe['blindspot_precision']:.2%}")
            print(f"  blindspot recall   : {pipe['blindspot_recall']:.2%}")
            print(f"  gate pass rate     : {pipe['gate_pass_rate']:.2%}")

    ok = intent["intent_accuracy"] >= args.threshold
    print(f"\nRESULT: intent accuracy {intent['intent_accuracy']:.2%} "
          f"{'>=' if ok else '<'} threshold {args.threshold:.2%} → {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
