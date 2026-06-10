"""Unit tests for Faz 4 — gate metrics sink + eval harness intent layer."""

import json

import pytest

from src.observability import gate_metrics


# ─────────────────────────────────────────────────────────────────────────────
#  summarize_gate_report
# ─────────────────────────────────────────────────────────────────────────────

class TestSummarize:
    _PLAIN = {
        "conjunction": False,
        "gates": {
            "C1": {"pass": True, "evidence": "ok"},
            "C2": {"pass": False, "evidence": "ungrounded"},
        },
        "active_gates": ["C1", "C2"],
    }

    def test_plain_report(self):
        s = gate_metrics.summarize_gate_report(self._PLAIN)
        assert s["conjunction"] is False
        assert s["gate_pass"] == {"C1": True, "C2": False}
        assert s["failing_gates"] == ["C2"]
        assert "avg_confidence" not in s

    def test_rich_report_includes_confidence(self):
        rich = {**self._PLAIN, "avg_confidence": 0.83}
        s = gate_metrics.summarize_gate_report(rich)
        assert s["avg_confidence"] == 0.83

    def test_empty_report_is_safe(self):
        s = gate_metrics.summarize_gate_report({})
        assert s["conjunction"] is False
        assert s["gate_pass"] == {}
        assert s["failing_gates"] == []


# ─────────────────────────────────────────────────────────────────────────────
#  record_gate_metrics
# ─────────────────────────────────────────────────────────────────────────────

class TestRecord:
    @pytest.fixture()
    def metrics_file(self, tmp_path, monkeypatch):
        target = tmp_path / "gate_metrics.jsonl"
        monkeypatch.setattr(gate_metrics, "_metrics_path", lambda: target)
        return target

    def test_writes_one_jsonl_line(self, metrics_file):
        gate_metrics.record_gate_metrics(
            agent_role="StudentAgent",
            intent="exam_prep",
            subintent="exam_strategy",
            gate_report={"conjunction": True, "gates": {"C2": {"pass": True}}, "avg_confidence": 0.9},
            redo_count=1,
            blindspot=False,
            session_id="s1",
        )
        lines = metrics_file.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 1
        rec = json.loads(lines[0])
        assert rec["agent_role"] == "StudentAgent"
        assert rec["intent"] == "exam_prep"
        assert rec["redo_count"] == 1
        assert rec["blindspot"] is False
        assert rec["conjunction"] is True
        assert rec["avg_confidence"] == 0.9

    def test_appends_across_calls(self, metrics_file):
        for i in range(3):
            gate_metrics.record_gate_metrics(
                agent_role="StudentAgent", intent="academic_qa", subintent="concept_explanation",
                gate_report={"conjunction": True, "gates": {}}, redo_count=0, blindspot=False,
            )
        lines = metrics_file.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 3

    def test_never_raises_on_bad_path(self, monkeypatch):
        # Point at an un-writable location; the function must swallow the error.
        monkeypatch.setattr(gate_metrics, "_metrics_path", lambda: (_ for _ in ()).throw(OSError("boom")))
        gate_metrics.record_gate_metrics(
            agent_role="X", intent="i", subintent="s",
            gate_report={}, redo_count=0, blindspot=True,
        )  # no exception


# ─────────────────────────────────────────────────────────────────────────────
#  Eval harness — intent layer (regex baseline must clear the CI threshold)
# ─────────────────────────────────────────────────────────────────────────────

class TestEvalIntent:
    def _run(self, monkeypatch):
        monkeypatch.delenv("STUDENT_INTENT_LLM", raising=False)  # regex baseline
        import importlib.util
        from pathlib import Path
        path = Path(__file__).resolve().parent / "eval" / "run_eval.py"
        spec = importlib.util.spec_from_file_location("run_eval", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod, mod._load_cases()

    def test_golden_set_loads(self, monkeypatch):
        _mod, cases = self._run(monkeypatch)
        assert len(cases) >= 20
        for c in cases:
            assert "message" in c and "expected_intent" in c and "expected_subintent" in c

    def test_regex_baseline_clears_threshold(self, monkeypatch):
        mod, cases = self._run(monkeypatch)
        result = mod.eval_intent(cases)
        # Regex-only baseline should classify intent correctly for the bulk of
        # realistic queries. The remaining gap is what the LLM fallback targets.
        assert result["intent_accuracy"] >= 0.70, result["misses"]
