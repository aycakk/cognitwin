"""Unit tests for the per-request trace writer."""

import json

import pytest

from src.observability import request_trace


@pytest.fixture()
def trace_file(tmp_path, monkeypatch):
    target = tmp_path / "student_trace.jsonl"
    monkeypatch.setattr(request_trace, "_trace_path", lambda: target)
    return target


class TestWriteTrace:
    def test_writes_one_jsonl_line_with_ts(self, trace_file):
        request_trace.write_trace({
            "trace_id": "abc123", "status": "ok", "path": "pipeline",
            "intent": "course_memory", "sources": 2,
        })
        lines = trace_file.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 1
        rec = json.loads(lines[0])
        assert rec["trace_id"] == "abc123"
        assert rec["status"] == "ok"
        assert "ts" in rec  # auto-stamped

    def test_appends_across_calls(self, trace_file):
        for i in range(3):
            request_trace.write_trace({"trace_id": f"t{i}", "status": "ok"})
        assert len(trace_file.read_text().strip().splitlines()) == 3

    def test_error_record_preserved(self, trace_file):
        request_trace.write_trace({
            "trace_id": "err1", "status": "error",
            "error": "NameError: x", "traceback": "Traceback...",
        })
        rec = json.loads(trace_file.read_text().strip())
        assert rec["status"] == "error"
        assert rec["error"] == "NameError: x"

    def test_never_raises_on_bad_path(self, monkeypatch):
        monkeypatch.setattr(
            request_trace, "_trace_path",
            lambda: (_ for _ in ()).throw(OSError("boom")),
        )
        # Must not raise even though the path resolver explodes.
        request_trace.write_trace({"trace_id": "x", "status": "ok"})
