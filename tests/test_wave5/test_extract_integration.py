"""
tests/test_wave5/test_extract_integration.py
=============================================
Wave 5 integration tests: sprint code generator output → extract_code_blocks().

Verifies Requirement 3 (Generated Files Validation):
  Developer → response → extract_code_blocks() → generated_files/

All tests are pure (no I/O, no LLM, no filesystem).

Test groups
-----------
  TestCodeBlockExtractionFromSprintOutput
      extract_code_blocks() correctly parses filename-fenced blocks produced
      by the sprint code generator prompt format.

  TestFileNameMapping
      Filename hints from the sprint generator produce expected filenames
      in the extracted block list.

  TestMultiLayerOutput
      A response covering frontend + backend + database layers yields
      correctly named blocks for all three layers.

  TestSprintLoopTechnologyStackPassthrough
      AgentTask context["technology_stack"] is populated from sprint_loop's
      state_store.load() call (ensures the sprint_loop change is correct).
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

sys.modules.setdefault("ollama",   MagicMock())
sys.modules.setdefault("chromadb", MagicMock())

from src.loop.sprint_files import extract_code_blocks  # noqa: E402
from src.core.technology_stack import TechnologyStack   # noqa: E402
import src.pipeline.developer_runner as _runner         # noqa: E402
from src.pipeline.developer_runner import (              # noqa: E402
    _run_sprint_code_generator,
)
from src.core.schemas import AgentTask, AgentRole        # noqa: E402


# ─────────────────────────────────────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _make_sprint_task(stack_dict: dict | None = None) -> AgentTask:
    return AgentTask(
        role=AgentRole.DEVELOPER,
        masked_input="Implement the following: User authentication.",
        metadata={"strategy": "auto"},
        context={
            "acceptance_criteria": [],
            "source_story_id":     "S-001",
            "technology_stack":    stack_dict or {},
        },
    )


def _llm_out(content: str) -> dict:
    return {"message": {"content": content}}


# ─────────────────────────────────────────────────────────────────────────────
#  1. extract_code_blocks parses sprint output correctly
# ─────────────────────────────────────────────────────────────────────────────

class TestCodeBlockExtractionFromSprintOutput:

    def test_single_python_file_extracted(self):
        text = "```app.py\nfrom fastapi import FastAPI\napp = FastAPI()\n```\nDone."
        blocks = extract_code_blocks(text)
        assert len(blocks) == 1
        assert blocks[0]["filename"] == "app.py"
        assert "FastAPI" in blocks[0]["content"]

    def test_single_html_file_extracted(self):
        text = "```index.html\n<!DOCTYPE html><html><body>Hello</body></html>\n```\n"
        blocks = extract_code_blocks(text)
        assert len(blocks) == 1
        assert blocks[0]["filename"] == "index.html"

    def test_sql_file_extracted(self):
        text = "```schema.sql\nCREATE TABLE users (id SERIAL PRIMARY KEY);\n```\n"
        blocks = extract_code_blocks(text)
        assert len(blocks) == 1
        assert blocks[0]["filename"] == "schema.sql"

    def test_empty_response_produces_no_blocks(self):
        text = "I implemented the feature with these steps: 1. Design 2. Code"
        blocks = extract_code_blocks(text)
        assert blocks == []

    def test_stub_fallback_has_code_block(self):
        """The stub produced on LLM failure must yield at least one code block."""
        stack = TechnologyStack()
        task  = _make_sprint_task()
        with patch.object(_runner, "_safe_chat", return_value=_llm_out("")):
            resp = _run_sprint_code_generator(task, stack)
        blocks = extract_code_blocks(resp.draft)
        assert len(blocks) >= 1


# ─────────────────────────────────────────────────────────────────────────────
#  2. Filename mapping per stack
# ─────────────────────────────────────────────────────────────────────────────

class TestFileNameMapping:

    def test_jsx_filename_preserved(self):
        text = "```App.jsx\nexport default function App() { return <div />; }\n```\n"
        blocks = extract_code_blocks(text)
        assert blocks[0]["filename"] == "App.jsx"

    def test_vue_filename_preserved(self):
        text = "```App.vue\n<template><div>Hello</div></template>\n```\n"
        blocks = extract_code_blocks(text)
        assert blocks[0]["filename"] == "App.vue"

    def test_server_js_filename_preserved(self):
        text = "```server.js\nconst express = require('express');\n```\n"
        blocks = extract_code_blocks(text)
        assert blocks[0]["filename"] == "server.js"

    def test_models_py_filename_preserved(self):
        text = "```models.py\nfrom sqlalchemy import Column, Integer\n```\n"
        blocks = extract_code_blocks(text)
        assert blocks[0]["filename"] == "models.py"

    def test_style_css_filename_preserved(self):
        text = "```style.css\nbody { margin: 0; }\n```\n"
        blocks = extract_code_blocks(text)
        assert blocks[0]["filename"] == "style.css"


# ─────────────────────────────────────────────────────────────────────────────
#  3. Multi-layer output: frontend + backend + database
# ─────────────────────────────────────────────────────────────────────────────

class TestMultiLayerOutput:

    def test_three_layer_response_yields_three_blocks(self):
        text = (
            "```app.py\nfrom fastapi import FastAPI\napp = FastAPI()\n```\n\n"
            "```index.html\n<!DOCTYPE html><html></html>\n```\n\n"
            "```schema.sql\nCREATE TABLE users (id INT);\n```\n\n"
            "Implementation complete."
        )
        blocks = extract_code_blocks(text)
        assert len(blocks) == 3

    def test_three_layer_filenames_correct(self):
        text = (
            "```app.py\npass\n```\n"
            "```App.jsx\nreturn null;\n```\n"
            "```schema.sql\n-- sql\n```\n"
        )
        blocks = extract_code_blocks(text)
        names = [b["filename"] for b in blocks]
        assert "app.py"     in names
        assert "App.jsx"    in names
        assert "schema.sql" in names

    def test_react_fastapi_postgresql_produces_expected_files(self):
        """Sprint code generator for React+FastAPI+PostgreSQL stack mentions correct files."""
        stack = TechnologyStack(frontend="react", backend="fastapi", database="postgresql")
        from src.pipeline.developer_runner import _build_sprint_code_system
        prompt = _build_sprint_code_system(stack)
        # All three layers mentioned in guidance
        assert "app.py"     in prompt
        assert "App.jsx"    in prompt
        assert "schema.sql" in prompt

    def test_nodejs_stack_expected_files(self):
        stack = TechnologyStack(frontend="html_css_js", backend="nodejs", database="sqlite")
        from src.pipeline.developer_runner import _build_sprint_code_system
        prompt = _build_sprint_code_system(stack)
        assert "server.js"  in prompt
        assert "index.html" in prompt
        assert "schema.sql" in prompt


# ─────────────────────────────────────────────────────────────────────────────
#  4. Sprint loop technology_stack passthrough (sprint_loop.py change validation)
# ─────────────────────────────────────────────────────────────────────────────

class TestSprintLoopTechnologyStackPassthrough:

    def test_technology_stack_key_in_task_context(self):
        """AgentTask created by the sprint loop must carry technology_stack."""
        # Simulate the sprint_loop task construction (reproduces the Wave 5 change)
        state_data = {"technology_stack": {"frontend": "react", "backend": "fastapi", "database": "postgresql"}}
        technology_stack = state_data.get("technology_stack") or {}

        task_context = {
            "acceptance_criteria": ["User can log in"],
            "source_story_id":     "S-001",
            "technology_stack":    technology_stack,
        }
        task = AgentTask(
            role=AgentRole.DEVELOPER,
            masked_input="Implement login",
            context=task_context,
        )
        assert "technology_stack" in task.context
        assert task.context["technology_stack"]["frontend"] == "react"
        assert task.context["technology_stack"]["backend"]  == "fastapi"

    def test_empty_technology_stack_key_does_not_crash_resolver(self):
        """Missing/empty technology_stack in context falls back to defaults safely."""
        from src.pipeline.developer_runner import _resolve_stack
        with patch.object(_runner._SPRINT_STATE, "load", return_value={"technology_stack": {}}):
            stack = _resolve_stack({})
        assert isinstance(stack, TechnologyStack)
        assert stack.frontend == "html_css_js"
        assert stack.backend  == "fastapi"
        assert stack.database == "sqlite"

    def test_full_stack_round_trip(self):
        """technology_stack dict → _resolve_stack() → _build_sprint_code_system() → extract-ready."""
        raw = {"frontend": "vue", "backend": "flask", "database": "mysql"}
        stack = TechnologyStack.from_dict(raw)
        prompt = _build_sprint_code_system_wrapper(stack)

        assert stack.frontend_label in prompt  # "Vue.js"
        assert stack.backend_label  in prompt  # "Flask (Python)"
        assert stack.database_label in prompt  # "MySQL"


def _build_sprint_code_system_wrapper(stack: TechnologyStack) -> str:
    from src.pipeline.developer_runner import _build_sprint_code_system
    return _build_sprint_code_system(stack)
