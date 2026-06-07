"""
tests/test_wave5/test_sprint_code_generator.py
===============================================
Wave 5 tests for the sprint code generation path in developer_runner.py.

All tests are no-filesystem, no-network.  LLM calls (_safe_chat) are patched.

Test groups
-----------
  TestSprintPathRouting
      _process_developer_message() routes to sprint code generator when
      source_story_id is in task context and workflow_step is absent.
      All other paths (workflow mode, no source_story_id) are unaffected.

  TestSprintCodeGeneratorOutput
      _run_sprint_code_generator() returns AgentResponse with code blocks,
      correct artifact_type, and stack-appropriate content.

  TestSprintCodeGeneratorFallback
      When LLM returns empty output, a stub code block is produced so
      downstream gate evaluation can still run.

  TestStackInjectionInSystemPrompt
      The LLM system prompt forwarded to _safe_chat contains the
      correct technology stack labels from task.context.
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch, call

import pytest

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

sys.modules.setdefault("ollama",   MagicMock())
sys.modules.setdefault("chromadb", MagicMock())

from src.core.schemas import AgentTask, AgentRole, TaskStatus  # noqa: E402
from src.core.technology_stack import TechnologyStack            # noqa: E402
import src.pipeline.developer_runner as _runner                 # noqa: E402
from src.pipeline.developer_runner import (                      # noqa: E402
    _process_developer_message,
    _run_sprint_code_generator,
)


# ─────────────────────────────────────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _make_sprint_task(
    query: str = "Implement the following: User login.",
    story_id: str = "S-001",
    stack: dict | None = None,
) -> AgentTask:
    """Build a minimal AgentTask that mimics sprint_loop construction."""
    return AgentTask(
        role=AgentRole.DEVELOPER,
        masked_input=query,
        metadata={"strategy": "auto", "source_story_id": story_id},
        context={
            "acceptance_criteria": ["User can log in with email and password"],
            "source_story_id":     story_id,
            "technology_stack":    stack or {"frontend": "react", "backend": "fastapi", "database": "postgresql"},
        },
    )


def _llm_response(content: str) -> dict:
    return {"message": {"content": content}}


# ─────────────────────────────────────────────────────────────────────────────
#  1. Sprint path routing
# ─────────────────────────────────────────────────────────────────────────────

class TestSprintPathRouting:

    def test_source_story_id_routes_to_sprint_generator(self):
        """When source_story_id is present and no workflow_step, sprint code path fires."""
        task = _make_sprint_task()
        llm_output = "```app.py\nprint('hello')\n```\nDone."

        with patch.object(_runner, "_safe_chat", return_value=_llm_response(llm_output)) as mock_chat:
            resp = _process_developer_message(task)

        # LLM was called exactly once via the sprint code generator
        mock_chat.assert_called_once()
        # System prompt should contain TECHNOLOGY STACK block
        system_msg = mock_chat.call_args[0][1][0]["content"]
        assert "TECHNOLOGY STACK" in system_msg
        # Response uses "code" artifact_type
        assert resp.artifact_type == "code"
        assert resp.agent_role    == AgentRole.DEVELOPER

    def test_workflow_step_developer_does_not_trigger_sprint_path(self):
        """workflow_step='developer' goes to _run_workflow_developer, not sprint path."""
        task = AgentTask(
            role=AgentRole.DEVELOPER,
            masked_input="SM plan content",
            context={
                "workflow_step": "developer",
                "sm_output":     "Sprint plan with S-001",
                "po_output":     "User stories",
                "source_story_id": "S-001",  # even if present
            },
        )
        with patch.object(_runner, "_safe_chat", return_value=_llm_response("Plan output")) as mock_chat:
            resp = _process_developer_message(task)

        mock_chat.assert_called_once()
        # Workflow path sets artifact_type to "text_plan"
        assert resp.artifact_type == "text_plan"

    def test_no_source_story_id_does_not_trigger_sprint_path(self, monkeypatch):
        """Interactive developer query without source_story_id goes to orchestrator path."""
        task = AgentTask(
            role=AgentRole.DEVELOPER,
            masked_input="How does the pipeline work?",
            context={},  # no source_story_id
        )
        # Patch orchestrator.run to avoid real LLM
        mock_orch = MagicMock()
        mock_orch.run.return_value = {"solution": "explanation here"}
        monkeypatch.setattr(_runner, "DevelopmentTeamOrchestrator", lambda **kw: mock_orch)
        # Patch _safe_chat for REDO loop
        with patch.object(_runner, "_safe_chat", return_value=_llm_response("ok")):
            with patch.object(_runner, "run_redo_loop", return_value=("explanation here", False)):
                resp = _process_developer_message(task)

        # Orchestrator was invoked (sprint path was NOT taken)
        mock_orch.run.assert_called_once()
        assert resp.artifact_type == "text_plan"

    def test_use_modular_agents_false_preserved(self):
        """USE_MODULAR_AGENTS=False default is respected — no v2 path taken."""
        assert _runner.USE_MODULAR_AGENTS is False  # default


# ─────────────────────────────────────────────────────────────────────────────
#  2. _run_sprint_code_generator output contract
# ─────────────────────────────────────────────────────────────────────────────

class TestSprintCodeGeneratorOutput:

    def test_returns_agent_response(self):
        stack = TechnologyStack(frontend="react", backend="fastapi", database="postgresql")
        task  = _make_sprint_task(stack=stack.to_dict())
        llm_output = "```app.py\nfrom fastapi import FastAPI\napp = FastAPI()\n```\nDone."
        with patch.object(_runner, "_safe_chat", return_value=_llm_response(llm_output)):
            resp = _run_sprint_code_generator(task, stack)

        assert resp.task_id   == task.task_id
        assert resp.agent_role == AgentRole.DEVELOPER
        assert resp.artifact_type == "code"

    def test_status_completed_for_valid_output(self):
        stack = TechnologyStack()
        task  = _make_sprint_task()
        llm_output = "```app.py\nprint('hello')\n```\nDone."
        with patch.object(_runner, "_safe_chat", return_value=_llm_response(llm_output)):
            resp = _run_sprint_code_generator(task, stack)
        assert resp.status == TaskStatus.COMPLETED

    def test_draft_contains_llm_output(self):
        stack = TechnologyStack()
        task  = _make_sprint_task()
        llm_output = "```index.html\n<html><body>Hello</body></html>\n```\nPage created."
        with patch.object(_runner, "_safe_chat", return_value=_llm_response(llm_output)):
            resp = _run_sprint_code_generator(task, stack)
        assert llm_output in resp.draft

    def test_multi_file_output_preserved(self):
        stack = TechnologyStack(frontend="react", backend="fastapi", database="postgresql")
        task  = _make_sprint_task()
        llm_output = (
            "```app.py\nfrom fastapi import FastAPI\napp = FastAPI()\n```\n\n"
            "```App.jsx\nexport default function App() { return <div>Hello</div>; }\n```\n\n"
            "```schema.sql\nCREATE TABLE users (id SERIAL PRIMARY KEY);\n```\n\n"
            "Implemented login endpoint."
        )
        with patch.object(_runner, "_safe_chat", return_value=_llm_response(llm_output)):
            resp = _run_sprint_code_generator(task, stack)
        # All code blocks present in draft
        assert "```app.py" in resp.draft
        assert "```App.jsx" in resp.draft
        assert "```schema.sql" in resp.draft


# ─────────────────────────────────────────────────────────────────────────────
#  3. Fallback on LLM failure / empty output
# ─────────────────────────────────────────────────────────────────────────────

class TestSprintCodeGeneratorFallback:

    def test_empty_llm_response_produces_stub_code_block(self):
        stack = TechnologyStack()
        task  = _make_sprint_task()
        with patch.object(_runner, "_safe_chat", return_value=_llm_response("")):
            resp = _run_sprint_code_generator(task, stack)
        # Must contain a code block even on empty LLM output
        assert "```" in resp.draft

    def test_llm_exception_produces_stub_code_block(self):
        stack = TechnologyStack()
        task  = _make_sprint_task()
        with patch.object(_runner, "_safe_chat", side_effect=RuntimeError("Ollama timeout")):
            resp = _run_sprint_code_generator(task, stack)
        # Stub fallback must contain a code block
        assert "```" in resp.draft
        assert resp.status == TaskStatus.COMPLETED  # stub is still valid

    def test_short_llm_response_triggers_stub(self):
        stack = TechnologyStack()
        task  = _make_sprint_task()
        with patch.object(_runner, "_safe_chat", return_value=_llm_response("ok")):
            resp = _run_sprint_code_generator(task, stack)
        assert "```" in resp.draft


# ─────────────────────────────────────────────────────────────────────────────
#  4. Stack labels appear in the LLM system prompt
# ─────────────────────────────────────────────────────────────────────────────

class TestStackInjectionInSystemPrompt:

    def _capture_system_prompt(self, stack_dict: dict, query: str = "Implement login.") -> str:
        """Run the sprint code generator and return the system prompt that was sent to the LLM."""
        task = _make_sprint_task(query=query, stack=stack_dict)
        captured: list[str] = []

        def _fake_chat(model, messages, **kwargs):
            captured.append(messages[0]["content"])  # system message
            return _llm_response("```app.py\npass\n```\nDone.")

        with patch.object(_runner, "_safe_chat", side_effect=_fake_chat):
            _process_developer_message(task)

        return captured[0] if captured else ""

    def test_react_fastapi_postgresql_in_prompt(self):
        raw = {"frontend": "react", "backend": "fastapi", "database": "postgresql"}
        prompt = self._capture_system_prompt(raw)
        assert "React"      in prompt
        assert "FastAPI"    in prompt
        assert "PostgreSQL" in prompt

    def test_vue_flask_sqlite_in_prompt(self):
        raw = {"frontend": "vue", "backend": "flask", "database": "sqlite"}
        prompt = self._capture_system_prompt(raw)
        assert "Vue"    in prompt
        assert "Flask"  in prompt
        assert "SQLite" in prompt

    def test_nodejs_mongodb_in_prompt(self):
        raw = {"frontend": "html_css_js", "backend": "nodejs", "database": "mongodb"}
        prompt = self._capture_system_prompt(raw)
        assert "Node"    in prompt
        assert "MongoDB" in prompt

    def test_default_stack_when_empty_dict_passed(self):
        # Empty stack dict → defaults (html_css_js / fastapi / sqlite)
        with patch.object(_runner._SPRINT_STATE, "load", return_value={"technology_stack": {}}):
            prompt = self._capture_system_prompt({})
        # Default labels should appear
        assert "FastAPI" in prompt or "fastapi" in prompt.lower()

    def test_hardcoded_ollama_chromadb_not_in_sprint_prompt(self):
        raw = {"frontend": "react", "backend": "fastapi", "database": "postgresql"}
        prompt = self._capture_system_prompt(raw)
        # Old hardcoded CogniTwin-specific stack must not leak into sprint prompts
        assert "Ollama" not in prompt
        assert "ChromaDB" not in prompt
        assert "rdflib" not in prompt
