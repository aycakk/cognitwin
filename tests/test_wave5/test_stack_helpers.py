"""
tests/test_wave5/test_stack_helpers.py
======================================
Wave 5 unit tests for pure helper functions in developer_runner.py.

All tests are no-LLM, no-filesystem, no-network.
SprintStateStore is monkeypatched so _SPRINT_STATE.load() never touches disk.

Test groups
-----------
  TestResolveStack
      _resolve_stack() priority: task dict → store fallback → TechnologyStack defaults.

  TestBuildDeveloperSystemPrompt
      _build_developer_system_prompt() injects stack rule and removes hardcoded value.

  TestBuildWorkflowSystemPrompt
      _build_workflow_system_prompt() injects assumption rule and removes hardcoded value.

  TestBuildStackFileGuidance
      _build_stack_file_guidance() returns stack-appropriate filename hints.

  TestBuildSprintCodeSystem
      _build_sprint_code_system() contains mandatory code-block instructions and stack.
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Stub heavy optional deps before any project import
sys.modules.setdefault("ollama",   MagicMock())
sys.modules.setdefault("chromadb", MagicMock())

from src.core.technology_stack import TechnologyStack  # noqa: E402
import src.pipeline.developer_runner as _runner        # noqa: E402
from src.pipeline.developer_runner import (             # noqa: E402
    _resolve_stack,
    _build_developer_system_prompt,
    _build_workflow_system_prompt,
    _build_stack_file_guidance,
    _build_sprint_code_system,
    _DEVELOPER_DEFAULT_STACK_RULE,
)


# ─────────────────────────────────────────────────────────────────────────────
#  1. _resolve_stack
# ─────────────────────────────────────────────────────────────────────────────

class TestResolveStack:

    def test_returns_stack_from_non_empty_dict(self):
        raw = {"frontend": "react", "backend": "fastapi", "database": "postgresql"}
        stack = _resolve_stack(raw)
        assert stack.frontend == "react"
        assert stack.backend  == "fastapi"
        assert stack.database == "postgresql"

    def test_empty_dict_falls_back_to_store(self):
        # When raw dict is empty, _resolve_stack reads _SPRINT_STATE.load()
        store_data = {"technology_stack": {"frontend": "vue", "backend": "flask", "database": "sqlite"}}
        with patch.object(_runner._SPRINT_STATE, "load", return_value=store_data):
            stack = _resolve_stack({})
        assert stack.frontend == "vue"
        assert stack.backend  == "flask"
        assert stack.database == "sqlite"

    def test_none_falls_back_to_store(self):
        store_data = {"technology_stack": {"frontend": "angular", "backend": "django", "database": "mysql"}}
        with patch.object(_runner._SPRINT_STATE, "load", return_value=store_data):
            stack = _resolve_stack(None)
        assert stack.frontend == "angular"
        assert stack.backend  == "django"

    def test_store_empty_returns_defaults(self):
        # Both raw and store are empty → TechnologyStack() defaults
        with patch.object(_runner._SPRINT_STATE, "load", return_value={"technology_stack": {}}):
            stack = _resolve_stack({})
        assert stack.frontend == "html_css_js"
        assert stack.backend  == "fastapi"
        assert stack.database == "sqlite"

    def test_store_raises_returns_defaults(self):
        # If _SPRINT_STATE.load() raises, fall through to defaults
        with patch.object(_runner._SPRINT_STATE, "load", side_effect=RuntimeError("disk error")):
            stack = _resolve_stack({})
        assert isinstance(stack, TechnologyStack)
        assert stack.backend == "fastapi"  # default

    def test_unknown_stack_key_coerces_to_default(self):
        raw = {"frontend": "nonexistent", "backend": "fastapi", "database": "sqlite"}
        stack = _resolve_stack(raw)
        assert stack.frontend == "html_css_js"  # coerced by from_dict

    def test_nodejs_stack_preserved(self):
        raw = {"frontend": "react", "backend": "nodejs", "database": "mongodb"}
        stack = _resolve_stack(raw)
        assert stack.backend  == "nodejs"
        assert stack.database == "mongodb"


# ─────────────────────────────────────────────────────────────────────────────
#  2. _build_developer_system_prompt
# ─────────────────────────────────────────────────────────────────────────────

class TestBuildDeveloperSystemPrompt:

    def test_contains_stack_labels(self):
        stack = TechnologyStack(frontend="react", backend="fastapi", database="postgresql")
        prompt = _build_developer_system_prompt(stack)
        assert "React" in prompt
        assert "FastAPI" in prompt
        assert "PostgreSQL" in prompt

    def test_does_not_contain_hardcoded_ollama_line(self):
        stack = TechnologyStack()  # defaults
        prompt = _build_developer_system_prompt(stack)
        # Old hardcoded rule 8 must be gone
        assert "Python 3.11 + FastAPI + Ollama + ChromaDB" not in prompt

    def test_contains_stack_rule_text(self):
        stack = TechnologyStack(frontend="vue", backend="flask", database="sqlite")
        prompt = _build_developer_system_prompt(stack)
        # to_system_prompt_rule() output should be embedded
        assert stack.to_system_prompt_rule() in prompt

    def test_different_stacks_produce_different_prompts(self):
        s1 = TechnologyStack(frontend="react", backend="fastapi", database="postgresql")
        s2 = TechnologyStack(frontend="vue",   backend="nodejs",  database="mongodb")
        p1 = _build_developer_system_prompt(s1)
        p2 = _build_developer_system_prompt(s2)
        assert p1 != p2

    def test_prompt_still_contains_base_rules(self):
        stack = TechnologyStack()
        prompt = _build_developer_system_prompt(stack)
        # Core structure preserved
        assert "CODEBASE CONTEXT" in prompt
        assert "SPRINT CONTEXT"   in prompt
        assert "PII" in prompt


# ─────────────────────────────────────────────────────────────────────────────
#  3. _build_workflow_system_prompt
# ─────────────────────────────────────────────────────────────────────────────

class TestBuildWorkflowSystemPrompt:

    def test_contains_backend_and_database_labels(self):
        stack = TechnologyStack(frontend="react", backend="fastapi", database="postgresql")
        prompt = _build_workflow_system_prompt(stack)
        assert "FastAPI" in prompt
        assert "PostgreSQL" in prompt

    def test_does_not_contain_hardcoded_assumption(self):
        stack = TechnologyStack()
        prompt = _build_workflow_system_prompt(stack)
        assert "Python 3.11, FastAPI, SQLAlchemy/PostgreSQL, JWT auth" not in prompt

    def test_workflow_assumption_rule_embedded(self):
        stack = TechnologyStack(frontend="vue", backend="flask", database="mysql")
        prompt = _build_workflow_system_prompt(stack)
        assert stack.to_workflow_assumption_rule() in prompt

    def test_contains_format_example_section(self):
        stack = TechnologyStack()
        prompt = _build_workflow_system_prompt(stack)
        assert "FORMAT" in prompt

    def test_different_stacks_produce_different_prompts(self):
        s1 = TechnologyStack(backend="fastapi",  database="postgresql")
        s2 = TechnologyStack(backend="nodejs",   database="mongodb")
        p1 = _build_workflow_system_prompt(s1)
        p2 = _build_workflow_system_prompt(s2)
        assert p1 != p2


# ─────────────────────────────────────────────────────────────────────────────
#  4. _build_stack_file_guidance
# ─────────────────────────────────────────────────────────────────────────────

class TestBuildStackFileGuidance:

    def test_fastapi_python_stack(self):
        stack = TechnologyStack(backend="fastapi")
        g = _build_stack_file_guidance(stack)
        assert "app.py"    in g
        assert "models.py" in g

    def test_flask_python_stack(self):
        stack = TechnologyStack(backend="flask")
        g = _build_stack_file_guidance(stack)
        assert "app.py" in g

    def test_nodejs_stack(self):
        stack = TechnologyStack(backend="nodejs")
        g = _build_stack_file_guidance(stack)
        assert "server.js" in g

    def test_react_frontend(self):
        stack = TechnologyStack(frontend="react")
        g = _build_stack_file_guidance(stack)
        assert "App.jsx"    in g
        assert "index.html" in g

    def test_vue_frontend(self):
        stack = TechnologyStack(frontend="vue")
        g = _build_stack_file_guidance(stack)
        assert "App.vue" in g

    def test_html_css_js_frontend(self):
        stack = TechnologyStack(frontend="html_css_js")
        g = _build_stack_file_guidance(stack)
        assert "index.html" in g

    def test_postgresql_database(self):
        stack = TechnologyStack(database="postgresql")
        g = _build_stack_file_guidance(stack)
        assert "schema.sql" in g

    def test_sqlite_database(self):
        stack = TechnologyStack(database="sqlite")
        g = _build_stack_file_guidance(stack)
        assert "schema.sql" in g

    def test_mongodb_database(self):
        stack = TechnologyStack(database="mongodb")
        g = _build_stack_file_guidance(stack)
        assert "models.py" in g

    def test_redis_database(self):
        stack = TechnologyStack(database="redis")
        g = _build_stack_file_guidance(stack)
        assert "cache.py" in g

    def test_returns_non_empty_string(self):
        stack = TechnologyStack()
        g = _build_stack_file_guidance(stack)
        assert isinstance(g, str)
        assert len(g) > 5


# ─────────────────────────────────────────────────────────────────────────────
#  5. _build_sprint_code_system
# ─────────────────────────────────────────────────────────────────────────────

class TestBuildSprintCodeSystem:

    def test_contains_technology_stack_header(self):
        stack = TechnologyStack(frontend="react", backend="fastapi", database="postgresql")
        prompt = _build_sprint_code_system(stack)
        assert "TECHNOLOGY STACK" in prompt

    def test_contains_stack_labels(self):
        stack = TechnologyStack(frontend="react", backend="fastapi", database="postgresql")
        prompt = _build_sprint_code_system(stack)
        assert stack.frontend_label in prompt
        assert stack.backend_label  in prompt
        assert stack.database_label in prompt

    def test_contains_mandatory_code_block_instruction(self):
        stack = TechnologyStack()
        prompt = _build_sprint_code_system(stack)
        assert "MANDATORY" in prompt or "REQUIRED" in prompt or "code block" in prompt.lower()

    def test_contains_filename_fence_example(self):
        stack = TechnologyStack()
        prompt = _build_sprint_code_system(stack)
        # Must show filename-based fence hints (not language-only)
        assert "app.py" in prompt or ".py" in prompt

    def test_contains_no_directory_separator_rule(self):
        stack = TechnologyStack()
        prompt = _build_sprint_code_system(stack)
        # Must warn against src/app.py style paths
        assert "directory" in prompt.lower() or "separator" in prompt.lower() or "NOT src/" in prompt

    def test_different_stacks_produce_different_prompts(self):
        s1 = TechnologyStack(frontend="react", backend="fastapi", database="postgresql")
        s2 = TechnologyStack(frontend="vue",   backend="flask",   database="sqlite")
        p1 = _build_sprint_code_system(s1)
        p2 = _build_sprint_code_system(s2)
        assert p1 != p2

    def test_returns_non_empty_string(self):
        stack = TechnologyStack()
        prompt = _build_sprint_code_system(stack)
        assert isinstance(prompt, str)
        assert len(prompt) > 100

    def test_contains_respond_in_english(self):
        stack = TechnologyStack()
        prompt = _build_sprint_code_system(stack)
        assert "English" in prompt
