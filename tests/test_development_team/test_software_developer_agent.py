"""
test_software_developer_agent.py
Unit tests for SoftwareDeveloperAgent and the Step 3 contracts.py addition.

All tests are deterministic — no real LLM, no file system access, no sprint state.

Step 3 status: SoftwareDeveloperAgent is dormant — not wired to any production
call path.

Test groups
-----------
  TestSourceCodeContract             — SourceCode dataclass fields, frozen,
                                       traceability constraints
  TestOntologyTraceabilityChain      — language and task_type carried from
                                       BArtifact into SourceCode
  TestJsonExtraction                 — _extract_json_block() static method
  TestDebugRequestDetection          — _is_debug_request() static method
  TestDirectDraftGeneration          — _generate_direct_draft(): structured
                                       JSON path, prose path, Turkish path,
                                       design_ref inclusion, error paths
  TestWorkflowDraftGeneration        — _generate_workflow_draft(): scope block,
                                       specialist block, fallback on error
  TestTechnicalDesignConsumption     — system_prompt and specialist_block usage
  TestImplementGuards                — ValueError on is_execution_phase / rules
  TestImplementNoLLM                 — chat_fn=None → has_fallback=True
  TestImplementIntegration           — implement() end-to-end: all paths, all
                                       SourceCode fields verified
  TestSourceMapDocumentation         — all source-mapped methods are callable
"""

from __future__ import annotations  # PEP 604 (X | None) hints on Python 3.9

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

sys.modules.setdefault("ollama",   MagicMock())
sys.modules.setdefault("chromadb", MagicMock())

from src.agents.development_team.software_developer_agent import (  # noqa: E402
    SoftwareDeveloperAgent,
    _DEBUG_SCHEMA,
    _WORKFLOW_SYSTEM_PROMPT,
    _CODEBASE_SYSTEM_PROMPT,
)
from src.agents.development_team.contracts import (                  # noqa: E402
    BArtifact, SourceCode, TechnicalDesign,
)
from src.core.schemas import AgentTask, AgentRole                    # noqa: E402


# ---------------------------------------------------------------------------
# Shared fixtures and helpers
# ---------------------------------------------------------------------------

_STUB_DEBUG_JSON = json.dumps({
    "entry_point":          "src/services/api/pipeline.py",
    "files_used":           ["src/services/api/pipeline.py"],
    "functions_used":       ["run_pipeline"],
    "execution_path":       ["step 1: request arrives", "step 2: gate evaluated"],
    "suspected_root_cause": "C2 gate failure",
    "evidence":             ["line 42: evaluate_all_gates returns False"],
    "fix":                  "Check codebase context injection",
    "confidence":           0.85,
    "speculative":          False,
})

_STUB_WORKFLOW_RESPONSE = (
    "## 💻 Developer Teknik Değerlendirme — Sprint-1\n\n"
    "### [S-001] Kullanıcı Girişi için Teknik Görevler\n"
    "**Teknik Açıklama:** JWT tabanlı kimlik doğrulama\n"
    "**Uygulama Adımları:**\n"
    "1. User modeli oluştur\n"
    "2. POST /api/auth/login endpoint yaz\n"
    "**Tahmini Efor:** 5 saat\n"
)


def _fake_prose_chat(model, messages, **kwargs):
    return {"message": {"content": "This is a direct technical response."}}


def _fake_debug_chat(model, messages, **kwargs):
    return {"message": {"content": _STUB_DEBUG_JSON}}


def _fake_workflow_chat(model, messages, **kwargs):
    return {"message": {"content": _STUB_WORKFLOW_RESPONSE}}


def _fake_empty_chat(model, messages, **kwargs):
    return {"message": {"content": ""}}


def _fake_error_chat(model, messages, **kwargs):
    raise ConnectionError("LLM unavailable")


def _make_ba(
    source_request:     str   = "implement user login feature",
    task_type:          str   = "other",
    language:           str   = "en",
    strategy_hint:      str   = "direct",
    target_role:        str   = "Developer Agent",
    goal_snapshot:      str   = "implement user login feature",
    constraints:        str   = "",
    workflow_context:   str   = "",
    scope_boundary:     tuple = (),
    missing_files:      tuple = (),
    requirements:       tuple = ("implement user login feature",),
    is_execution_phase: bool  = False,
    business_need:      str   = "Users need to authenticate",
) -> BArtifact:
    return BArtifact(
        source_request     = source_request,
        business_need      = business_need,
        requirements       = requirements,
        scope_boundary     = scope_boundary,
        workflow_context   = workflow_context,
        task_type          = task_type,
        language           = language,
        strategy_hint      = strategy_hint,
        is_execution_phase = is_execution_phase,
        goal_snapshot      = goal_snapshot,
        constraints        = constraints,
        missing_files      = missing_files,
        target_role        = target_role,
    )


def _make_task(
    masked_input: str = "implement user login feature",
    context:      dict | None = None,
    metadata:     dict | None = None,
) -> AgentTask:
    return AgentTask(
        role         = AgentRole.DEVELOPMENT_TEAM,
        masked_input = masked_input,
        context      = context or {},
        metadata     = metadata or {},
    )


def _make_td(
    strategy:           str  = "direct",
    system_prompt:      str  = "",
    specialist_block:   str  = "",
    has_design_sections: bool = False,
    component_design:   str  = "",
    api_design:         str  = "",
) -> TechnicalDesign:
    return TechnicalDesign(
        strategy            = strategy,
        system_prompt       = system_prompt,
        specialist_block    = specialist_block,
        has_design_sections = has_design_sections,
        component_design    = component_design,
        api_design          = api_design,
    )


@pytest.fixture
def sda_no_llm() -> SoftwareDeveloperAgent:
    return SoftwareDeveloperAgent(chat_fn=None)


@pytest.fixture
def sda_prose() -> SoftwareDeveloperAgent:
    return SoftwareDeveloperAgent(chat_fn=_fake_prose_chat)


@pytest.fixture
def sda_debug() -> SoftwareDeveloperAgent:
    return SoftwareDeveloperAgent(chat_fn=_fake_debug_chat)


@pytest.fixture
def sda_workflow() -> SoftwareDeveloperAgent:
    return SoftwareDeveloperAgent(chat_fn=_fake_workflow_chat)


# ---------------------------------------------------------------------------
# TestSourceCodeContract
# ---------------------------------------------------------------------------

class TestSourceCodeContract:

    def test_source_code_importable(self):
        assert SourceCode is not None

    def test_source_code_is_frozen(self):
        sc = SourceCode(
            implementation="x", language="en", task_type="other",
            is_debug_analysis=False, workflow_mode=False,
            codebase_context_used=False, has_fallback=False,
        )
        with pytest.raises((AttributeError, TypeError)):
            sc.implementation = "mutated"  # type: ignore[misc]

    def test_source_code_all_fields_present(self):
        import dataclasses
        names = {f.name for f in dataclasses.fields(SourceCode)}
        expected = {
            "implementation", "language", "task_type",
            "is_debug_analysis", "workflow_mode",
            "codebase_context_used", "has_fallback",
        }
        assert names == expected

    def test_specialist_block_absent(self):
        import dataclasses
        names = {f.name for f in dataclasses.fields(SourceCode)}
        assert "specialist_block" not in names

    def test_strategy_used_absent(self):
        import dataclasses
        names = {f.name for f in dataclasses.fields(SourceCode)}
        assert "strategy_used" not in names

    def test_system_prompt_absent(self):
        import dataclasses
        names = {f.name for f in dataclasses.fields(SourceCode)}
        assert "system_prompt" not in names

    def test_implementation_is_str(self):
        sc = SourceCode(
            implementation="code here", language="en", task_type="other",
            is_debug_analysis=False, workflow_mode=False,
            codebase_context_used=True, has_fallback=False,
        )
        assert isinstance(sc.implementation, str)

    def test_language_field(self):
        sc = SourceCode(
            implementation="", language="tr", task_type="ontology",
            is_debug_analysis=False, workflow_mode=True,
            codebase_context_used=False, has_fallback=False,
        )
        assert sc.language == "tr"
        assert sc.task_type == "ontology"

    def test_bool_fields_default_false_when_empty(self):
        # Verify combinations make sense
        sc = SourceCode(
            implementation="", language="en", task_type="other",
            is_debug_analysis=False, workflow_mode=False,
            codebase_context_used=False, has_fallback=True,
        )
        assert sc.has_fallback is True
        assert sc.is_debug_analysis is False
        assert sc.workflow_mode is False
        assert sc.codebase_context_used is False


# ---------------------------------------------------------------------------
# TestOntologyTraceabilityChain
# ---------------------------------------------------------------------------

class TestOntologyTraceabilityChain:

    def test_language_carried_from_ba(self, sda_prose):
        ba = _make_ba(language="tr")
        result = sda_prose.implement(_make_task(), ba, _make_td())
        assert result.language == "tr"

    def test_task_type_carried_from_ba(self, sda_prose):
        ba = _make_ba(task_type="ontology")
        result = sda_prose.implement(_make_task(), ba, _make_td())
        assert result.task_type == "ontology"

    def test_language_en_carried(self, sda_prose):
        ba = _make_ba(language="en")
        result = sda_prose.implement(_make_task(), ba, _make_td())
        assert result.language == "en"

    def test_task_type_other_carried(self, sda_prose):
        ba = _make_ba(task_type="other")
        result = sda_prose.implement(_make_task(), ba, _make_td())
        assert result.task_type == "other"

    def test_source_code_instance_type(self, sda_prose):
        result = sda_prose.implement(_make_task(), _make_ba(), _make_td())
        assert isinstance(result, SourceCode)

    def test_traceability_chain_fields_all_set(self, sda_prose):
        ba = _make_ba(language="en", task_type="other")
        result = sda_prose.implement(_make_task(), ba, _make_td())
        # Every traceability field must be populated
        assert result.language in ("en", "tr")
        assert result.task_type in ("ontology", "other")
        assert isinstance(result.is_debug_analysis, bool)
        assert isinstance(result.workflow_mode, bool)
        assert isinstance(result.codebase_context_used, bool)
        assert isinstance(result.has_fallback, bool)


# ---------------------------------------------------------------------------
# TestJsonExtraction
# ---------------------------------------------------------------------------

class TestJsonExtraction:

    def test_clean_json_returned_as_is(self):
        data = '{"key": "value"}'
        assert SoftwareDeveloperAgent._extract_json_block(data) == data

    def test_fenced_json_extracted(self):
        text = '```json\n{"key": "value"}\n```'
        result = SoftwareDeveloperAgent._extract_json_block(text)
        assert json.loads(result) == {"key": "value"}

    def test_fence_without_language_tag(self):
        text = '```\n{"key": 42}\n```'
        result = SoftwareDeveloperAgent._extract_json_block(text)
        assert json.loads(result)["key"] == 42

    def test_embedded_braces_extracted(self):
        text = 'Here is the result: {"confidence": 0.9} end of response'
        result = SoftwareDeveloperAgent._extract_json_block(text)
        assert json.loads(result)["confidence"] == 0.9

    def test_no_json_returns_empty(self):
        assert SoftwareDeveloperAgent._extract_json_block("plain text") == ""

    def test_invalid_json_returns_empty(self):
        assert SoftwareDeveloperAgent._extract_json_block("{bad json}") == ""

    def test_empty_string_returns_empty(self):
        assert SoftwareDeveloperAgent._extract_json_block("") == ""

    def test_debug_schema_structure_parseable(self):
        # _DEBUG_SCHEMA is a template string with placeholders, not valid JSON.
        # Verify it contains the expected field names.
        assert "files_used" in _DEBUG_SCHEMA
        assert "confidence" in _DEBUG_SCHEMA
        assert "speculative" in _DEBUG_SCHEMA

    def test_valid_debug_response_extracted(self):
        result = SoftwareDeveloperAgent._extract_json_block(_STUB_DEBUG_JSON)
        parsed = json.loads(result)
        assert "files_used" in parsed
        assert "confidence" in parsed

    def test_is_static_method(self):
        # Must be callable without an instance
        result = SoftwareDeveloperAgent._extract_json_block('{"x": 1}')
        assert json.loads(result)["x"] == 1


# ---------------------------------------------------------------------------
# TestDebugRequestDetection
# ---------------------------------------------------------------------------

class TestDebugRequestDetection:

    def test_debug_keyword(self):
        assert SoftwareDeveloperAgent._is_debug_request("debug the pipeline") is True

    def test_bug_keyword(self):
        assert SoftwareDeveloperAgent._is_debug_request("there is a bug in login") is True

    def test_fix_keyword(self):
        assert SoftwareDeveloperAgent._is_debug_request("fix the authentication error") is True

    def test_error_keyword(self):
        assert SoftwareDeveloperAgent._is_debug_request("error in user service") is True

    def test_exception_keyword(self):
        assert SoftwareDeveloperAgent._is_debug_request("exception thrown at startup") is True

    def test_traceback_keyword(self):
        assert SoftwareDeveloperAgent._is_debug_request("traceback shows line 42") is True

    def test_hata_keyword_turkish(self):
        assert SoftwareDeveloperAgent._is_debug_request("sistemde hata var") is True

    def test_stack_trace_keyword(self):
        assert SoftwareDeveloperAgent._is_debug_request("stack trace shows error") is True

    def test_non_debug_request(self):
        assert SoftwareDeveloperAgent._is_debug_request("implement new user feature") is False

    def test_empty_request(self):
        assert SoftwareDeveloperAgent._is_debug_request("") is False

    def test_case_insensitive(self):
        assert SoftwareDeveloperAgent._is_debug_request("DEBUG the pipeline") is True

    def test_is_static_method(self):
        # Callable without instance
        assert SoftwareDeveloperAgent._is_debug_request("fix") is True


# ---------------------------------------------------------------------------
# TestDirectDraftGeneration
# ---------------------------------------------------------------------------

class TestDirectDraftGeneration:

    def test_prose_path_returns_tuple_of_three(self, sda_prose):
        result = sda_prose._generate_direct_draft(_make_ba(), _make_td(), "")
        assert isinstance(result, tuple)
        assert len(result) == 3

    def test_prose_path_is_not_debug(self, sda_prose):
        _, is_debug, _ = sda_prose._generate_direct_draft(_make_ba(), _make_td(), "")
        assert is_debug is False

    def test_prose_path_no_fallback(self, sda_prose):
        _, _, has_fallback = sda_prose._generate_direct_draft(
            _make_ba(), _make_td(), ""
        )
        assert has_fallback is False

    def test_prose_draft_nonempty(self, sda_prose):
        draft, _, _ = sda_prose._generate_direct_draft(_make_ba(), _make_td(), "")
        assert draft.strip() != ""

    def test_debug_path_produces_is_debug_true(self, sda_debug):
        ba = _make_ba(source_request="debug the pipeline issue")
        codebase = "=== CODEBASE CONTEXT (live source files) ===\n--- src/pipeline.py ---\ncode here"
        draft, is_debug, has_fallback = sda_debug._generate_direct_draft(
            ba, _make_td(), codebase
        )
        assert is_debug is True
        assert has_fallback is False
        # draft should be parseable JSON
        parsed = json.loads(draft)
        assert "files_used" in parsed

    def test_debug_keyword_without_codebase_gives_prose(self, sda_debug):
        # No codebase_context → prose path even for debug keyword
        ba = _make_ba(source_request="debug the pipeline")
        draft, is_debug, _ = sda_debug._generate_direct_draft(ba, _make_td(), "")
        assert is_debug is False

    def test_turkish_path_uses_base_system(self):
        # Agile workspace is English-only: the direct user prompt is always
        # English ("REQUEST"), regardless of the language flag.
        captured = []

        def cap_chat(model, messages, **kwargs):
            captured.extend(messages)
            return {"message": {"content": "technical answer"}}

        sda = SoftwareDeveloperAgent(chat_fn=cap_chat)
        ba  = _make_ba(language="tr")
        sda._generate_direct_draft(ba, _make_td(), "")
        user_msgs = [m["content"] for m in captured if m["role"] == "user"]
        assert any("REQUEST" in u for u in user_msgs)

    def test_english_path_uses_base_system(self):
        captured = []

        def cap_chat(model, messages, **kwargs):
            captured.extend(messages)
            return {"message": {"content": "technical response"}}

        sda = SoftwareDeveloperAgent(chat_fn=cap_chat)
        ba  = _make_ba(language="en")
        sda._generate_direct_draft(ba, _make_td(), "")
        user_msgs = [m["content"] for m in captured if m["role"] == "user"]
        assert any("REQUEST" in u for u in user_msgs)

    def test_design_ref_injected_when_has_design_sections(self):
        captured = []

        def cap_chat(model, messages, **kwargs):
            captured.extend(messages)
            return {"message": {"content": "ok"}}

        sda = SoftwareDeveloperAgent(chat_fn=cap_chat)
        td  = _make_td(
            has_design_sections=True,
            component_design="AuthService handles auth",
            api_design="POST /api/login",
        )
        sda._generate_direct_draft(_make_ba(), td, "")
        user_msgs = [m["content"] for m in captured if m["role"] == "user"]
        combined  = " ".join(user_msgs)
        assert "DESIGN REFERENCE" in combined
        assert "AuthService" in combined

    def test_design_ref_absent_when_no_design_sections(self):
        captured = []

        def cap_chat(model, messages, **kwargs):
            captured.extend(messages)
            return {"message": {"content": "ok"}}

        sda = SoftwareDeveloperAgent(chat_fn=cap_chat)
        td  = _make_td(has_design_sections=False)
        sda._generate_direct_draft(_make_ba(), td, "")
        user_msgs = [m["content"] for m in captured if m["role"] == "user"]
        combined  = " ".join(user_msgs)
        assert "DESIGN REFERENCE" not in combined

    def test_empty_llm_response_returns_fallback(self):
        sda = SoftwareDeveloperAgent(chat_fn=_fake_empty_chat)
        draft, is_debug, has_fallback = sda._generate_direct_draft(
            _make_ba(), _make_td(), ""
        )
        assert has_fallback is True

    def test_llm_error_returns_fallback_en(self):
        sda = SoftwareDeveloperAgent(chat_fn=_fake_error_chat)
        draft, _, has_fallback = sda._generate_direct_draft(
            _make_ba(language="en"), _make_td(), ""
        )
        assert has_fallback is True
        assert "could not be generated" in draft.lower()

    def test_llm_error_returns_fallback_tr(self):
        # Agile workspace is English-only: the direct fallback is now English
        # regardless of the language flag.
        sda = SoftwareDeveloperAgent(chat_fn=_fake_error_chat)
        draft, _, has_fallback = sda._generate_direct_draft(
            _make_ba(language="tr"), _make_td(), ""
        )
        assert has_fallback is True
        assert "could not be generated" in draft.lower()

    def test_debug_llm_error_returns_fallback(self):
        sda = SoftwareDeveloperAgent(chat_fn=_fake_error_chat)
        ba  = _make_ba(source_request="debug the pipeline")
        codebase = "=== CODEBASE CONTEXT ===\nsome code"
        draft, is_debug, has_fallback = sda._generate_direct_draft(ba, _make_td(), codebase)
        assert has_fallback is True
        assert is_debug is False


# ---------------------------------------------------------------------------
# TestWorkflowDraftGeneration
# ---------------------------------------------------------------------------

class TestWorkflowDraftGeneration:

    def test_returns_tuple_of_two(self, sda_workflow):
        result = sda_workflow._generate_workflow_draft(
            _make_ba(), _make_td(), "SM sprint plan here"
        )
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_draft_nonempty(self, sda_workflow):
        draft, _ = sda_workflow._generate_workflow_draft(
            _make_ba(), _make_td(), "SM plan content"
        )
        assert draft.strip() != ""

    def test_no_fallback_on_success(self, sda_workflow):
        _, has_fallback = sda_workflow._generate_workflow_draft(
            _make_ba(), _make_td(), "SM plan"
        )
        assert has_fallback is False

    def test_scope_block_injected_when_scope_boundary_nonempty(self):
        captured = []

        def cap_chat(model, messages, **kwargs):
            captured.extend(messages)
            return {"message": {"content": _STUB_WORKFLOW_RESPONSE}}

        sda = SoftwareDeveloperAgent(chat_fn=cap_chat)
        ba  = _make_ba(scope_boundary=("payment system", "admin panel"))
        sda._generate_workflow_draft(ba, _make_td(), "sprint context here")
        user_msgs = [m["content"] for m in captured if m["role"] == "user"]
        combined  = " ".join(user_msgs)
        assert "payment system" in combined
        assert "SCOPE BOUNDARY" in combined

    def test_scope_block_absent_when_empty_scope(self):
        captured = []

        def cap_chat(model, messages, **kwargs):
            captured.extend(messages)
            return {"message": {"content": _STUB_WORKFLOW_RESPONSE}}

        sda = SoftwareDeveloperAgent(chat_fn=cap_chat)
        ba  = _make_ba(scope_boundary=())
        sda._generate_workflow_draft(ba, _make_td(), "sprint context")
        user_msgs = [m["content"] for m in captured if m["role"] == "user"]
        combined  = " ".join(user_msgs)
        assert "SCOPE BOUNDARY" not in combined

    def test_specialist_block_appended_to_system(self):
        captured = []

        def cap_chat(model, messages, **kwargs):
            captured.extend(messages)
            return {"message": {"content": _STUB_WORKFLOW_RESPONSE}}

        sda = SoftwareDeveloperAgent(chat_fn=cap_chat)
        td  = _make_td(specialist_block="SPECIALIST MODE — Minimal Change:\n- Only do X.\n")
        sda._generate_workflow_draft(_make_ba(), td, "sprint plan")
        sys_msgs = [m["content"] for m in captured if m["role"] == "system"]
        combined = " ".join(sys_msgs)
        assert "SPECIALIST MODE" in combined
        assert "Minimal Change" in combined

    def test_no_specialist_block_when_empty(self):
        captured = []

        def cap_chat(model, messages, **kwargs):
            captured.extend(messages)
            return {"message": {"content": _STUB_WORKFLOW_RESPONSE}}

        sda = SoftwareDeveloperAgent(chat_fn=cap_chat)
        td  = _make_td(specialist_block="")
        sda._generate_workflow_draft(_make_ba(), td, "sprint plan")
        sys_msgs = [m["content"] for m in captured if m["role"] == "system"]
        combined = " ".join(sys_msgs)
        assert "SPECIALIST MODE" not in combined

    def test_workflow_context_in_user_prompt(self):
        captured = []

        def cap_chat(model, messages, **kwargs):
            captured.extend(messages)
            return {"message": {"content": _STUB_WORKFLOW_RESPONSE}}

        sda = SoftwareDeveloperAgent(chat_fn=cap_chat)
        sda._generate_workflow_draft(_make_ba(), _make_td(), "MY_UNIQUE_WORKFLOW_TOKEN")
        user_msgs = [m["content"] for m in captured if m["role"] == "user"]
        assert any("MY_UNIQUE_WORKFLOW_TOKEN" in u for u in user_msgs)

    def test_source_request_in_user_prompt(self):
        captured = []

        def cap_chat(model, messages, **kwargs):
            captured.extend(messages)
            return {"message": {"content": _STUB_WORKFLOW_RESPONSE}}

        sda = SoftwareDeveloperAgent(chat_fn=cap_chat)
        ba  = _make_ba(source_request="UNIQUE_PROJECT_REQUEST_TOKEN")
        sda._generate_workflow_draft(ba, _make_td(), "sprint plan")
        user_msgs = [m["content"] for m in captured if m["role"] == "user"]
        assert any("UNIQUE_PROJECT_REQUEST_TOKEN" in u for u in user_msgs)

    def test_llm_error_returns_fallback(self):
        sda = SoftwareDeveloperAgent(chat_fn=_fake_error_chat)
        draft, has_fallback = sda._generate_workflow_draft(
            _make_ba(), _make_td(), "sprint plan"
        )
        assert has_fallback is True
        assert "could not be generated" in draft.lower()

    def test_empty_llm_response_returns_fallback(self):
        sda = SoftwareDeveloperAgent(chat_fn=_fake_empty_chat)
        draft, has_fallback = sda._generate_workflow_draft(
            _make_ba(), _make_td(), "sprint plan"
        )
        assert has_fallback is True

    def test_short_response_treated_as_fallback(self):
        def short_chat(model, messages, **kwargs):
            return {"message": {"content": "ok"}}   # < 15 chars

        sda = SoftwareDeveloperAgent(chat_fn=short_chat)
        _, has_fallback = sda._generate_workflow_draft(
            _make_ba(), _make_td(), "sprint plan"
        )
        assert has_fallback is True


# ---------------------------------------------------------------------------
# TestTechnicalDesignConsumption
# ---------------------------------------------------------------------------

class TestTechnicalDesignConsumption:

    def test_custom_system_prompt_used_in_prose_path(self):
        captured = []

        def cap_chat(model, messages, **kwargs):
            captured.extend(messages)
            return {"message": {"content": "response"}}

        sda = SoftwareDeveloperAgent(chat_fn=cap_chat)
        td  = _make_td(system_prompt="CUSTOM_SYSTEM_PROMPT_TOKEN")
        sda._generate_direct_draft(_make_ba(), td, "")
        sys_msgs = [m["content"] for m in captured if m["role"] == "system"]
        assert any("CUSTOM_SYSTEM_PROMPT_TOKEN" in s for s in sys_msgs)

    def test_codebase_fallback_used_when_system_prompt_empty(self):
        captured = []

        def cap_chat(model, messages, **kwargs):
            captured.extend(messages)
            return {"message": {"content": "response"}}

        sda = SoftwareDeveloperAgent(chat_fn=cap_chat)
        td  = _make_td(system_prompt="")   # empty → fallback
        sda._generate_direct_draft(_make_ba(), td, "")
        sys_msgs = [m["content"] for m in captured if m["role"] == "system"]
        combined = " ".join(sys_msgs)
        # _CODEBASE_SYSTEM_PROMPT contains "CogniTwin Developer Agent"
        assert "CogniTwin Developer Agent" in combined

    def test_specialist_block_reaches_workflow_system_content(self):
        captured = []

        def cap_chat(model, messages, **kwargs):
            captured.extend(messages)
            return {"message": {"content": _STUB_WORKFLOW_RESPONSE}}

        sda = SoftwareDeveloperAgent(chat_fn=cap_chat)
        td  = _make_td(specialist_block="SPECIALIST_BLOCK_TOKEN")
        sda._generate_workflow_draft(_make_ba(), td, "sprint plan")
        sys_msgs = [m["content"] for m in captured if m["role"] == "system"]
        combined = " ".join(sys_msgs)
        assert "SPECIALIST_BLOCK_TOKEN" in combined

    def test_specialist_block_not_in_source_code(self, sda_prose):
        td     = _make_td(specialist_block="SOME_SPECIALIST_CONTENT")
        result = sda_prose.implement(_make_task(), _make_ba(), td)
        # SourceCode must not carry specialist_block
        assert not hasattr(result, "specialist_block")

    def test_has_design_sections_false_no_design_ref(self):
        captured = []

        def cap_chat(model, messages, **kwargs):
            captured.extend(messages)
            return {"message": {"content": "ok"}}

        sda = SoftwareDeveloperAgent(chat_fn=cap_chat)
        td  = _make_td(has_design_sections=False, component_design="some design")
        sda._generate_direct_draft(_make_ba(), td, "")
        user_msgs = " ".join(m["content"] for m in captured if m["role"] == "user")
        assert "DESIGN REFERENCE" not in user_msgs

    def test_both_design_sections_included(self):
        captured = []

        def cap_chat(model, messages, **kwargs):
            captured.extend(messages)
            return {"message": {"content": "ok"}}

        sda = SoftwareDeveloperAgent(chat_fn=cap_chat)
        td  = _make_td(
            has_design_sections=True,
            component_design="COMPONENT_DESIGN_CONTENT",
            api_design="API_DESIGN_CONTENT",
        )
        sda._generate_direct_draft(_make_ba(), td, "")
        user_msgs = " ".join(m["content"] for m in captured if m["role"] == "user")
        assert "COMPONENT_DESIGN_CONTENT" in user_msgs
        assert "API_DESIGN_CONTENT" in user_msgs

    def test_only_component_design_included_when_api_empty(self):
        captured = []

        def cap_chat(model, messages, **kwargs):
            captured.extend(messages)
            return {"message": {"content": "ok"}}

        sda = SoftwareDeveloperAgent(chat_fn=cap_chat)
        td  = _make_td(
            has_design_sections=True,
            component_design="ONLY_COMPONENT",
            api_design="",
        )
        sda._generate_direct_draft(_make_ba(), td, "")
        user_msgs = " ".join(m["content"] for m in captured if m["role"] == "user")
        assert "ONLY_COMPONENT" in user_msgs
        # DESIGN REFERENCE should still appear (component_design is non-empty)
        assert "DESIGN REFERENCE" in user_msgs


# ---------------------------------------------------------------------------
# TestImplementGuards
# ---------------------------------------------------------------------------

class TestImplementGuards:

    def test_execution_phase_raises_value_error(self, sda_prose):
        ba = _make_ba(is_execution_phase=True)
        with pytest.raises(ValueError, match="execution-phase"):
            sda_prose.implement(_make_task(), ba, _make_td())

    def test_rules_strategy_raises_value_error(self, sda_prose):
        td = _make_td(strategy="rules")
        with pytest.raises(ValueError, match="rules"):
            sda_prose.implement(_make_task(), _make_ba(), td)

    def test_execution_phase_raises_before_llm_call(self):
        called = []

        def tracking_chat(model, messages, **kwargs):
            called.append(messages)
            return {"message": {"content": "response"}}

        sda = SoftwareDeveloperAgent(chat_fn=tracking_chat)
        ba  = _make_ba(is_execution_phase=True)
        with pytest.raises(ValueError):
            sda.implement(_make_task(), ba, _make_td())
        assert len(called) == 0

    def test_rules_strategy_raises_before_llm_call(self):
        called = []

        def tracking_chat(model, messages, **kwargs):
            called.append(messages)
            return {"message": {"content": "response"}}

        sda = SoftwareDeveloperAgent(chat_fn=tracking_chat)
        td  = _make_td(strategy="rules")
        with pytest.raises(ValueError):
            sda.implement(_make_task(), _make_ba(), td)
        assert len(called) == 0

    def test_direct_strategy_does_not_raise(self, sda_prose):
        td     = _make_td(strategy="direct")
        result = sda_prose.implement(_make_task(), _make_ba(), td)
        assert isinstance(result, SourceCode)

    def test_execution_phase_guard_takes_precedence_over_rules(self, sda_prose):
        ba = _make_ba(is_execution_phase=True)
        td = _make_td(strategy="rules")
        with pytest.raises(ValueError, match="execution-phase"):
            sda_prose.implement(_make_task(), ba, td)


# ---------------------------------------------------------------------------
# TestImplementNoLLM
# ---------------------------------------------------------------------------

class TestImplementNoLLM:

    def test_returns_source_code_instance(self, sda_no_llm):
        result = sda_no_llm.implement(_make_task(), _make_ba(), _make_td())
        assert isinstance(result, SourceCode)

    def test_has_fallback_true(self, sda_no_llm):
        result = sda_no_llm.implement(_make_task(), _make_ba(), _make_td())
        assert result.has_fallback is True

    def test_implementation_empty(self, sda_no_llm):
        result = sda_no_llm.implement(_make_task(), _make_ba(), _make_td())
        assert result.implementation == ""

    def test_is_debug_analysis_false(self, sda_no_llm):
        result = sda_no_llm.implement(_make_task(), _make_ba(), _make_td())
        assert result.is_debug_analysis is False

    def test_workflow_mode_false(self, sda_no_llm):
        result = sda_no_llm.implement(_make_task(), _make_ba(), _make_td())
        assert result.workflow_mode is False

    def test_language_still_carried(self, sda_no_llm):
        ba     = _make_ba(language="tr")
        result = sda_no_llm.implement(_make_task(), ba, _make_td())
        assert result.language == "tr"

    def test_task_type_still_carried(self, sda_no_llm):
        ba     = _make_ba(task_type="ontology")
        result = sda_no_llm.implement(_make_task(), ba, _make_td())
        assert result.task_type == "ontology"

    def test_never_raises(self, sda_no_llm):
        # Even if called repeatedly, must not raise
        for _ in range(3):
            result = sda_no_llm.implement(_make_task(), _make_ba(), _make_td())
            assert result.has_fallback is True


# ---------------------------------------------------------------------------
# TestImplementIntegration
# ---------------------------------------------------------------------------

class TestImplementIntegration:

    def test_direct_path_returns_source_code(self, sda_prose):
        result = sda_prose.implement(_make_task(), _make_ba(), _make_td())
        assert isinstance(result, SourceCode)

    def test_direct_path_implementation_nonempty(self, sda_prose):
        result = sda_prose.implement(_make_task(), _make_ba(), _make_td())
        assert result.implementation.strip() != ""

    def test_direct_path_workflow_mode_false(self, sda_prose):
        result = sda_prose.implement(_make_task(), _make_ba(), _make_td())
        assert result.workflow_mode is False

    def test_direct_path_codebase_context_used_false_when_empty(self, sda_prose):
        result = sda_prose.implement(
            _make_task(), _make_ba(), _make_td(), codebase_context=""
        )
        assert result.codebase_context_used is False

    def test_direct_path_codebase_context_used_true_when_provided(self, sda_prose):
        result = sda_prose.implement(
            _make_task(), _make_ba(), _make_td(),
            codebase_context="=== CODEBASE CONTEXT ===\ncode here",
        )
        assert result.codebase_context_used is True

    def test_workflow_path_activates_correctly(self, sda_workflow):
        task = _make_task(context={"workflow_step": "developer"})
        result = sda_workflow.implement(
            task, _make_ba(), _make_td(),
            workflow_context="=== SM sprint plan ===",
        )
        assert result.workflow_mode is True
        assert result.codebase_context_used is False

    def test_workflow_path_not_activated_without_workflow_step(self, sda_workflow):
        # workflow_context provided but workflow_step is missing
        task   = _make_task(context={})
        result = sda_workflow.implement(
            task, _make_ba(), _make_td(),
            workflow_context="=== SM sprint plan ===",
        )
        assert result.workflow_mode is False

    def test_workflow_path_not_activated_without_context(self, sda_workflow):
        # workflow_step present but workflow_context is empty
        task   = _make_task(context={"workflow_step": "developer"})
        result = sda_workflow.implement(
            task, _make_ba(), _make_td(),
            workflow_context="",
        )
        assert result.workflow_mode is False

    def test_debug_path_sets_is_debug_analysis_true(self):
        sda = SoftwareDeveloperAgent(chat_fn=_fake_debug_chat)
        ba  = _make_ba(source_request="debug the pipeline error")
        result = sda.implement(
            _make_task(), ba, _make_td(),
            codebase_context="=== CODEBASE CONTEXT ===\nsome code",
        )
        assert result.is_debug_analysis is True
        # implementation should be valid JSON
        parsed = json.loads(result.implementation)
        assert "files_used" in parsed

    def test_non_debug_path_sets_is_debug_analysis_false(self, sda_prose):
        ba     = _make_ba(source_request="implement new feature")
        result = sda_prose.implement(_make_task(), ba, _make_td())
        assert result.is_debug_analysis is False

    def test_llm_error_sets_has_fallback_true(self):
        sda    = SoftwareDeveloperAgent(chat_fn=_fake_error_chat)
        result = sda.implement(_make_task(), _make_ba(), _make_td())
        assert result.has_fallback is True

    def test_implementation_is_str_type(self, sda_prose):
        result = sda_prose.implement(_make_task(), _make_ba(), _make_td())
        assert isinstance(result.implementation, str)

    def test_specialist_block_not_in_result(self, sda_prose):
        td     = _make_td(specialist_block="SPECIALIST_BLOCK")
        result = sda_prose.implement(_make_task(), _make_ba(), td)
        # SourceCode must not expose specialist_block
        assert not hasattr(result, "specialist_block")

    def test_idempotent_without_llm(self, sda_no_llm):
        ba  = _make_ba()
        r1  = sda_no_llm.implement(_make_task(), ba, _make_td())
        r2  = sda_no_llm.implement(_make_task(), ba, _make_td())
        assert r1.language  == r2.language
        assert r1.task_type == r2.task_type
        assert r1.has_fallback == r2.has_fallback

    def test_capability_manifest_accessible(self):
        manifest = SoftwareDeveloperAgent.capability_manifest()
        assert manifest.role == "SoftwareDeveloperAgent"
        assert "source_code" in manifest.outputs

    def test_workflow_has_fallback_false_on_success(self, sda_workflow):
        task   = _make_task(context={"workflow_step": "developer"})
        result = sda_workflow.implement(
            task, _make_ba(), _make_td(),
            workflow_context="=== sprint plan ===",
        )
        assert result.has_fallback is False


# ---------------------------------------------------------------------------
# TestSourceMapDocumentation
# ---------------------------------------------------------------------------

class TestSourceMapDocumentation:
    """
    Smoke-tests that every source-mapped private method exists and is callable.
    Guards against accidental renames that would break extraction traceability.
    """

    def test_generate_workflow_draft_exists(self, sda_no_llm):
        assert callable(sda_no_llm._generate_workflow_draft)

    def test_generate_direct_draft_exists(self, sda_no_llm):
        assert callable(sda_no_llm._generate_direct_draft)

    def test_extract_json_block_exists(self):
        assert callable(SoftwareDeveloperAgent._extract_json_block)

    def test_is_debug_request_exists(self):
        assert callable(SoftwareDeveloperAgent._is_debug_request)

    def test_implement_exists(self, sda_no_llm):
        assert callable(sda_no_llm.implement)

    def test_workflow_system_prompt_nonempty(self):
        assert len(_WORKFLOW_SYSTEM_PROMPT.strip()) > 50

    def test_codebase_system_prompt_nonempty(self):
        assert len(_CODEBASE_SYSTEM_PROMPT.strip()) > 50

    def test_debug_schema_contains_required_fields(self):
        for field in ("files_used", "functions_used", "confidence", "speculative"):
            assert field in _DEBUG_SCHEMA

    def test_module_constants_are_strings(self):
        assert isinstance(_DEBUG_SCHEMA,            str)
        assert isinstance(_WORKFLOW_SYSTEM_PROMPT,  str)
        assert isinstance(_CODEBASE_SYSTEM_PROMPT,  str)
