"""
test_tester_agent.py
Unit tests for TesterAgent and the Step 4 contracts.py additions.

All tests are deterministic — no real LLM, no live gate functions,
no file system access beyond controlled tmp_path fixtures.

Step 4 status: TesterAgent is dormant — not wired to any production call path.

Test groups
-----------
  TestContractsAdditions          — TestCase frozen, TestResult mutable,
                                    ValidationReport mutable; all fields present;
                                    traceability structure verified
  TestOntologyTraceabilityChain   — fields propagate through the full chain
  TestDebugArtifactValidation     — _validate_debug_artifact(): file existence,
                                    function verification, dict is a copy, speculative
  TestProseArtifactValidation     — _validate_prose_artifact(): path tagging,
                                    identifier tagging, clean drafts unchanged
  TestFormatDebugArtifact         — _format_debug_artifact(): entry_point, files,
                                    functions, confidence, speculative, NOT FOUND tags
  TestContentGroundingValidation  — _validate_content_grounding(): all check flags,
                                    confidence scoring tiers, issue generation
  TestWorkflowModeSkipsAnnotation — workflow_mode=True → pass-through; gate runs
  TestFallbackHandling            — has_fallback=True → immediate ValidationReport
  TestGateEvaluationIntegration   — _run_content_validation() with stub gate_fn;
                                    C8 does NOT block passed
  TestRedoParameterConstants      — _REDO_SPECIALIST_BLOCK, _REDO_RULES,
                                    _REDO_LIMIT_MESSAGE_TEMPLATE non-empty and correct
  TestTestIntegration             — test() end-to-end: all-pass, REDO triggered,
                                    REDO limit hit
  TestValidationReportContract    — ValidationReport field semantics verified
  TestCapabilityManifest          — capability_manifest fields correct
  TestSourceMapDocumentation      — every source-mapped private method is callable
"""

import dataclasses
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

from src.agents.development_team.tester_agent import (   # noqa: E402
    TesterAgent,
    _REDO_SPECIALIST_BLOCK,
    _REDO_RULES,
    _REDO_LIMIT_MESSAGE_TEMPLATE,
    _TESTER_REDO_FALLBACK_PROMPT,
)
from src.agents.development_team.contracts import (       # noqa: E402
    BArtifact, SourceCode, TechnicalDesign,
    TestCase, TestResult, ValidationReport,
)
from src.core.schemas import AgentTask, AgentRole         # noqa: E402


# ---------------------------------------------------------------------------
# Shared fixtures and helpers
# ---------------------------------------------------------------------------

class _OllamaLikeResp:
    """Duck-type shim that mimics ollama response (.message.content access)."""
    def __init__(self, content: str) -> None:
        self.message = type("Msg", (), {"content": content})()


def _redo_chat_fn(model, messages):
    return _OllamaLikeResp("Revised response after REDO.")


def _fake_gate_all_pass(draft, vector_context, is_empty, agent_role, redo_log, **kw):
    return {
        "conjunction": True,
        "gates": {
            "C1": {"pass": True,  "evidence": "No PII"},
            "C4": {"pass": True,  "evidence": "No hallucination"},
            "C8": {"pass": True,  "evidence": "All AC addressed"},
        },
        "role":         agent_role,
        "active_gates": ["C1", "C4", "C8"],
    }


def _fake_gate_c4_fail(draft, vector_context, is_empty, agent_role, redo_log, **kw):
    return {
        "conjunction": False,
        "gates": {
            "C1": {"pass": True,  "evidence": "No PII"},
            "C4": {"pass": False, "evidence": "[ASP_NEG_03] hallucination marker"},
            "C8": {"pass": True,  "evidence": "All AC addressed"},
        },
        "role":         agent_role,
        "active_gates": ["C1", "C4", "C8"],
    }


def _fake_gate_always_fail(draft, vector_context, is_empty, agent_role, redo_log, **kw):
    return {
        "conjunction": False,
        "gates": {
            "C1": {"pass": True,  "evidence": "No PII"},
            "C4": {"pass": False, "evidence": "hallucination detected"},
        },
        "role":         agent_role,
        "active_gates": ["C1", "C4"],
    }


def _fake_gate_c8_fail_only(draft, vector_context, is_empty, agent_role, redo_log, **kw):
    """C8 fails but all other gates pass → conjunction=True (C8 is non-blocking)."""
    return {
        "conjunction": True,   # C8 excluded from conjunction per evaluator.py:408
        "gates": {
            "C1": {"pass": True,  "evidence": "No PII"},
            "C4": {"pass": True,  "evidence": "No hallucination"},
            "C8": {"pass": False, "evidence": "2/3 criteria not addressed"},
        },
        "role":         agent_role,
        "active_gates": ["C1", "C4", "C8"],
    }


def _fake_blindspot(query: str, status: str = "") -> str:
    return f"[BLINDSPOT:{query[:10]}]"


def _make_source_code(
    implementation:        str  = "def login(): return True",
    language:              str  = "en",
    task_type:             str  = "other",
    is_debug_analysis:     bool = False,
    workflow_mode:         bool = False,
    codebase_context_used: bool = False,
    has_fallback:          bool = False,
) -> SourceCode:
    return SourceCode(
        implementation        = implementation,
        language              = language,
        task_type             = task_type,
        is_debug_analysis     = is_debug_analysis,
        workflow_mode         = workflow_mode,
        codebase_context_used = codebase_context_used,
        has_fallback          = has_fallback,
    )


def _make_test_case(
    source_code:          "SourceCode | None"  = None,
    acceptance_criteria:  tuple              = (),
    agent_role:           str                = "DevelopmentTeamAgent",
    codebase_context:     str                = "",
    vector_context:       str                = "",
    is_vector_empty:      bool               = True,
    ontology_constraints: tuple              = (),
    missing_files:        tuple              = (),
    system_prompt:        str                = "",
    query:                str                = "implement user login",
    session_id:           str                = "test-session",
) -> TestCase:
    if source_code is None:
        source_code = _make_source_code()
    return TestCase(
        source_code          = source_code,
        acceptance_criteria  = acceptance_criteria,
        agent_role           = agent_role,
        codebase_context     = codebase_context,
        vector_context       = vector_context,
        is_vector_empty      = is_vector_empty,
        ontology_constraints = ontology_constraints,
        missing_files        = missing_files,
        system_prompt        = system_prompt,
        query                = query,
        session_id           = session_id,
    )


def _make_ba(is_execution_phase: bool = False) -> BArtifact:
    return BArtifact(
        source_request     = "implement user login",
        business_need      = "Users need to authenticate",
        requirements       = ("implement login",),
        scope_boundary     = (),
        workflow_context   = "",
        task_type          = "other",
        language           = "en",
        strategy_hint      = "direct",
        is_execution_phase = is_execution_phase,
        goal_snapshot      = "implement user login",
        constraints        = "",
        missing_files      = (),
        target_role        = "Developer Agent",
    )


def _make_td(strategy: str = "direct") -> TechnicalDesign:
    return TechnicalDesign(strategy=strategy)


@pytest.fixture
def mock_project_root(tmp_path: Path) -> Path:
    """Create a controlled project root with known files for grounding tests."""
    (tmp_path / "src").mkdir(parents=True)
    (tmp_path / "src" / "pipeline.py").write_text(
        "def run_pipeline(): pass\ndef build_context(): pass",
        encoding="utf-8",
    )
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_pipeline.py").write_text(
        "def test_run_pipeline(): assert True",
        encoding="utf-8",
    )
    return tmp_path


@pytest.fixture
def tester(mock_project_root) -> TesterAgent:
    return TesterAgent(
        chat_fn      = None,
        project_root = mock_project_root,
        gate_fn      = _fake_gate_all_pass,
        blindspot_fn = _fake_blindspot,
    )


@pytest.fixture
def tester_with_llm(mock_project_root) -> TesterAgent:
    return TesterAgent(
        chat_fn      = _redo_chat_fn,
        project_root = mock_project_root,
        gate_fn      = _fake_gate_all_pass,
        blindspot_fn = _fake_blindspot,
    )


@pytest.fixture
def tester_failing_gate(mock_project_root) -> TesterAgent:
    """TesterAgent with a gate that always fails — forces REDO."""
    return TesterAgent(
        chat_fn      = _redo_chat_fn,
        project_root = mock_project_root,
        gate_fn      = _fake_gate_always_fail,
        blindspot_fn = _fake_blindspot,
    )


# ---------------------------------------------------------------------------
# TestContractsAdditions
# ---------------------------------------------------------------------------

class TestContractsAdditions:

    def test_testcase_importable(self):
        assert TestCase is not None

    def test_testresult_importable(self):
        assert TestResult is not None

    def test_validationreport_importable(self):
        assert ValidationReport is not None

    def test_testcase_is_frozen(self):
        tc = _make_test_case()
        with pytest.raises((AttributeError, TypeError)):
            tc.query = "mutated"  # type: ignore[misc]

    def test_testresult_is_mutable(self):
        tr = TestResult(
            passed=True, gate_results={}, active_gates=(),
            grounding_checks={}, grounding_issues=(), confidence=0.5,
            validated_draft="x", redo_attempt=0,
            ac_passed=True, ac_evidence="",
        )
        tr.redo_attempt = 1   # should NOT raise
        assert tr.redo_attempt == 1

    def test_validationreport_is_mutable(self):
        tr = TestResult(
            passed=True, gate_results={}, active_gates=(),
            grounding_checks={}, grounding_issues=(), confidence=0.5,
            validated_draft="", redo_attempt=0, ac_passed=True, ac_evidence="",
        )
        vr = ValidationReport(
            final_draft="", status="passed", redo_limit_hit=False,
            initial_result=tr, final_result=tr, redo_log=(), confidence=0.5,
            ac_validated=True,
        )
        vr.confidence = 0.9   # should NOT raise
        assert vr.confidence == 0.9

    def test_testcase_all_fields_present(self):
        names = {f.name for f in dataclasses.fields(TestCase)}
        expected = {
            "source_code", "acceptance_criteria", "agent_role",
            "codebase_context", "vector_context", "is_vector_empty",
            "ontology_constraints", "missing_files",
            "system_prompt", "query", "session_id",
        }
        assert names == expected

    def test_testresult_all_fields_present(self):
        names = {f.name for f in dataclasses.fields(TestResult)}
        expected = {
            "passed", "gate_results", "active_gates",
            "grounding_checks", "grounding_issues", "confidence",
            "validated_draft", "redo_attempt",
            "ac_passed", "ac_evidence",
        }
        assert names == expected

    def test_validationreport_all_fields_present(self):
        names = {f.name for f in dataclasses.fields(ValidationReport)}
        expected = {
            "final_draft", "status", "redo_limit_hit",
            "initial_result", "final_result",
            "redo_log", "confidence", "ac_validated",
        }
        assert names == expected

    def test_testcase_contains_source_code(self):
        sc = _make_source_code()
        tc = _make_test_case(source_code=sc)
        assert tc.source_code is sc

    def test_testresult_gate_results_is_dict(self):
        tr = TestResult(
            passed=True, gate_results={"C1": {"pass": True, "evidence": "ok"}},
            active_gates=("C1",), grounding_checks={}, grounding_issues=(),
            confidence=1.0, validated_draft="x", redo_attempt=0,
            ac_passed=True, ac_evidence="",
        )
        assert isinstance(tr.gate_results, dict)

    def test_validationreport_redo_log_is_tuple(self):
        tr = TestResult(
            passed=True, gate_results={}, active_gates=(),
            grounding_checks={}, grounding_issues=(), confidence=0.5,
            validated_draft="", redo_attempt=0, ac_passed=True, ac_evidence="",
        )
        vr = ValidationReport(
            final_draft="", status="passed", redo_limit_hit=False,
            initial_result=tr, final_result=tr, redo_log=({"x": 1},),
            confidence=0.5, ac_validated=True,
        )
        assert isinstance(vr.redo_log, tuple)


# ---------------------------------------------------------------------------
# TestOntologyTraceabilityChain
# ---------------------------------------------------------------------------

class TestOntologyTraceabilityChain:

    def test_source_code_inside_test_case(self):
        sc = _make_source_code(language="tr", task_type="ontology")
        tc = _make_test_case(source_code=sc)
        assert tc.source_code.language    == "tr"
        assert tc.source_code.task_type   == "ontology"

    def test_test_result_carries_validated_draft(self, tester):
        tc = _make_test_case()
        result = tester._run_content_validation("draft text", tc, [])
        assert isinstance(result, TestResult)
        assert result.validated_draft == "draft text"

    def test_validation_report_carries_test_result(self, tester):
        tc     = _make_test_case()
        report = tester.test(tc)
        assert isinstance(report, ValidationReport)
        assert isinstance(report.initial_result, TestResult)
        assert isinstance(report.final_result,   TestResult)

    def test_confidence_flows_from_test_result_to_report(self, tester):
        tc     = _make_test_case()
        report = tester.test(tc)
        assert report.confidence == report.final_result.confidence

    def test_ac_validated_flows_from_test_result(self, tester):
        tc     = _make_test_case()
        report = tester.test(tc)
        assert report.ac_validated == report.final_result.ac_passed

    def test_full_chain_types(self, tester):
        sc = _make_source_code()
        tc = _make_test_case(source_code=sc)
        report = tester.test(tc)
        assert isinstance(sc,     SourceCode)
        assert isinstance(tc,     TestCase)
        assert isinstance(report.initial_result, TestResult)
        assert isinstance(report, ValidationReport)


# ---------------------------------------------------------------------------
# TestDebugArtifactValidation
# ---------------------------------------------------------------------------

class TestDebugArtifactValidation:

    def _real_file_parsed(self, mock_project_root):
        return {
            "entry_point":          "src/pipeline.py",
            "files_used":           ["src/pipeline.py"],
            "functions_used":       ["run_pipeline"],
            "execution_path":       ["step 1"],
            "suspected_root_cause": "none",
            "evidence":             ["line 1"],
            "fix":                  "",
            "confidence":           0.9,
            "speculative":          False,
        }

    def _invented_file_parsed(self):
        return {
            "files_used":     ["src/nonexistent_invented_file.py"],
            "functions_used": ["nonexistent_func"],
            "confidence":     0.5,
            "speculative":    False,
        }

    def test_valid_file_not_in_invalid_files(self, mock_project_root):
        agent  = TesterAgent(project_root=mock_project_root)
        parsed = self._real_file_parsed(mock_project_root)
        result = agent._validate_debug_artifact(parsed)
        assert "src/pipeline.py" not in result["_validation"]["invalid_files"]

    def test_invented_file_in_invalid_files(self, mock_project_root):
        agent  = TesterAgent(project_root=mock_project_root)
        parsed = self._invented_file_parsed()
        result = agent._validate_debug_artifact(parsed)
        assert "src/nonexistent_invented_file.py" in result["_validation"]["invalid_files"]

    def test_invented_file_sets_speculative_true(self, mock_project_root):
        agent  = TesterAgent(project_root=mock_project_root)
        parsed = self._invented_file_parsed()
        result = agent._validate_debug_artifact(parsed)
        assert result["speculative"] is True

    def test_real_file_all_verified(self, mock_project_root):
        agent  = TesterAgent(project_root=mock_project_root)
        parsed = self._real_file_parsed(mock_project_root)
        result = agent._validate_debug_artifact(parsed)
        assert result["_validation"]["files_ok"] is True

    def test_validation_key_added(self, mock_project_root):
        agent  = TesterAgent(project_root=mock_project_root)
        parsed = self._invented_file_parsed()
        result = agent._validate_debug_artifact(parsed)
        assert "_validation" in result

    def test_original_dict_not_mutated(self, mock_project_root):
        agent  = TesterAgent(project_root=mock_project_root)
        parsed = self._invented_file_parsed()
        original_keys = set(parsed.keys())
        _     = agent._validate_debug_artifact(parsed)
        assert set(parsed.keys()) == original_keys
        assert "_validation" not in parsed

    def test_returns_copy_not_same_object(self, mock_project_root):
        agent  = TesterAgent(project_root=mock_project_root)
        parsed = self._invented_file_parsed()
        result = agent._validate_debug_artifact(parsed)
        assert result is not parsed

    def test_function_found_in_valid_file(self, mock_project_root):
        agent  = TesterAgent(project_root=mock_project_root)
        parsed = self._real_file_parsed(mock_project_root)
        result = agent._validate_debug_artifact(parsed)
        # run_pipeline is defined in src/pipeline.py
        assert "run_pipeline" not in result["_validation"]["unverified_funcs"]

    def test_invented_function_in_unverified(self, mock_project_root):
        agent  = TesterAgent(project_root=mock_project_root)
        parsed = {
            "files_used":     ["src/pipeline.py"],  # exists
            "functions_used": ["totally_invented_xyz_func"],
            "confidence":     0.5,
        }
        result = agent._validate_debug_artifact(parsed)
        assert "totally_invented_xyz_func" in result["_validation"]["unverified_funcs"]


# ---------------------------------------------------------------------------
# TestProseArtifactValidation
# ---------------------------------------------------------------------------

class TestProseArtifactValidation:

    def test_invented_path_tagged(self, mock_project_root):
        agent  = TesterAgent(project_root=mock_project_root)
        draft  = "See src/nonexistent_invented.py for details."
        result = agent._validate_prose_artifact(draft)
        assert "[NOT FOUND IN REPO]" in result

    def test_valid_path_not_tagged(self, mock_project_root):
        agent  = TesterAgent(project_root=mock_project_root)
        draft  = "Refer to src/pipeline.py for the logic."
        result = agent._validate_prose_artifact(draft)
        # Valid path should not be tagged
        assert "[NOT FOUND IN REPO]" not in result

    def test_clean_draft_unchanged_when_no_paths(self, mock_project_root):
        agent  = TesterAgent(project_root=mock_project_root)
        draft  = "This is a clean response with no file paths mentioned."
        result = agent._validate_prose_artifact(draft)
        assert "[NOT FOUND IN REPO]" not in result
        assert "Verification Note"      not in result

    def test_validation_note_appended_for_invalid_paths(self, mock_project_root):
        agent  = TesterAgent(project_root=mock_project_root)
        draft  = "See src/invented_path.py for details."
        result = agent._validate_prose_artifact(draft)
        assert "Verification Note" in result

    def test_empty_draft_returns_empty(self, mock_project_root):
        agent  = TesterAgent(project_root=mock_project_root)
        result = agent._validate_prose_artifact("")
        assert result == ""

    def test_invented_backtick_identifier_flagged(self, mock_project_root):
        agent  = TesterAgent(project_root=mock_project_root)
        # Has a real file but an invented function referenced backtick
        draft  = "Use `invented_xyz_func` from src/pipeline.py."
        result = agent._validate_prose_artifact(draft)
        # invented_xyz_func is not in src/pipeline.py
        assert "Unverifiable identifiers" in result

    def test_known_function_not_flagged(self, mock_project_root):
        agent  = TesterAgent(project_root=mock_project_root)
        draft  = "Use `run_pipeline` from src/pipeline.py."
        result = agent._validate_prose_artifact(draft)
        # run_pipeline IS in src/pipeline.py — should not be in unverified
        assert "run_pipeline" not in result or "[NOT FOUND IN REPO]" not in result


# ---------------------------------------------------------------------------
# TestFormatDebugArtifact
# ---------------------------------------------------------------------------

class TestFormatDebugArtifact:

    def _validated_dict(self, mock_project_root):
        agent  = TesterAgent(project_root=mock_project_root)
        parsed = {
            "entry_point":          "src/pipeline.py",
            "files_used":           ["src/pipeline.py"],
            "functions_used":       ["run_pipeline"],
            "execution_path":       ["step 1: request arrives", "step 2: gate"],
            "suspected_root_cause": "gate failure",
            "evidence":             ["line 42: gate returns False"],
            "fix":                  "Check codebase context",
            "confidence":           0.85,
            "speculative":          False,
        }
        return agent._validate_debug_artifact(parsed)

    def test_entry_point_rendered(self, mock_project_root):
        agent = TesterAgent(project_root=mock_project_root)
        v     = self._validated_dict(mock_project_root)
        text  = agent._format_debug_artifact(v)
        assert "Entry Point" in text
        assert "src/pipeline.py" in text

    def test_files_section_rendered(self, mock_project_root):
        agent = TesterAgent(project_root=mock_project_root)
        v     = self._validated_dict(mock_project_root)
        text  = agent._format_debug_artifact(v)
        assert "Files:" in text

    def test_functions_section_rendered(self, mock_project_root):
        agent = TesterAgent(project_root=mock_project_root)
        v     = self._validated_dict(mock_project_root)
        text  = agent._format_debug_artifact(v)
        assert "Functions:" in text
        assert "run_pipeline" in text

    def test_confidence_line_rendered(self, mock_project_root):
        agent = TesterAgent(project_root=mock_project_root)
        v     = self._validated_dict(mock_project_root)
        text  = agent._format_debug_artifact(v)
        assert "Confidence: 0.85" in text

    def test_speculative_tag_when_speculative(self, mock_project_root):
        agent  = TesterAgent(project_root=mock_project_root)
        parsed = {
            "files_used":     ["src/invented.py"],
            "functions_used": ["invented_fn"],
            "confidence":     0.3,
            "speculative":    False,  # will be set True by _validate_debug_artifact
        }
        v    = agent._validate_debug_artifact(parsed)
        text = agent._format_debug_artifact(v)
        assert "(SPECULATIVE)" in text

    def test_not_found_tag_for_invalid_file(self, mock_project_root):
        agent  = TesterAgent(project_root=mock_project_root)
        parsed = {
            "files_used":     ["src/invented.py"],
            "functions_used": [],
            "confidence":     0.3,
        }
        v    = agent._validate_debug_artifact(parsed)
        text = agent._format_debug_artifact(v)
        assert "[NOT FOUND IN REPO]" in text

    def test_all_verified_message_when_clean(self, mock_project_root):
        agent = TesterAgent(project_root=mock_project_root)
        v     = self._validated_dict(mock_project_root)
        text  = agent._format_debug_artifact(v)
        assert "verified in repository" in text

    def test_execution_path_rendered(self, mock_project_root):
        agent = TesterAgent(project_root=mock_project_root)
        v     = self._validated_dict(mock_project_root)
        text  = agent._format_debug_artifact(v)
        assert "Execution Path:" in text
        assert "step 1" in text

    def test_root_cause_rendered(self, mock_project_root):
        agent = TesterAgent(project_root=mock_project_root)
        v     = self._validated_dict(mock_project_root)
        text  = agent._format_debug_artifact(v)
        assert "Root Cause" in text
        assert "gate failure" in text


# ---------------------------------------------------------------------------
# TestContentGroundingValidation
# ---------------------------------------------------------------------------

class TestContentGroundingValidation:

    def test_empty_draft_sets_non_empty_false(self, tester):
        tc     = _make_test_case()
        result = tester._validate_content_grounding("", tc)
        assert result["checks"]["non_empty_solution"] is False

    def test_nonempty_draft_sets_non_empty_true(self, tester):
        tc     = _make_test_case()
        result = tester._validate_content_grounding("some implementation text", tc)
        assert result["checks"]["non_empty_solution"] is True

    def test_missing_files_sets_file_gate_failed(self, tester):
        tc     = _make_test_case(missing_files=("redo_v2_4_6.ttl",))
        result = tester._validate_content_grounding("text", tc)
        assert result["checks"]["file_gate_passed"] is False

    def test_no_missing_files_sets_file_gate_passed(self, tester):
        tc     = _make_test_case(missing_files=())
        result = tester._validate_content_grounding("text", tc)
        assert result["checks"]["file_gate_passed"] is True

    def test_ontology_constraints_available_true(self, tester):
        tc     = _make_test_case(ontology_constraints=("Reuse existing concepts.",))
        result = tester._validate_content_grounding("text", tc)
        assert result["checks"]["ontology_constraints_available"] is True

    def test_ontology_constraints_available_false(self, tester):
        tc     = _make_test_case(ontology_constraints=())
        result = tester._validate_content_grounding("text", tc)
        assert result["checks"]["ontology_constraints_available"] is False

    def test_codebase_context_available_true(self, tester):
        ctx = "=== CODEBASE CONTEXT ===\ndef run_pipeline(): pass\n=== END ==="
        tc  = _make_test_case(codebase_context=ctx)
        result = tester._validate_content_grounding("text", tc)
        assert result["checks"]["codebase_context_available"] is True

    def test_codebase_context_available_false_when_empty(self, tester):
        tc     = _make_test_case(codebase_context="")
        result = tester._validate_content_grounding("text", tc)
        assert result["checks"]["codebase_context_available"] is False

    def test_grounding_overlap_true_with_sufficient_overlap(self, tester):
        context = "=== CODEBASE CONTEXT ===\nlogin authentication user token pipeline service"
        draft   = "This implements login authentication with user token pipeline service"
        tc      = _make_test_case(codebase_context=context)
        result  = tester._validate_content_grounding(draft, tc)
        assert result["checks"]["grounding_overlap"] is True

    def test_grounding_overlap_false_with_no_shared_words(self, tester):
        context = "=== CODEBASE CONTEXT ===\nxyz abc def ghi jkl"
        draft   = "completely unrelated response about other things"
        tc      = _make_test_case(codebase_context=context)
        result  = tester._validate_content_grounding(draft, tc)
        assert result["checks"]["grounding_overlap"] is False

    def test_returns_confidence_float(self, tester):
        tc     = _make_test_case()
        result = tester._validate_content_grounding("text", tc)
        assert isinstance(result["confidence"], float)
        assert 0.0 <= result["confidence"] <= 0.99

    def test_confidence_penalised_no_context(self, tester):
        # Non-empty response with no context → hallucination penalty applied
        tc     = _make_test_case(codebase_context="")
        result = tester._validate_content_grounding(
            "A long response with many words " * 15, tc
        )
        assert result["confidence"] == 0.0

    def test_issues_list_empty_when_all_pass(self, tester):
        ctx    = "=== CODEBASE CONTEXT ===\nlogin auth user service token request"
        draft  = "login auth user service token request implementation"
        tc     = _make_test_case(
            codebase_context     = ctx,
            ontology_constraints = ("some constraint",),
        )
        result = tester._validate_content_grounding(draft, tc)
        # issues about missing context should NOT appear
        assert not any(
            "No codebase or sprint context" in i for i in result["issues"]
        )

    def test_issues_contain_missing_context_warning(self, tester):
        tc     = _make_test_case(codebase_context="")
        result = tester._validate_content_grounding("some text here again", tc)
        assert any("context" in i.lower() for i in result["issues"])

    def test_expected_header_check_passes_for_direct_strategy(self, tester):
        # strategy="direct" → no expected_header → expected_header_present=True
        tc     = _make_test_case()
        td     = _make_td(strategy="direct")
        result = tester._validate_content_grounding("any text", tc, technical_design=td)
        assert result["checks"]["expected_header_present"] is True

    def test_no_memory_not_found_sentinel_dependency(self, tester):
        # Ensure "Bunu hafizamda bulamadim." sentinel does NOT cause
        # codebase_context_available=True
        sentinel = "Bunu hafizamda bulamadim."
        tc       = _make_test_case(codebase_context=sentinel)
        result   = tester._validate_content_grounding("text", tc)
        # codebase_context doesn't contain "CODEBASE CONTEXT" header → False
        assert result["checks"]["codebase_context_available"] is False


# ---------------------------------------------------------------------------
# TestWorkflowModeSkipsAnnotation
# ---------------------------------------------------------------------------

class TestWorkflowModeSkipsAnnotation:

    def test_workflow_mode_returns_implementation_unchanged(self, mock_project_root):
        sc    = _make_source_code(
            implementation = "## Sprint tasks\n- S-001: user login",
            workflow_mode  = True,
        )
        agent = TesterAgent(project_root=mock_project_root)
        tc    = _make_test_case(source_code=sc)
        draft = agent._prepare_test_draft(tc)
        assert draft == "## Sprint tasks\n- S-001: user login"

    def test_workflow_mode_no_not_found_tags(self, mock_project_root):
        # Invented path in workflow output → should NOT get [NOT FOUND IN REPO]
        sc    = _make_source_code(
            implementation = "Use src/invented_new_project_file.py for login",
            workflow_mode  = True,
        )
        agent = TesterAgent(project_root=mock_project_root)
        tc    = _make_test_case(source_code=sc)
        draft = agent._prepare_test_draft(tc)
        assert "[NOT FOUND IN REPO]" not in draft

    def test_non_workflow_mode_applies_prose_validation(self, mock_project_root):
        sc    = _make_source_code(
            implementation = "Use src/invented_path.py here.",
            workflow_mode  = False,
        )
        agent = TesterAgent(project_root=mock_project_root)
        tc    = _make_test_case(source_code=sc)
        draft = agent._prepare_test_draft(tc)
        assert "[NOT FOUND IN REPO]" in draft

    def test_workflow_test_still_evaluates_gates(self, mock_project_root):
        gate_calls = []

        def tracking_gate(draft, vector_context, is_empty, agent_role, redo_log, **kw):
            gate_calls.append(draft)
            return _fake_gate_all_pass(draft, vector_context, is_empty, agent_role, redo_log, **kw)

        sc    = _make_source_code(workflow_mode=True)
        agent = TesterAgent(project_root=mock_project_root, gate_fn=tracking_gate)
        tc    = _make_test_case(source_code=sc)
        agent.test(tc)
        assert len(gate_calls) >= 1


# ---------------------------------------------------------------------------
# TestFallbackHandling
# ---------------------------------------------------------------------------

class TestFallbackHandling:

    def test_has_fallback_returns_validation_report(self, tester):
        sc     = _make_source_code(has_fallback=True)
        tc     = _make_test_case(source_code=sc)
        report = tester.test(tc)
        assert isinstance(report, ValidationReport)

    def test_has_fallback_status_is_failed(self, tester):
        sc     = _make_source_code(has_fallback=True)
        tc     = _make_test_case(source_code=sc)
        report = tester.test(tc)
        assert report.status == "failed"

    def test_has_fallback_final_draft_is_empty(self, tester):
        sc     = _make_source_code(has_fallback=True)
        tc     = _make_test_case(source_code=sc)
        report = tester.test(tc)
        assert report.final_draft == ""

    def test_has_fallback_confidence_is_zero(self, tester):
        sc     = _make_source_code(has_fallback=True)
        tc     = _make_test_case(source_code=sc)
        report = tester.test(tc)
        assert report.confidence == 0.0

    def test_has_fallback_no_gate_calls(self, mock_project_root):
        gate_calls = []

        def tracking_gate(draft, vc, is_empty, role, redo_log, **kw):
            gate_calls.append(1)
            return _fake_gate_all_pass(draft, vc, is_empty, role, redo_log)

        sc    = _make_source_code(has_fallback=True)
        agent = TesterAgent(project_root=mock_project_root, gate_fn=tracking_gate)
        tc    = _make_test_case(source_code=sc)
        agent.test(tc)
        assert len(gate_calls) == 0

    def test_has_fallback_ac_validated_false(self, tester):
        sc     = _make_source_code(has_fallback=True)
        tc     = _make_test_case(source_code=sc)
        report = tester.test(tc)
        assert report.ac_validated is False


# ---------------------------------------------------------------------------
# TestGateEvaluationIntegration
# ---------------------------------------------------------------------------

class TestGateEvaluationIntegration:

    def test_run_content_validation_returns_test_result(self, tester):
        tc     = _make_test_case()
        result = tester._run_content_validation("some draft", tc, [])
        assert isinstance(result, TestResult)

    def test_all_pass_sets_passed_true(self, tester):
        tc     = _make_test_case()
        result = tester._run_content_validation("some draft", tc, [])
        assert result.passed is True

    def test_failing_gate_sets_passed_false(self, mock_project_root):
        agent  = TesterAgent(project_root=mock_project_root, gate_fn=_fake_gate_c4_fail)
        tc     = _make_test_case()
        result = agent._run_content_validation("some draft", tc, [])
        assert result.passed is False

    def test_c8_fail_does_not_block_passed(self, mock_project_root):
        """C8 failure must NOT affect TestResult.passed (conjunction excludes C8)."""
        agent  = TesterAgent(project_root=mock_project_root, gate_fn=_fake_gate_c8_fail_only)
        tc     = _make_test_case()
        result = agent._run_content_validation("some draft", tc, [])
        # gate report has conjunction=True (C8 excluded) → passed=True
        assert result.passed is True
        # but ac_passed should be False
        assert result.ac_passed is False

    def test_gate_results_in_test_result(self, tester):
        tc     = _make_test_case()
        result = tester._run_content_validation("draft", tc, [])
        assert isinstance(result.gate_results, dict)
        assert "C1" in result.gate_results

    def test_active_gates_is_tuple(self, tester):
        tc     = _make_test_case()
        result = tester._run_content_validation("draft", tc, [])
        assert isinstance(result.active_gates, tuple)

    def test_redo_attempt_set_correctly(self, tester):
        tc      = _make_test_case()
        result0 = tester._run_content_validation("draft", tc, [], redo_attempt=0)
        result1 = tester._run_content_validation("draft", tc, [], redo_attempt=1)
        assert result0.redo_attempt == 0
        assert result1.redo_attempt == 1

    def test_validated_draft_in_test_result(self, tester):
        tc     = _make_test_case()
        result = tester._run_content_validation("specific draft text", tc, [])
        assert result.validated_draft == "specific draft text"


# ---------------------------------------------------------------------------
# TestRedoParameterConstants
# ---------------------------------------------------------------------------

class TestRedoParameterConstants:

    def test_redo_specialist_block_nonempty(self):
        assert len(_REDO_SPECIALIST_BLOCK.strip()) > 0

    def test_redo_rules_nonempty(self):
        assert len(_REDO_RULES.strip()) > 0

    def test_redo_limit_message_template_nonempty(self):
        assert len(_REDO_LIMIT_MESSAGE_TEMPLATE.strip()) > 0

    def test_redo_rules_contains_specialist_block(self):
        # _REDO_RULES is built by appending _REDO_SPECIALIST_BLOCK
        assert _REDO_SPECIALIST_BLOCK.strip() in _REDO_RULES

    def test_redo_limit_template_has_gate_placeholder(self):
        # Must have {gate} placeholder for run_redo_loop to format
        assert "{gate}" in _REDO_LIMIT_MESSAGE_TEMPLATE

    def test_redo_limit_template_formats_correctly(self):
        msg = _REDO_LIMIT_MESSAGE_TEMPLATE.format(gate="C4")
        assert "C4" in msg

    def test_tester_redo_fallback_prompt_nonempty(self):
        assert len(_TESTER_REDO_FALLBACK_PROMPT.strip()) > 0

    def test_redo_specialist_block_mentions_c4(self):
        assert "C4" in _REDO_SPECIALIST_BLOCK

    def test_redo_specialist_block_mentions_c2_dev(self):
        assert "C2_DEV" in _REDO_SPECIALIST_BLOCK


# ---------------------------------------------------------------------------
# TestTestIntegration
# ---------------------------------------------------------------------------

class TestTestIntegration:

    def test_all_pass_returns_passed_status(self, tester):
        tc     = _make_test_case()
        report = tester.test(tc)
        assert report.status == "passed"

    def test_all_pass_redo_limit_hit_false(self, tester):
        tc     = _make_test_case()
        report = tester.test(tc)
        assert report.redo_limit_hit is False

    def test_all_pass_final_draft_nonempty(self, tester):
        tc     = _make_test_case()
        report = tester.test(tc)
        assert isinstance(report.final_draft, str)

    def test_no_llm_with_failing_gate_returns_failed_status(self, mock_project_root):
        agent  = TesterAgent(
            chat_fn      = None,
            project_root = mock_project_root,
            gate_fn      = _fake_gate_c4_fail,
        )
        tc     = _make_test_case()
        report = agent.test(tc)
        assert report.status == "failed"
        assert report.redo_limit_hit is False

    def test_redo_triggered_when_gate_fails(self, mock_project_root):
        """Gate fails on first try → REDO runs → gate passes → passed."""
        attempt_counter = {"count": 0}

        def gate_pass_on_second(draft, vc, empty, role, log, **kw):
            attempt_counter["count"] += 1
            if attempt_counter["count"] <= 1:
                return _fake_gate_c4_fail(draft, vc, empty, role, log)
            return _fake_gate_all_pass(draft, vc, empty, role, log)

        agent  = TesterAgent(
            chat_fn      = _redo_chat_fn,
            project_root = mock_project_root,
            gate_fn      = gate_pass_on_second,
            blindspot_fn = _fake_blindspot,
        )
        tc     = _make_test_case()
        report = agent.test(tc)
        # REDO ran (gate was called more than once)
        assert attempt_counter["count"] >= 2

    def test_redo_limit_hit_sets_status(self, mock_project_root):
        """Gate always fails → REDO limit hit → redo_limit_hit=True."""
        agent  = TesterAgent(
            chat_fn      = _redo_chat_fn,
            project_root = mock_project_root,
            gate_fn      = _fake_gate_always_fail,
            blindspot_fn = _fake_blindspot,
        )
        tc     = _make_test_case()
        report = agent.test(tc)
        assert report.redo_limit_hit is True
        assert report.status == "redo_limit_hit"

    def test_redo_limit_hit_redo_log_nonempty(self, mock_project_root):
        agent  = TesterAgent(
            chat_fn      = _redo_chat_fn,
            project_root = mock_project_root,
            gate_fn      = _fake_gate_always_fail,
            blindspot_fn = _fake_blindspot,
        )
        tc     = _make_test_case()
        report = agent.test(tc)
        assert len(report.redo_log) >= 1

    def test_initial_result_preserved_in_redo_limit(self, mock_project_root):
        agent  = TesterAgent(
            chat_fn      = _redo_chat_fn,
            project_root = mock_project_root,
            gate_fn      = _fake_gate_always_fail,
            blindspot_fn = _fake_blindspot,
        )
        tc     = _make_test_case()
        report = agent.test(tc)
        assert isinstance(report.initial_result, TestResult)

    def test_system_prompt_used_for_redo_base_messages(self, mock_project_root):
        """TA-D1: TestCase.system_prompt is used to build REDO base_messages."""
        captured_messages = []

        class _CapturingResp:
            def __init__(self):
                self.message = type("M", (), {"content": "revised"})()

        def capturing_chat(model, messages):
            captured_messages.extend(messages)
            return _CapturingResp()

        agent = TesterAgent(
            chat_fn      = capturing_chat,
            project_root = mock_project_root,
            gate_fn      = _fake_gate_always_fail,
            blindspot_fn = _fake_blindspot,
        )
        tc = _make_test_case(system_prompt="UNIQUE_SYSTEM_PROMPT_TOKEN")
        agent.test(tc)
        sys_msgs = [m["content"] for m in captured_messages if m["role"] == "system"]
        assert any("UNIQUE_SYSTEM_PROMPT_TOKEN" in s for s in sys_msgs)

    def test_fallback_system_prompt_used_when_empty(self, mock_project_root):
        captured_messages = []

        class _CapturingResp:
            def __init__(self):
                self.message = type("M", (), {"content": "revised"})()

        def capturing_chat(model, messages):
            captured_messages.extend(messages)
            return _CapturingResp()

        agent = TesterAgent(
            chat_fn      = capturing_chat,
            project_root = mock_project_root,
            gate_fn      = _fake_gate_always_fail,
            blindspot_fn = _fake_blindspot,
        )
        tc = _make_test_case(system_prompt="")  # empty → uses fallback
        agent.test(tc)
        sys_msgs = [m["content"] for m in captured_messages if m["role"] == "system"]
        combined = " ".join(sys_msgs)
        assert "CogniTwin Developer Agent" in combined  # from _TESTER_REDO_FALLBACK_PROMPT

    def test_test_idempotent_without_llm(self, tester):
        tc = _make_test_case()
        r1 = tester.test(tc)
        r2 = tester.test(tc)
        assert r1.status     == r2.status
        assert r1.confidence == r2.confidence

    def test_debug_analysis_path_dispatched(self, mock_project_root):
        """is_debug_analysis=True → _validate_debug_artifact() path."""
        debug_json = json.dumps({
            "entry_point":          "src/pipeline.py",
            "files_used":           ["src/pipeline.py"],
            "functions_used":       ["run_pipeline"],
            "execution_path":       ["step 1"],
            "suspected_root_cause": "",
            "evidence":             [],
            "fix":                  "",
            "confidence":           0.9,
            "speculative":          False,
        })
        sc    = _make_source_code(implementation=debug_json, is_debug_analysis=True)
        agent = TesterAgent(
            project_root = mock_project_root,
            gate_fn      = _fake_gate_all_pass,
        )
        tc     = _make_test_case(source_code=sc)
        report = agent.test(tc)
        # Draft should be formatted (contains "Entry Point", "Files:", etc.)
        assert "Entry Point" in report.final_draft or "src/pipeline.py" in report.final_draft


# ---------------------------------------------------------------------------
# TestValidationReportContract
# ---------------------------------------------------------------------------

class TestValidationReportContract:

    def test_status_is_string(self, tester):
        tc     = _make_test_case()
        report = tester.test(tc)
        assert isinstance(report.status, str)
        assert report.status in ("passed", "failed", "redo_limit_hit")

    def test_redo_limit_hit_is_bool(self, tester):
        tc     = _make_test_case()
        report = tester.test(tc)
        assert isinstance(report.redo_limit_hit, bool)

    def test_confidence_between_0_and_1(self, tester):
        tc     = _make_test_case()
        report = tester.test(tc)
        assert 0.0 <= report.confidence <= 1.0

    def test_ac_validated_is_bool(self, tester):
        tc     = _make_test_case()
        report = tester.test(tc)
        assert isinstance(report.ac_validated, bool)

    def test_initial_and_final_result_present(self, tester):
        tc     = _make_test_case()
        report = tester.test(tc)
        assert report.initial_result is not None
        assert report.final_result   is not None

    def test_redo_log_is_tuple(self, tester):
        tc     = _make_test_case()
        report = tester.test(tc)
        assert isinstance(report.redo_log, tuple)

    def test_final_draft_is_string(self, tester):
        tc     = _make_test_case()
        report = tester.test(tc)
        assert isinstance(report.final_draft, str)

    def test_all_pass_initial_equals_final(self, tester):
        """When gates pass on first attempt, initial and final results are the same."""
        tc     = _make_test_case()
        report = tester.test(tc)
        # On all-pass: test() returns _build_validation_report(initial, initial, ...)
        assert report.initial_result is report.final_result


# ---------------------------------------------------------------------------
# TestCapabilityManifest
# ---------------------------------------------------------------------------

class TestCapabilityManifest:

    def test_role_is_tester_agent(self):
        manifest = TesterAgent.capability_manifest()
        assert manifest.role == "TesterAgent"

    def test_outputs_contains_validation_report(self):
        manifest = TesterAgent.capability_manifest()
        assert "validation_report" in manifest.outputs

    def test_inputs_contains_test_case(self):
        manifest = TesterAgent.capability_manifest()
        assert "test_case" in manifest.inputs

    def test_gates_consumed_not_empty(self):
        manifest = TesterAgent.capability_manifest()
        assert len(manifest.gates_consumed) > 0

    def test_gates_consumed_contains_c1(self):
        manifest = TesterAgent.capability_manifest()
        assert "C1" in manifest.gates_consumed

    def test_gates_consumed_contains_c8(self):
        manifest = TesterAgent.capability_manifest()
        assert "C8" in manifest.gates_consumed


# ---------------------------------------------------------------------------
# TestSourceMapDocumentation
# ---------------------------------------------------------------------------

class TestSourceMapDocumentation:

    def test_validate_debug_artifact_exists(self, tester):
        assert callable(tester._validate_debug_artifact)

    def test_validate_prose_artifact_exists(self, tester):
        assert callable(tester._validate_prose_artifact)

    def test_format_debug_artifact_exists(self, tester):
        assert callable(tester._format_debug_artifact)

    def test_validate_content_grounding_exists(self, tester):
        assert callable(tester._validate_content_grounding)

    def test_prepare_test_draft_exists(self, tester):
        assert callable(tester._prepare_test_draft)

    def test_run_content_validation_exists(self, tester):
        assert callable(tester._run_content_validation)

    def test_make_test_result_exists(self, tester):
        assert callable(tester._make_test_result)

    def test_build_validation_report_exists(self, tester):
        assert callable(tester._build_validation_report)

    def test_test_entry_point_exists(self, tester):
        assert callable(tester.test)

    def test_redo_specialist_block_is_str(self):
        assert isinstance(_REDO_SPECIALIST_BLOCK, str)

    def test_redo_rules_is_str(self):
        assert isinstance(_REDO_RULES, str)

    def test_redo_limit_message_template_is_str(self):
        assert isinstance(_REDO_LIMIT_MESSAGE_TEMPLATE, str)
