"""
tests/test_development_team/test_development_team_agent.py
===========================================================
Deterministic unit tests for DevelopmentTeamAgent (Step 5).

All tests use injected stub sub-agents — no real LLM, no file system access,
no production pipeline wiring.

Test groups
-----------
  TestCallOrder                   — BA → Arch → SDA → Tester call order enforced
  TestArtifactHandoff             — artifacts propagate between sub-agents correctly
  TestWorkflowContextSingleSource — ba_artifact.workflow_context is the ONLY source
  TestCodebaseContextPassThrough  — codebase_context is passed, never built
  TestAcceptanceCriteriaRouting   — AC from parameter and from task.context both work
  TestTestCaseAssembly            — TestCase fields assembled correctly
  TestValidationReportReturn      — ValidationReport returned from TesterAgent
  TestWorkflowModeFastReturn      — workflow_mode=True bypasses TesterAgent
  TestFallbackSourceCode          — has_fallback=True flows through to ValidationReport
  TestNoLLMExecutionPath          — orchestrate() runs without any chat_fn
  TestSubAgentInjection           — all four sub-agents are injectable and used
  TestOldPathRegressionSafety     — production files untouched; old paths still importable
  TestCapabilityManifest          — capability manifest fields correct
  TestWorkflowFastReturnEdgeCases — short / empty workflow output → status=failed
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, call, patch

import pytest

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Stub heavy optional deps before any project import
sys.modules.setdefault("ollama",   MagicMock())
sys.modules.setdefault("chromadb", MagicMock())

from src.agents.development_team.development_team_agent import (  # noqa: E402
    DevelopmentTeamAgent,
)
from src.agents.development_team.contracts import (               # noqa: E402
    BArtifact,
    SourceCode,
    TechnicalDesign,
    TestCase,
    TestResult,
    ValidationReport,
)
from src.core.schemas import AgentTask, AgentRole                  # noqa: E402


# ---------------------------------------------------------------------------
# Shared factory helpers
# ---------------------------------------------------------------------------

def _make_task(
    masked_input: str = "Build a sprint plan.",
    context: dict | None = None,
    session_id: str = "sess-test",
) -> AgentTask:
    return AgentTask(
        masked_input=masked_input,
        role=AgentRole.DEVELOPMENT_TEAM,
        context=context or {},
        session_id=session_id,
    )


def _make_ba_artifact(workflow_context: str = "WF_CTX") -> BArtifact:
    return BArtifact(
        source_request="Build a sprint plan.",
        business_need="Team needs sprint tasks.",
        goal_snapshot="Build a sprint plan.",
        requirements=("req1",),
        scope_boundary=(),
        workflow_context=workflow_context,
        constraints="",
        task_type="other",
        language="en",
        strategy_hint="direct",
        target_role="Developer Agent",
        is_execution_phase=False,
        missing_files=(),
    )


def _make_technical_design(system_prompt: str = "SYS_PROMPT") -> TechnicalDesign:
    td = TechnicalDesign()
    td.system_prompt = system_prompt
    td.ontology_constraints = ["oc1"]
    return td


def _make_source_code(
    implementation: str = "def main(): pass",
    workflow_mode: bool = False,
    has_fallback: bool = False,
) -> SourceCode:
    return SourceCode(
        implementation=implementation,
        language="en",
        task_type="other",
        is_debug_analysis=False,
        workflow_mode=workflow_mode,
        codebase_context_used=False,
        has_fallback=has_fallback,
    )


def _make_test_result(passed: bool = True) -> TestResult:
    return TestResult(
        passed=passed,
        gate_results={"C1": {"pass": True, "evidence": "ok"}},
        active_gates=("C1",),
        grounding_checks={"non_empty_solution": True},
        grounding_issues=(),
        confidence=0.9,
        validated_draft="def main(): pass",
        redo_attempt=0,
        ac_passed=True,
        ac_evidence="AC ok",
    )


def _make_validation_report(
    status: str = "passed",
    final_draft: str = "def main(): pass",
) -> ValidationReport:
    tr = _make_test_result()
    return ValidationReport(
        final_draft=final_draft,
        status=status,
        redo_limit_hit=False,
        initial_result=tr,
        final_result=tr,
        redo_log=(),
        confidence=0.9,
        ac_validated=True,
    )


# ---------------------------------------------------------------------------
# Stub sub-agents
# ---------------------------------------------------------------------------

class StubBA:
    def __init__(self, artifact: BArtifact | None = None) -> None:
        self._artifact = artifact or _make_ba_artifact()
        self.calls: list[AgentTask] = []

    def analyze(self, task: AgentTask, ba_ontology_vocab=None) -> BArtifact:
        self.calls.append(task)
        return self._artifact


class StubArch:
    def __init__(self, design: TechnicalDesign | None = None) -> None:
        self._design = design or _make_technical_design()
        self.calls: list[tuple] = []

    def design(self, task, ba_artifact, acceptance_criteria) -> TechnicalDesign:
        self.calls.append((task, ba_artifact, acceptance_criteria))
        return self._design


class StubSDA:
    def __init__(self, source_code: SourceCode | None = None) -> None:
        self._sc = source_code or _make_source_code()
        self.calls: list[tuple] = []

    def implement(self, task, ba_artifact, technical_design, **kwargs) -> SourceCode:
        self.calls.append((task, ba_artifact, technical_design, kwargs))
        return self._sc


class StubTester:
    def __init__(self, report: ValidationReport | None = None) -> None:
        self._report = report or _make_validation_report()
        self.calls: list[tuple] = []

    def test(self, test_case, *, ba_artifact, technical_design) -> ValidationReport:
        self.calls.append((test_case, ba_artifact, technical_design))
        return self._report


def _make_agent(
    *,
    ba_artifact: BArtifact | None = None,
    technical_design: TechnicalDesign | None = None,
    source_code: SourceCode | None = None,
    validation_report: ValidationReport | None = None,
) -> tuple[DevelopmentTeamAgent, StubBA, StubArch, StubSDA, StubTester]:
    """Build an agent with all four stubs injected. Returns (agent, ba, arch, sda, tester)."""
    ba      = StubBA(ba_artifact)
    arch    = StubArch(technical_design)
    sda     = StubSDA(source_code)
    tester  = StubTester(validation_report)
    agent   = DevelopmentTeamAgent(
        ba_agent       = ba,
        architect_agent= arch,
        sda_agent      = sda,
        tester_agent   = tester,
    )
    return agent, ba, arch, sda, tester


# ===========================================================================
# 1. Call order
# ===========================================================================

class TestCallOrder:

    def test_ba_called_once(self):
        agent, ba, arch, sda, tester = _make_agent()
        task = _make_task()
        agent.orchestrate(task)
        assert len(ba.calls) == 1

    def test_arch_called_once(self):
        agent, ba, arch, sda, tester = _make_agent()
        agent.orchestrate(_make_task())
        assert len(arch.calls) == 1

    def test_sda_called_once(self):
        agent, ba, arch, sda, tester = _make_agent()
        agent.orchestrate(_make_task())
        assert len(sda.calls) == 1

    def test_tester_called_once(self):
        agent, ba, arch, sda, tester = _make_agent()
        agent.orchestrate(_make_task())
        assert len(tester.calls) == 1

    def test_ba_before_arch(self):
        """BA must produce artifact before Arch.design() can receive it."""
        order: list[str] = []

        class OrderedBA:
            def analyze(self, task, ba_ontology_vocab=None):
                order.append("ba")
                return _make_ba_artifact()

        class OrderedArch:
            def design(self, task, ba_artifact, ac):
                order.append("arch")
                return _make_technical_design()

        class OrderedSDA:
            def implement(self, task, ba, td, **kw):
                order.append("sda")
                return _make_source_code()

        class OrderedTester:
            def test(self, tc, *, ba_artifact, technical_design):
                order.append("tester")
                return _make_validation_report()

        agent = DevelopmentTeamAgent(
            ba_agent=OrderedBA(),
            architect_agent=OrderedArch(),
            sda_agent=OrderedSDA(),
            tester_agent=OrderedTester(),
        )
        agent.orchestrate(_make_task())
        assert order == ["ba", "arch", "sda", "tester"]


# ===========================================================================
# 2. Artifact handoff
# ===========================================================================

class TestArtifactHandoff:

    def test_ba_artifact_passed_to_arch(self):
        ba_art = _make_ba_artifact(workflow_context="WFCTX_ARCH")
        agent, ba, arch, sda, tester = _make_agent(ba_artifact=ba_art)
        agent.orchestrate(_make_task())
        _task_arg, ba_arg, _ac_arg = arch.calls[0]
        assert ba_arg is ba_art

    def test_ba_artifact_passed_to_sda(self):
        ba_art = _make_ba_artifact(workflow_context="WFCTX_SDA")
        agent, ba, arch, sda, tester = _make_agent(ba_artifact=ba_art)
        agent.orchestrate(_make_task())
        _task, ba_arg, _td, _kw = sda.calls[0]
        assert ba_arg is ba_art

    def test_technical_design_passed_to_sda(self):
        td = _make_technical_design(system_prompt="TD_FOR_SDA")
        agent, ba, arch, sda, tester = _make_agent(technical_design=td)
        agent.orchestrate(_make_task())
        _task, _ba, td_arg, _kw = sda.calls[0]
        assert td_arg is td

    def test_ba_artifact_passed_to_tester(self):
        ba_art = _make_ba_artifact()
        agent, ba, arch, sda, tester = _make_agent(ba_artifact=ba_art)
        agent.orchestrate(_make_task())
        _tc, ba_arg, _td = tester.calls[0]
        assert ba_arg is ba_art

    def test_technical_design_passed_to_tester(self):
        td = _make_technical_design()
        agent, ba, arch, sda, tester = _make_agent(technical_design=td)
        agent.orchestrate(_make_task())
        _tc, _ba, td_arg = tester.calls[0]
        assert td_arg is td


# ===========================================================================
# 3. workflow_context single-source (TC-1)
# ===========================================================================

class TestWorkflowContextSingleSource:

    def test_sda_receives_ba_workflow_context(self):
        """SDA.implement() must receive workflow_context from ba_artifact, not task.context."""
        ba_art = _make_ba_artifact(workflow_context="EXCLUSIVE_WF_CTX")
        agent, ba, arch, sda, tester = _make_agent(ba_artifact=ba_art)
        # Put a conflicting workflow context in task.context — orchestrate must ignore it
        task = _make_task(context={
            "sm_output": "SM_OVERRIDE",
            "po_output": "PO_OVERRIDE",
        })
        agent.orchestrate(task)
        _task, _ba, _td, kwargs = sda.calls[0]
        assert kwargs["workflow_context"] == "EXCLUSIVE_WF_CTX"

    def test_task_context_wf_fields_not_forwarded_to_sda(self):
        task = _make_task(context={"sm_output": "X", "po_output": "Y"})
        ba_art = _make_ba_artifact(workflow_context="FROM_BA")
        agent, ba, arch, sda, tester = _make_agent(ba_artifact=ba_art)
        agent.orchestrate(task)
        _task, _ba, _td, kwargs = sda.calls[0]
        assert "sm_output" not in kwargs
        assert "po_output" not in kwargs

    def test_empty_ba_workflow_context_is_forwarded_as_empty(self):
        ba_art = _make_ba_artifact(workflow_context="")
        agent, ba, arch, sda, tester = _make_agent(ba_artifact=ba_art)
        agent.orchestrate(_make_task())
        _task, _ba, _td, kwargs = sda.calls[0]
        assert kwargs["workflow_context"] == ""


# ===========================================================================
# 4. codebase_context pass-through
# ===========================================================================

class TestCodebaseContextPassThrough:

    def test_codebase_context_forwarded_to_sda(self):
        agent, ba, arch, sda, tester = _make_agent()
        agent.orchestrate(_make_task(), codebase_context="CB_CTX", sprint_context="")
        _task, _ba, _td, kwargs = sda.calls[0]
        assert "CB_CTX" in kwargs["codebase_context"]

    def test_sprint_context_included_in_combined(self):
        agent, ba, arch, sda, tester = _make_agent()
        agent.orchestrate(
            _make_task(),
            codebase_context="CB",
            sprint_context="SP",
        )
        _task, _ba, _td, kwargs = sda.calls[0]
        assert "CB" in kwargs["codebase_context"]
        assert "SP" in kwargs["codebase_context"]

    def test_test_case_codebase_context_matches_combined(self):
        agent, ba, arch, sda, tester = _make_agent()
        agent.orchestrate(
            _make_task(),
            codebase_context="CB",
            sprint_context="SP",
        )
        test_case: TestCase = tester.calls[0][0]
        assert "CB" in test_case.codebase_context
        assert "SP" in test_case.codebase_context

    def test_empty_codebase_and_sprint_stay_empty(self):
        agent, ba, arch, sda, tester = _make_agent()
        agent.orchestrate(_make_task(), codebase_context="", sprint_context="")
        _task, _ba, _td, kwargs = sda.calls[0]
        assert kwargs["codebase_context"] == ""


# ===========================================================================
# 5. acceptance_criteria routing
# ===========================================================================

class TestAcceptanceCriteriaRouting:

    def test_ac_from_parameter_passed_to_arch(self):
        agent, ba, arch, sda, tester = _make_agent()
        agent.orchestrate(_make_task(), acceptance_criteria=["AC1", "AC2"])
        _task, _ba, ac = arch.calls[0]
        assert list(ac) == ["AC1", "AC2"]

    def test_ac_from_task_context_when_not_in_parameter(self):
        agent, ba, arch, sda, tester = _make_agent()
        task = _make_task(context={"acceptance_criteria": ["TC_AC1"]})
        agent.orchestrate(task)
        _task, _ba, ac = arch.calls[0]
        assert "TC_AC1" in list(ac)

    def test_parameter_overrides_task_context(self):
        """Explicit parameter takes precedence; task.context AC is ignored."""
        agent, ba, arch, sda, tester = _make_agent()
        task = _make_task(context={"acceptance_criteria": ["CONTEXT_AC"]})
        agent.orchestrate(task, acceptance_criteria=["PARAM_AC"])
        _task, _ba, ac = arch.calls[0]
        assert list(ac) == ["PARAM_AC"]

    def test_ac_forwarded_to_test_case(self):
        agent, ba, arch, sda, tester = _make_agent()
        agent.orchestrate(_make_task(), acceptance_criteria=["AC_TC"])
        test_case: TestCase = tester.calls[0][0]
        assert "AC_TC" in test_case.acceptance_criteria

    def test_empty_ac_results_in_empty_tuple_in_test_case(self):
        agent, ba, arch, sda, tester = _make_agent()
        agent.orchestrate(_make_task(), acceptance_criteria=[])
        test_case: TestCase = tester.calls[0][0]
        assert test_case.acceptance_criteria == ()


# ===========================================================================
# 6. TestCase assembly
# ===========================================================================

class TestTestCaseAssembly:

    def _run(self, **kwargs):
        agent, ba, arch, sda, tester = _make_agent(**kwargs)
        agent.orchestrate(_make_task(), acceptance_criteria=["AC"], vector_context="VC")
        return tester.calls[0][0]  # the TestCase

    def test_source_code_is_sda_output(self):
        sc = _make_source_code(implementation="# code")
        tc = self._run(source_code=sc)
        assert tc.source_code is sc

    def test_acceptance_criteria_tuple(self):
        tc = self._run()
        assert isinstance(tc.acceptance_criteria, tuple)
        assert "AC" in tc.acceptance_criteria

    def test_vector_context_forwarded(self):
        agent, ba, arch, sda, tester = _make_agent()
        agent.orchestrate(_make_task(), vector_context="VEC_DATA")
        tc: TestCase = tester.calls[0][0]
        assert tc.vector_context == "VEC_DATA"

    def test_ontology_constraints_from_technical_design(self):
        td = _make_technical_design()
        td.ontology_constraints = ["OC_X", "OC_Y"]
        agent, ba, arch, sda, tester = _make_agent(technical_design=td)
        agent.orchestrate(_make_task())
        tc: TestCase = tester.calls[0][0]
        assert "OC_X" in tc.ontology_constraints
        assert "OC_Y" in tc.ontology_constraints

    def test_missing_files_from_ba_artifact(self):
        import dataclasses
        ba_art = dataclasses.replace(_make_ba_artifact(), missing_files=("file_a.ttl",))
        agent, ba, arch, sda, tester = _make_agent(ba_artifact=ba_art)
        agent.orchestrate(_make_task())
        tc: TestCase = tester.calls[0][0]
        assert "file_a.ttl" in tc.missing_files

    def test_system_prompt_from_technical_design(self):
        td = _make_technical_design(system_prompt="SP_FROM_TD")
        agent, ba, arch, sda, tester = _make_agent(technical_design=td)
        agent.orchestrate(_make_task())
        tc: TestCase = tester.calls[0][0]
        assert tc.system_prompt == "SP_FROM_TD"

    def test_query_from_ba_source_request(self):
        agent, ba, arch, sda, tester = _make_agent()
        agent.orchestrate(_make_task())
        tc: TestCase = tester.calls[0][0]
        assert tc.query == "Build a sprint plan."

    def test_session_id_forwarded(self):
        agent, ba, arch, sda, tester = _make_agent()
        agent.orchestrate(_make_task(session_id="SID-99"))
        tc: TestCase = tester.calls[0][0]
        assert tc.session_id == "SID-99"

    def test_test_case_is_frozen(self):
        import dataclasses
        agent, ba, arch, sda, tester = _make_agent()
        agent.orchestrate(_make_task())
        tc: TestCase = tester.calls[0][0]
        assert dataclasses.is_dataclass(tc)
        with pytest.raises((dataclasses.FrozenInstanceError, TypeError)):
            tc.query = "mutated"  # type: ignore[misc]


# ===========================================================================
# 7. ValidationReport return
# ===========================================================================

class TestValidationReportReturn:

    def test_orchestrate_returns_validation_report(self):
        agent, ba, arch, sda, tester = _make_agent()
        result = agent.orchestrate(_make_task())
        assert isinstance(result, ValidationReport)

    def test_returned_report_is_tester_output(self):
        expected = _make_validation_report(final_draft="TESTER_OUTPUT")
        agent, ba, arch, sda, tester = _make_agent(validation_report=expected)
        result = agent.orchestrate(_make_task())
        assert result is expected

    def test_status_passes_through(self):
        rpt = _make_validation_report(status="failed")
        agent, ba, arch, sda, tester = _make_agent(validation_report=rpt)
        result = agent.orchestrate(_make_task())
        assert result.status == "failed"


# ===========================================================================
# 8. Workflow-mode fast-return (Decision 5-D5: Option A)
# ===========================================================================

class TestWorkflowModeFastReturn:

    def _orchestrate_workflow(self, implementation: str) -> tuple[ValidationReport, StubTester]:
        sc = _make_source_code(implementation=implementation, workflow_mode=True)
        agent, ba, arch, sda, tester = _make_agent(source_code=sc)
        result = agent.orchestrate(_make_task())
        return result, tester

    def test_tester_not_called_in_workflow_mode(self):
        _result, tester = self._orchestrate_workflow("Sprint tasks for week 1.")
        assert len(tester.calls) == 0

    def test_workflow_mode_returns_validation_report(self):
        result, _ = self._orchestrate_workflow("Sprint tasks for week 1.")
        assert isinstance(result, ValidationReport)

    def test_workflow_mode_status_passed_when_substantive(self):
        # Single-mode contract: substantive output must include a fenced code
        # block (real file content), not just prose length.
        result, _ = self._orchestrate_workflow(
            "Sprint tasks for week 1.\n```app.py\nx = 1\n```"
        )
        assert result.status == "passed"

    def test_workflow_mode_status_failed_when_prose_only(self):
        # Prose without any fenced code block is no longer "passed" — the
        # workflow path must emit real files.
        result, _ = self._orchestrate_workflow("Sprint tasks for week 1, no code.")
        assert result.status == "failed"

    def test_workflow_mode_final_draft_is_implementation(self):
        impl = "Sprint tasks for week 1, tasks for week 2."
        result, _ = self._orchestrate_workflow(impl)
        assert result.final_draft == impl

    def test_workflow_mode_redo_limit_hit_is_false(self):
        result, _ = self._orchestrate_workflow("Sprint tasks.")
        assert result.redo_limit_hit is False

    def test_workflow_mode_ac_validated_is_true(self):
        result, _ = self._orchestrate_workflow("Sprint tasks.")
        assert result.ac_validated is True

    def test_workflow_mode_initial_result_grounding_bypass_flag(self):
        result, _ = self._orchestrate_workflow("Sprint tasks.")
        assert result.initial_result.grounding_checks.get("workflow_bypass") is True

    def test_workflow_mode_bypasses_gate_evaluation(self):
        """gate_results must be empty — no gate functions called."""
        result, _ = self._orchestrate_workflow("Sprint tasks.")
        assert result.initial_result.gate_results == {}

    def test_workflow_mode_result_is_both_initial_and_final(self):
        result, _ = self._orchestrate_workflow("Sprint tasks.")
        assert result.initial_result is result.final_result


# ===========================================================================
# 9. Fallback SourceCode behavior
# ===========================================================================

class TestFallbackSourceCode:

    def test_fallback_source_code_still_passes_to_tester(self):
        """has_fallback is informational; TesterAgent still receives the TestCase."""
        sc = _make_source_code(implementation="fallback text", has_fallback=True)
        agent, ba, arch, sda, tester = _make_agent(source_code=sc)
        agent.orchestrate(_make_task())
        tc: TestCase = tester.calls[0][0]
        assert tc.source_code.has_fallback is True

    def test_fallback_workflow_mode_bypasses_tester(self):
        """workflow_mode takes priority over has_fallback — tester still not called."""
        sc = _make_source_code(
            implementation="workflow fallback",
            workflow_mode=True,
            has_fallback=True,
        )
        agent, ba, arch, sda, tester = _make_agent(source_code=sc)
        agent.orchestrate(_make_task())
        assert len(tester.calls) == 0


# ===========================================================================
# 10. No-LLM execution path
# ===========================================================================

class TestNoLLMExecutionPath:

    def test_orchestrate_with_no_chat_fn(self):
        """orchestrate() must complete without chat_fn when stubs are injected."""
        agent, _, _, _, _ = _make_agent()
        result = agent.orchestrate(_make_task())
        assert isinstance(result, ValidationReport)

    def test_orchestrate_with_chat_fn_none(self):
        """Explicit chat_fn=None must not raise."""
        agent = DevelopmentTeamAgent(
            chat_fn=None,
            ba_agent=StubBA(),
            architect_agent=StubArch(),
            sda_agent=StubSDA(),
            tester_agent=StubTester(),
        )
        result = agent.orchestrate(_make_task())
        assert isinstance(result, ValidationReport)

    def test_multiple_calls_are_independent(self):
        """Each orchestrate() call is independent; no shared mutable state leaks."""
        # Use separate stub instances per call to verify no cross-call state bleeding.
        ba1, ba2 = StubBA(), StubBA()
        arch1, arch2 = StubArch(), StubArch()
        sda1, sda2 = StubSDA(), StubSDA()
        tester1 = StubTester(_make_validation_report(final_draft="CALL_1"))
        tester2 = StubTester(_make_validation_report(final_draft="CALL_2"))
        a1 = DevelopmentTeamAgent(ba_agent=ba1, architect_agent=arch1, sda_agent=sda1, tester_agent=tester1)
        a2 = DevelopmentTeamAgent(ba_agent=ba2, architect_agent=arch2, sda_agent=sda2, tester_agent=tester2)
        r1 = a1.orchestrate(_make_task())
        r2 = a2.orchestrate(_make_task())
        assert r1.final_draft == "CALL_1"
        assert r2.final_draft == "CALL_2"
        # Neither agent's sub-agents were called by the other
        assert len(ba1.calls) == 1 and len(ba2.calls) == 1
        assert len(tester1.calls) == 1 and len(tester2.calls) == 1


# ===========================================================================
# 11. Sub-agent injection
# ===========================================================================

class TestSubAgentInjection:

    def test_injected_ba_is_used(self):
        custom_ba = StubBA(_make_ba_artifact(workflow_context="CUSTOM_BA"))
        agent = DevelopmentTeamAgent(
            ba_agent=custom_ba,
            architect_agent=StubArch(),
            sda_agent=StubSDA(),
            tester_agent=StubTester(),
        )
        agent.orchestrate(_make_task())
        assert len(custom_ba.calls) == 1

    def test_injected_arch_is_used(self):
        custom_arch = StubArch(_make_technical_design(system_prompt="INJECTED_ARCH"))
        agent = DevelopmentTeamAgent(
            ba_agent=StubBA(),
            architect_agent=custom_arch,
            sda_agent=StubSDA(),
            tester_agent=StubTester(),
        )
        agent.orchestrate(_make_task())
        assert len(custom_arch.calls) == 1

    def test_injected_sda_is_used(self):
        custom_sda = StubSDA(_make_source_code(implementation="INJECTED_SDA"))
        agent = DevelopmentTeamAgent(
            ba_agent=StubBA(),
            architect_agent=StubArch(),
            sda_agent=custom_sda,
            tester_agent=StubTester(),
        )
        agent.orchestrate(_make_task())
        assert len(custom_sda.calls) == 1

    def test_injected_tester_is_used(self):
        expected = _make_validation_report(final_draft="INJECTED_TESTER")
        custom_tester = StubTester(expected)
        agent = DevelopmentTeamAgent(
            ba_agent=StubBA(),
            architect_agent=StubArch(),
            sda_agent=StubSDA(),
            tester_agent=custom_tester,
        )
        result = agent.orchestrate(_make_task())
        assert result is expected

    def test_all_four_injected(self):
        agent, ba, arch, sda, tester = _make_agent()
        agent.orchestrate(_make_task())
        assert len(ba.calls) == 1
        assert len(arch.calls) == 1
        assert len(sda.calls) == 1
        assert len(tester.calls) == 1


# ===========================================================================
# 12. Old-path regression safety
# ===========================================================================

class TestOldPathRegressionSafety:

    def test_old_developer_agent_still_importable(self):
        """src.agents.developer_agent must not be broken by Step 5."""
        import importlib
        mod = importlib.import_module("src.agents.developer_agent")
        assert hasattr(mod, "DevelopmentTeamAgent")

    def test_old_developer_orchestrator_still_importable(self):
        import importlib
        mod = importlib.import_module("src.agents.developer_orchestrator")
        assert mod is not None

    def test_old_developer_runner_still_importable(self):
        import importlib
        mod = importlib.import_module("src.pipeline.developer_runner")
        assert mod is not None

    def test_new_dta_does_not_shadow_old_import(self):
        """
        The new DevelopmentTeamAgent is in a DIFFERENT import path.
        Importing the new one must not alter the old module's namespace.
        """
        from src.agents.development_team.development_team_agent import (
            DevelopmentTeamAgent as NewDTA,
        )
        from src.agents.developer_agent import (
            DevelopmentTeamAgent as OldDTA,
        )
        assert NewDTA is not OldDTA


# ===========================================================================
# 13. Capability manifest
# ===========================================================================

class TestCapabilityManifest:

    def test_capability_manifest_is_callable(self):
        manifest = DevelopmentTeamAgent.capability_manifest()
        assert manifest is not None

    def test_manifest_role_is_development_team_agent(self):
        manifest = DevelopmentTeamAgent.capability_manifest()
        assert manifest.role == "DevelopmentTeamAgent"

    def test_manifest_outputs_contains_validation_report(self):
        manifest = DevelopmentTeamAgent.capability_manifest()
        assert "validation_report" in manifest.outputs

    def test_manifest_gates_consumed_is_empty(self):
        manifest = DevelopmentTeamAgent.capability_manifest()
        assert manifest.gates_consumed == ()

    def test_manifest_inputs_include_task(self):
        manifest = DevelopmentTeamAgent.capability_manifest()
        assert "task" in manifest.inputs

    def test_manifest_inputs_include_codebase_context(self):
        manifest = DevelopmentTeamAgent.capability_manifest()
        assert "codebase_context" in manifest.inputs


# ===========================================================================
# 14. Workflow fast-return edge cases
# ===========================================================================

class TestWorkflowFastReturnEdgeCases:

    def _run_wf(self, impl: str) -> ValidationReport:
        sc = _make_source_code(implementation=impl, workflow_mode=True)
        agent, ba, arch, sda, tester = _make_agent(source_code=sc)
        return agent.orchestrate(_make_task())

    def test_empty_string_workflow_output_status_failed(self):
        result = self._run_wf("")
        assert result.status == "failed"

    def test_short_workflow_output_status_failed(self):
        result = self._run_wf("OK")  # 2 chars < 15
        assert result.status == "failed"

    def test_substantive_with_code_block_is_passed(self):
        # Single-mode contract: >=15 chars AND a fenced code block → passed.
        result = self._run_wf("```app.py\nx = 1\n```")
        assert result.status == "passed"

    def test_long_prose_without_code_block_is_failed(self):
        # Length alone is no longer sufficient — a code block is required.
        result = self._run_wf("x" * 50)
        assert result.status == "failed"

    def test_short_output_confidence_is_zero(self):
        result = self._run_wf("short")
        assert result.confidence == 0.0

    def test_short_output_initial_passed_is_false(self):
        result = self._run_wf("short")
        assert result.initial_result.passed is False

    def test_short_output_grounding_non_empty_solution_false(self):
        result = self._run_wf("short")
        assert result.initial_result.grounding_checks.get("non_empty_solution") is False

    def test_short_output_has_grounding_issue(self):
        result = self._run_wf("short")
        assert len(result.initial_result.grounding_issues) > 0

    def test_short_output_redo_log_is_empty(self):
        result = self._run_wf("short")
        assert result.redo_log == ()

    def test_substantive_output_confidence_is_one(self):
        result = self._run_wf("```app.py\n" + "A" * 20 + "\n```")
        assert result.confidence == 1.0
