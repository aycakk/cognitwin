"""
tests/test_developer_runner/test_step6_flag_behavior.py
========================================================
Step 6 + Step 7 deterministic unit tests.

All tests are no-LLM, no filesystem, no live sprint state.
Sub-agents and infrastructure singletons are stubbed via monkeypatch or
direct injection.

Test groups
-----------
  TestConverterFunction
      Pure-function tests for _convert_validation_report_to_agent_response().
      No flag dependency.  Covers all field mappings, status branches,
      fallback text, redo_log conversion, blindspot decoration.

  TestOldPathPreservedWhenFlagOff
      Confirms that with USE_MODULAR_AGENTS=False the old
      DevelopmentTeamOrchestrator path is called and _ModularDTA.orchestrate()
      is never called.  Task lifecycle commands remain functional.

  TestNewPathWhenFlagOn
      Confirms that with USE_MODULAR_AGENTS=True the new
      _process_developer_message_v2() path is entered, infrastructure is
      passed correctly to orchestrate(), and the result is converted properly.

  TestInfrastructurePassThrough
      Verifies specific infrastructure fields (codebase_context,
      sprint_context, vector_context, acceptance_criteria, agent_role,
      workflow-mode sprint skip) flow through v2 without modification.

  TestErrorHandling
      Confirms that an exception raised inside orchestrate() produces a
      TaskStatus.FAILED AgentResponse without propagating.

  TestLegacyBypass  (Step 7 — Decisions B1-C and B2-C)
      Confirms that is_execution_phase=True (B1-C) and strategy=="rules" /
      restructure keywords (B2-C) route to the legacy path even when
      USE_MODULAR_AGENTS=True.  _requires_legacy_bypass() unit tests included.

  TestLLMOptionsAlignment  (Step 7 — Decision BD-1)
      Confirms that SoftwareDeveloperAgent and ArchitectAgent pass
      temperature=0.15, top_p=0.9, num_predict=1024 to every chat_fn call.
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch, call

import pytest

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Stub heavy optional deps before any project import
sys.modules.setdefault("ollama",   MagicMock())
sys.modules.setdefault("chromadb", MagicMock())

import src.pipeline.developer_runner as _runner  # noqa: E402  (import after sys.path setup)
from src.pipeline.developer_runner import (       # noqa: E402
    _convert_validation_report_to_agent_response,
    _process_developer_message,
    _process_developer_message_v2,
    _requires_legacy_bypass,
    USE_MODULAR_AGENTS,
)
from src.agents.development_team.software_developer_agent import (  # noqa: E402
    SoftwareDeveloperAgent,
    _LLM_OPTIONS as _SDA_LLM_OPTIONS,
    _WORKFLOW_LLM_OPTIONS as _SDA_WORKFLOW_LLM_OPTIONS,
)
from src.agents.development_team.architect_agent import (            # noqa: E402
    ArchitectAgent,
    _LLM_OPTIONS as _ARCH_LLM_OPTIONS,
)
from src.agents.development_team.contracts import (  # noqa: E402
    TestResult,
    ValidationReport,
)
from src.core.schemas import AgentTask, AgentResponse, AgentRole, TaskStatus  # noqa: E402


# ---------------------------------------------------------------------------
# Shared factories
# ---------------------------------------------------------------------------

def _task(
    masked_input: str = "Implement feature X.",
    context: dict | None = None,
    session_id: str = "sess-s6",
) -> AgentTask:
    return AgentTask(
        masked_input=masked_input,
        role=AgentRole.DEVELOPMENT_TEAM,
        context=context or {},
        session_id=session_id,
    )


def _test_result(passed: bool = True) -> TestResult:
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
        ac_evidence="AC evidence",
    )


def _report(
    status: str = "passed",
    final_draft: str = "def main(): pass",
    redo_log: tuple = (),
) -> ValidationReport:
    tr = _test_result()
    return ValidationReport(
        final_draft    = final_draft,
        status         = status,
        redo_limit_hit = status == "redo_limit_hit",
        initial_result = tr,
        final_result   = tr,
        redo_log       = redo_log,
        confidence     = 0.9,
        ac_validated   = True,
    )


# ===========================================================================
# 1. Converter function — pure tests, no flag dependency
# ===========================================================================

class TestConverterFunction:

    def test_passed_maps_to_completed(self):
        r = _convert_validation_report_to_agent_response(_task(), _report(status="passed"))
        assert r.status == TaskStatus.COMPLETED

    def test_failed_maps_to_task_failed(self):
        r = _convert_validation_report_to_agent_response(_task(), _report(status="failed"))
        assert r.status == TaskStatus.FAILED

    def test_redo_limit_hit_maps_to_task_failed(self):
        r = _convert_validation_report_to_agent_response(_task(), _report(status="redo_limit_hit"))
        assert r.status == TaskStatus.FAILED

    def test_unknown_status_maps_to_task_failed(self):
        r = _convert_validation_report_to_agent_response(_task(), _report(status="unexpected"))
        assert r.status == TaskStatus.FAILED

    def test_final_draft_becomes_draft(self):
        r = _convert_validation_report_to_agent_response(_task(), _report(final_draft="OUTPUT_TEXT"))
        assert r.draft == "OUTPUT_TEXT"

    def test_empty_final_draft_becomes_fallback(self):
        # The fallback phrase itself matches BLINDSPOT_TRIGGERS, so a blindspot
        # block is prepended — exactly as in the old path's Stage 4 emission.
        # The phrase must be present somewhere in the draft.
        r = _convert_validation_report_to_agent_response(_task(), _report(final_draft=""))
        assert "Bunu hafızamda bulamadım." in r.draft

    def test_whitespace_only_draft_becomes_fallback(self):
        r = _convert_validation_report_to_agent_response(_task(), _report(final_draft="   "))
        assert "Bunu hafızamda bulamadım." in r.draft

    def test_redo_log_tuple_becomes_list(self):
        log = ({"attempt": 1}, {"attempt": 2})
        r = _convert_validation_report_to_agent_response(_task(), _report(redo_log=log))
        assert isinstance(r.redo_log, list)
        assert len(r.redo_log) == 2

    def test_empty_redo_log_tuple_becomes_empty_list(self):
        r = _convert_validation_report_to_agent_response(_task(), _report(redo_log=()))
        assert r.redo_log == []

    def test_agent_role_is_always_developer(self):
        r = _convert_validation_report_to_agent_response(_task(), _report())
        assert r.agent_role == AgentRole.DEVELOPER

    def test_artifact_type_is_text_plan(self):
        r = _convert_validation_report_to_agent_response(_task(), _report())
        assert r.artifact_type == "text_plan"

    def test_task_id_is_preserved(self):
        t = _task()
        r = _convert_validation_report_to_agent_response(t, _report())
        assert r.task_id == t.task_id

    def test_returns_agent_response(self):
        r = _convert_validation_report_to_agent_response(_task(), _report())
        assert isinstance(r, AgentResponse)

    def test_blindspot_decoration_applied_when_triggered(self):
        """A draft that matches BLINDSPOT_TRIGGERS should be prefixed."""
        # Inject a draft containing a known blindspot phrase so the regex fires.
        blindspot_phrase = "Bunu hafızamda bulamadım."
        r = _convert_validation_report_to_agent_response(
            _task(masked_input="query"),
            _report(final_draft=blindspot_phrase),
        )
        # The blindspot block is prepended; the original draft is still present.
        assert blindspot_phrase in r.draft

    def test_clean_draft_not_decorated(self):
        """A normal draft that does not match BLINDSPOT_TRIGGERS is unchanged."""
        normal_draft = "Here is the implementation plan."
        r = _convert_validation_report_to_agent_response(
            _task(),
            _report(final_draft=normal_draft),
        )
        assert r.draft == normal_draft


# ===========================================================================
# 2. Old path preserved when flag is OFF
# ===========================================================================

class TestOldPathPreservedWhenFlagOff:

    def test_old_orchestrator_called_when_flag_off(self, monkeypatch):
        """DevelopmentTeamOrchestrator.run() must be called; _ModularDTA.orchestrate() must not."""
        monkeypatch.setattr(_runner, "USE_MODULAR_AGENTS", False)

        mock_result = {"solution": "old path answer", "confidence": 0.8}
        mock_orch = MagicMock()
        mock_orch.run.return_value = mock_result

        with patch.object(_runner, "DevelopmentTeamOrchestrator", return_value=mock_orch):
            with patch.object(_runner, "run_redo_loop", return_value=("old path answer", False)):
                with patch.object(_runner, "VECTOR_MEM") as mock_vm:
                    mock_vm.retrieve.return_value = ("", True)
                    _process_developer_message(_task())

        mock_orch.run.assert_called_once()

    def test_modular_dta_not_called_when_flag_off(self, monkeypatch):
        monkeypatch.setattr(_runner, "USE_MODULAR_AGENTS", False)

        mock_result = {"solution": "old answer", "confidence": 0.8}
        mock_orch = MagicMock()
        mock_orch.run.return_value = mock_result
        mock_modular = MagicMock()

        with patch.object(_runner, "DevelopmentTeamOrchestrator", return_value=mock_orch):
            with patch.object(_runner, "_ModularDTA", mock_modular):
                with patch.object(_runner, "run_redo_loop", return_value=("answer", False)):
                    with patch.object(_runner, "VECTOR_MEM") as mock_vm:
                        mock_vm.retrieve.return_value = ("", True)
                        _process_developer_message(_task())

        mock_modular.assert_not_called()

    def test_v2_not_called_when_flag_off(self, monkeypatch):
        monkeypatch.setattr(_runner, "USE_MODULAR_AGENTS", False)

        mock_orch = MagicMock()
        mock_orch.run.return_value = {"solution": "answer", "confidence": 0.5}

        with patch.object(_runner, "DevelopmentTeamOrchestrator", return_value=mock_orch):
            with patch.object(_runner, "run_redo_loop", return_value=("answer", False)):
                with patch.object(_runner, "VECTOR_MEM") as mock_vm:
                    mock_vm.retrieve.return_value = ("", True)
                    with patch.object(_runner, "_process_developer_message_v2") as mock_v2:
                        _process_developer_message(_task())

        mock_v2.assert_not_called()

    def test_lifecycle_intent_still_works_when_flag_off(self, monkeypatch):
        """show_tasks lifecycle command returns before hitting the orchestrator."""
        monkeypatch.setattr(_runner, "USE_MODULAR_AGENTS", False)

        task = _task(masked_input="görevlerimi göster")
        with patch.object(_runner, "_SPRINT_STATE") as mock_ss:
            mock_ss.get_tasks_for_assignee.return_value = []
            result = _process_developer_message(task)

        assert result.status == TaskStatus.COMPLETED
        assert isinstance(result.draft, str)

    def test_flag_off_returns_agent_response(self, monkeypatch):
        monkeypatch.setattr(_runner, "USE_MODULAR_AGENTS", False)

        mock_orch = MagicMock()
        mock_orch.run.return_value = {"solution": "answer", "confidence": 0.7}

        with patch.object(_runner, "DevelopmentTeamOrchestrator", return_value=mock_orch):
            with patch.object(_runner, "run_redo_loop", return_value=("answer", False)):
                with patch.object(_runner, "VECTOR_MEM") as mock_vm:
                    mock_vm.retrieve.return_value = ("", True)
                    result = _process_developer_message(_task())

        assert isinstance(result, AgentResponse)


# ===========================================================================
# 3. New path active when flag is ON
# ===========================================================================

class TestNewPathWhenFlagOn:

    def _run_v2_with_stub(self, monkeypatch, task=None, report=None):
        """Helper: patch orchestrate() to return a stub report and call v2."""
        task   = task   or _task()
        report = report or _report()

        mock_inst = MagicMock()
        mock_inst.orchestrate.return_value = report

        monkeypatch.setattr(_runner, "USE_MODULAR_AGENTS", True)

        with patch.object(_runner, "_ModularDTA", return_value=mock_inst):
            with patch.object(_runner, "VECTOR_MEM") as mock_vm:
                mock_vm.retrieve.return_value = ("vec_ctx", False)
                result = _process_developer_message(task)

        return result, mock_inst

    def test_v2_called_when_flag_on(self, monkeypatch):
        monkeypatch.setattr(_runner, "USE_MODULAR_AGENTS", True)

        mock_inst = MagicMock()
        mock_inst.orchestrate.return_value = _report()

        with patch.object(_runner, "_ModularDTA", return_value=mock_inst):
            with patch.object(_runner, "VECTOR_MEM") as mock_vm:
                mock_vm.retrieve.return_value = ("", True)
                _process_developer_message(_task())

        mock_inst.orchestrate.assert_called_once()

    def test_old_orchestrator_not_called_when_flag_on(self, monkeypatch):
        monkeypatch.setattr(_runner, "USE_MODULAR_AGENTS", True)

        mock_inst = MagicMock()
        mock_inst.orchestrate.return_value = _report()
        mock_old = MagicMock()

        with patch.object(_runner, "_ModularDTA", return_value=mock_inst):
            with patch.object(_runner, "DevelopmentTeamOrchestrator", mock_old):
                with patch.object(_runner, "VECTOR_MEM") as mock_vm:
                    mock_vm.retrieve.return_value = ("", True)
                    _process_developer_message(_task())

        mock_old.assert_not_called()

    def test_returns_agent_response_when_flag_on(self, monkeypatch):
        result, _ = self._run_v2_with_stub(monkeypatch)
        assert isinstance(result, AgentResponse)

    def test_passed_report_becomes_completed(self, monkeypatch):
        result, _ = self._run_v2_with_stub(monkeypatch, report=_report(status="passed"))
        assert result.status == TaskStatus.COMPLETED

    def test_failed_report_becomes_failed(self, monkeypatch):
        result, _ = self._run_v2_with_stub(monkeypatch, report=_report(status="failed"))
        assert result.status == TaskStatus.FAILED

    def test_final_draft_forwarded(self, monkeypatch):
        result, _ = self._run_v2_with_stub(
            monkeypatch, report=_report(final_draft="MODULAR_OUTPUT")
        )
        assert result.draft == "MODULAR_OUTPUT"

    def test_lifecycle_intent_still_works_when_flag_on(self, monkeypatch):
        """Lifecycle commands bypass both paths."""
        monkeypatch.setattr(_runner, "USE_MODULAR_AGENTS", True)

        task = _task(masked_input="görevlerimi göster")
        with patch.object(_runner, "_SPRINT_STATE") as mock_ss:
            mock_ss.get_tasks_for_assignee.return_value = []
            result = _process_developer_message(task)

        assert result.status == TaskStatus.COMPLETED


# ===========================================================================
# 4. Infrastructure pass-through
# ===========================================================================

class TestInfrastructurePassThrough:

    def _capture_orchestrate_kwargs(self, monkeypatch, task, codebase="", sprint=""):
        """Returns the kwargs dict passed to orchestrate()."""
        captured: list[dict] = []

        def fake_orchestrate(t, **kwargs):
            captured.append(kwargs)
            return _report()

        mock_inst = MagicMock()
        mock_inst.orchestrate.side_effect = fake_orchestrate

        monkeypatch.setattr(_runner, "USE_MODULAR_AGENTS", True)

        with patch.object(_runner, "_ModularDTA", return_value=mock_inst):
            with patch.object(_runner, "_build_codebase_context", return_value=codebase):
                with patch.object(_runner, "_SPRINT_STATE") as mock_ss:
                    mock_ss.read_context_block.return_value = sprint
                    with patch.object(_runner, "VECTOR_MEM") as mock_vm:
                        mock_vm.retrieve.return_value = ("VEC", False)
                        _process_developer_message(task)

        assert len(captured) == 1
        return captured[0]

    def test_codebase_context_passed(self, monkeypatch):
        kw = self._capture_orchestrate_kwargs(monkeypatch, _task(), codebase="CB_CTX")
        assert kw["codebase_context"] == "CB_CTX"

    def test_sprint_context_passed(self, monkeypatch):
        kw = self._capture_orchestrate_kwargs(monkeypatch, _task(), sprint="SP_CTX")
        assert kw["sprint_context"] == "SP_CTX"

    def test_sprint_context_empty_in_workflow_mode(self, monkeypatch):
        task = _task(context={"workflow_step": "developer", "sm_output": "plan"})
        kw = self._capture_orchestrate_kwargs(monkeypatch, task, sprint="STALE")
        assert kw["sprint_context"] == ""

    def test_vector_context_passed(self, monkeypatch):
        captured: list[dict] = []

        def fake_orchestrate(t, **kwargs):
            captured.append(kwargs)
            return _report()

        mock_inst = MagicMock()
        mock_inst.orchestrate.side_effect = fake_orchestrate

        monkeypatch.setattr(_runner, "USE_MODULAR_AGENTS", True)

        with patch.object(_runner, "_ModularDTA", return_value=mock_inst):
            with patch.object(_runner, "VECTOR_MEM") as mock_vm:
                mock_vm.retrieve.return_value = ("MY_VEC", True)
                _process_developer_message(_task())

        assert captured[0]["vector_context"] == "MY_VEC"
        assert captured[0]["is_vector_empty"] is True

    def test_acceptance_criteria_from_task_context(self, monkeypatch):
        task = _task(context={"acceptance_criteria": ["AC1", "AC2"]})
        kw = self._capture_orchestrate_kwargs(monkeypatch, task)
        assert "AC1" in kw["acceptance_criteria"]
        assert "AC2" in kw["acceptance_criteria"]

    def test_agent_role_is_developer_not_development_team_agent(self, monkeypatch):
        """GATE_POLICY must use "DeveloperAgent", not "DevelopmentTeamAgent".
        AgentRole.DEVELOPER.value is used (not str()) because Python 3.11+
        returns "AgentRole.DEVELOPER" from str() on enum members."""
        kw = self._capture_orchestrate_kwargs(monkeypatch, _task())
        assert kw["agent_role"] == AgentRole.DEVELOPER.value
        assert kw["agent_role"] == "DeveloperAgent"
        assert kw["agent_role"] != "DevelopmentTeamAgent"

    def test_empty_acceptance_criteria_passed_as_empty_list(self, monkeypatch):
        kw = self._capture_orchestrate_kwargs(monkeypatch, _task())
        assert kw["acceptance_criteria"] == []


# ===========================================================================
# 5. Error handling
# ===========================================================================

class TestErrorHandling:

    def test_exception_from_orchestrate_returns_failed(self, monkeypatch):
        monkeypatch.setattr(_runner, "USE_MODULAR_AGENTS", True)

        mock_inst = MagicMock()
        mock_inst.orchestrate.side_effect = RuntimeError("LLM down")

        with patch.object(_runner, "_ModularDTA", return_value=mock_inst):
            with patch.object(_runner, "VECTOR_MEM") as mock_vm:
                mock_vm.retrieve.return_value = ("", True)
                result = _process_developer_message(_task())

        assert result.status == TaskStatus.FAILED

    def test_exception_from_orchestrate_returns_agent_response(self, monkeypatch):
        monkeypatch.setattr(_runner, "USE_MODULAR_AGENTS", True)

        mock_inst = MagicMock()
        mock_inst.orchestrate.side_effect = ValueError("bad state")

        with patch.object(_runner, "_ModularDTA", return_value=mock_inst):
            with patch.object(_runner, "VECTOR_MEM") as mock_vm:
                mock_vm.retrieve.return_value = ("", True)
                result = _process_developer_message(_task())

        assert isinstance(result, AgentResponse)

    def test_exception_response_has_developer_role(self, monkeypatch):
        monkeypatch.setattr(_runner, "USE_MODULAR_AGENTS", True)

        mock_inst = MagicMock()
        mock_inst.orchestrate.side_effect = Exception("crash")

        with patch.object(_runner, "_ModularDTA", return_value=mock_inst):
            with patch.object(_runner, "VECTOR_MEM") as mock_vm:
                mock_vm.retrieve.return_value = ("", True)
                result = _process_developer_message(_task())

        assert result.agent_role == AgentRole.DEVELOPER

    def test_exception_does_not_propagate(self, monkeypatch):
        monkeypatch.setattr(_runner, "USE_MODULAR_AGENTS", True)

        mock_inst = MagicMock()
        mock_inst.orchestrate.side_effect = Exception("crash")

        with patch.object(_runner, "_ModularDTA", return_value=mock_inst):
            with patch.object(_runner, "VECTOR_MEM") as mock_vm:
                mock_vm.retrieve.return_value = ("", True)
                # Must not raise
                _process_developer_message(_task())


# ===========================================================================
# 6. Flag default value contract
# ===========================================================================

class TestFlagDefaultValue:

    def test_flag_default_is_false(self):
        """USE_MODULAR_AGENTS defaults to True (modular agents are production-ready).
        Decision 6-D1 originally required False; default was promoted to True
        after all blocking issues were resolved."""
        import importlib
        import os as _os

        env_backup = _os.environ.pop("USE_MODULAR_AGENTS", None)
        try:
            import src.pipeline.developer_runner as _mod
            importlib.reload(_mod)
            assert _mod.USE_MODULAR_AGENTS is True, (
                "USE_MODULAR_AGENTS must default to True — modular agents are production-ready"
            )
        finally:
            if env_backup is not None:
                _os.environ["USE_MODULAR_AGENTS"] = env_backup

    def test_flag_true_when_env_set_to_1(self, monkeypatch):
        import importlib
        monkeypatch.setenv("USE_MODULAR_AGENTS", "1")
        import src.pipeline.developer_runner as _mod
        importlib.reload(_mod)
        assert _mod.USE_MODULAR_AGENTS is True

    def test_flag_true_when_env_set_to_true(self, monkeypatch):
        import importlib
        monkeypatch.setenv("USE_MODULAR_AGENTS", "true")
        import src.pipeline.developer_runner as _mod
        importlib.reload(_mod)
        assert _mod.USE_MODULAR_AGENTS is True

    def test_flag_stays_true_when_env_set_to_0(self, monkeypatch):
        # Single-mode merge: the USE_MODULAR_AGENTS toggle is retired. The env
        # var no longer disables the modular path — the flag is always True.
        import importlib
        monkeypatch.setenv("USE_MODULAR_AGENTS", "0")
        import src.pipeline.developer_runner as _mod
        importlib.reload(_mod)
        assert _mod.USE_MODULAR_AGENTS is True

    def test_flag_stays_true_when_env_set_to_false(self, monkeypatch):
        # Single-mode merge: env var is inert; modular path cannot be disabled.
        import importlib
        monkeypatch.setenv("USE_MODULAR_AGENTS", "false")
        import src.pipeline.developer_runner as _mod
        importlib.reload(_mod)
        assert _mod.USE_MODULAR_AGENTS is True


# ===========================================================================
# 7. Legacy bypass — Decisions B1-C and B2-C (Step 7)
# ===========================================================================

class TestRequiresLegacyBypass:
    """Unit tests for _requires_legacy_bypass() — pure function."""

    # ── B1-C: execution-phase ────────────────────────────────────────────────

    def test_execution_phase_true_returns_true(self):
        task = _task(context={"is_execution_phase": True})
        assert _requires_legacy_bypass(task) is True

    def test_execution_phase_false_returns_false(self):
        task = _task(context={"is_execution_phase": False})
        assert _requires_legacy_bypass(task) is False

    def test_execution_phase_absent_returns_false(self):
        task = _task()
        assert _requires_legacy_bypass(task) is False

    # ── B2-C: strategy=="rules" via metadata ─────────────────────────────────

    def test_metadata_strategy_rules_returns_true(self):
        task = AgentTask(
            masked_input="some query",
            metadata={"strategy": "rules"},
        )
        assert _requires_legacy_bypass(task) is True

    def test_metadata_strategy_direct_returns_false(self):
        task = AgentTask(
            masked_input="some query",
            metadata={"strategy": "direct"},
        )
        assert _requires_legacy_bypass(task) is False

    def test_metadata_strategy_auto_returns_false(self):
        task = AgentTask(
            masked_input="some query",
            metadata={"strategy": "auto"},
        )
        assert _requires_legacy_bypass(task) is False

    # ── B2-C: restructure keywords ───────────────────────────────────────────

    def test_restructure_keyword_rewrite_prompt(self):
        task = _task(masked_input="rewrite this prompt for me")
        assert _requires_legacy_bypass(task) is True

    def test_restructure_keyword_yeniden_yapilandir(self):
        task = _task(masked_input="bu promptu yeniden yapilandir")
        assert _requires_legacy_bypass(task) is True

    def test_restructure_keyword_execution_prompt(self):
        task = _task(masked_input="turn into execution prompt please")
        assert _requires_legacy_bypass(task) is True

    def test_restructure_keyword_zero_time(self):
        task = _task(masked_input="sifir zaman prompt uret")
        assert _requires_legacy_bypass(task) is True

    def test_normal_query_returns_false(self):
        task = _task(masked_input="Implement user authentication.")
        assert _requires_legacy_bypass(task) is False

    def test_workflow_query_returns_false(self):
        task = _task(
            masked_input="Sprint görevlerini planla",
            context={"workflow_step": "developer", "sm_output": "..."},
        )
        assert _requires_legacy_bypass(task) is False

    def test_debug_query_returns_false(self):
        task = _task(masked_input="Fix bug in pipeline.py stack trace")
        assert _requires_legacy_bypass(task) is False

    def test_both_b1_and_b2_returns_true(self):
        task = AgentTask(
            masked_input="restructure this prompt",
            context={"is_execution_phase": True},
            metadata={"strategy": "rules"},
        )
        assert _requires_legacy_bypass(task) is True


class TestLegacyBypassRouting:
    """Integration-level routing tests using monkeypatching."""

    def _run_with_legacy_check(self, monkeypatch, task, mock_orch):
        monkeypatch.setattr(_runner, "USE_MODULAR_AGENTS", True)
        mock_orch.run.return_value = {"solution": "legacy answer", "confidence": 0.8}
        with patch.object(_runner, "DevelopmentTeamOrchestrator", return_value=mock_orch):
            with patch.object(_runner, "run_redo_loop", return_value=("legacy answer", False)):
                with patch.object(_runner, "VECTOR_MEM") as mock_vm:
                    mock_vm.retrieve.return_value = ("", True)
                    return _process_developer_message(task)

    def test_execution_phase_routes_to_legacy_when_flag_on(self, monkeypatch):
        """B1-C: is_execution_phase=True must use legacy path even with flag ON."""
        task = _task(context={"is_execution_phase": True})
        mock_orch = MagicMock()
        result = self._run_with_legacy_check(monkeypatch, task, mock_orch)
        mock_orch.run.assert_called_once()
        assert isinstance(result, AgentResponse)

    def test_execution_phase_modular_dta_not_called(self, monkeypatch):
        """B1-C: _ModularDTA.orchestrate() must NOT be called for execution-phase."""
        task = _task(context={"is_execution_phase": True})
        mock_orch = MagicMock()
        mock_orch.run.return_value = {"solution": "exec answer", "confidence": 0.8}
        mock_modular = MagicMock()
        monkeypatch.setattr(_runner, "USE_MODULAR_AGENTS", True)
        with patch.object(_runner, "DevelopmentTeamOrchestrator", return_value=mock_orch):
            with patch.object(_runner, "_ModularDTA", mock_modular):
                with patch.object(_runner, "run_redo_loop", return_value=("answer", False)):
                    with patch.object(_runner, "VECTOR_MEM") as mock_vm:
                        mock_vm.retrieve.return_value = ("", True)
                        _process_developer_message(task)
        mock_modular.assert_not_called()

    def test_rules_strategy_metadata_routes_to_legacy(self, monkeypatch):
        """B2-C: strategy='rules' in metadata must use legacy path."""
        task = AgentTask(masked_input="some query", metadata={"strategy": "rules"})
        mock_orch = MagicMock()
        result = self._run_with_legacy_check(monkeypatch, task, mock_orch)
        mock_orch.run.assert_called_once()
        assert isinstance(result, AgentResponse)

    def test_rules_keyword_routes_to_legacy(self, monkeypatch):
        """B2-C: restructure keyword in query must use legacy path."""
        task = _task(masked_input="rewrite this prompt for the developer agent")
        mock_orch = MagicMock()
        result = self._run_with_legacy_check(monkeypatch, task, mock_orch)
        mock_orch.run.assert_called_once()

    def test_normal_query_still_routes_to_modular(self, monkeypatch):
        """Normal query with flag ON must still use the modular path."""
        monkeypatch.setattr(_runner, "USE_MODULAR_AGENTS", True)

        mock_inst = MagicMock()
        mock_inst.orchestrate.return_value = _report()

        with patch.object(_runner, "_ModularDTA", return_value=mock_inst):
            with patch.object(_runner, "VECTOR_MEM") as mock_vm:
                mock_vm.retrieve.return_value = ("", True)
                _process_developer_message(_task())

        mock_inst.orchestrate.assert_called_once()

    def test_execution_phase_false_still_routes_to_modular(self, monkeypatch):
        """is_execution_phase=False must NOT bypass — modular path runs."""
        monkeypatch.setattr(_runner, "USE_MODULAR_AGENTS", True)
        task = _task(context={"is_execution_phase": False})

        mock_inst = MagicMock()
        mock_inst.orchestrate.return_value = _report()

        with patch.object(_runner, "_ModularDTA", return_value=mock_inst):
            with patch.object(_runner, "VECTOR_MEM") as mock_vm:
                mock_vm.retrieve.return_value = ("", True)
                _process_developer_message(task)

        mock_inst.orchestrate.assert_called_once()


# ===========================================================================
# 8. LLM options alignment — Decision BD-1 (Step 7)
# ===========================================================================

class TestLLMOptionsConstant:
    """Verify _LLM_OPTIONS has the correct values in both agents."""

    def test_sda_options_temperature(self):
        assert _SDA_LLM_OPTIONS["temperature"] == 0.15

    def test_sda_options_top_p(self):
        assert _SDA_LLM_OPTIONS["top_p"] == 0.9

    def test_sda_options_num_predict(self):
        assert _SDA_LLM_OPTIONS["num_predict"] == 1024

    def test_arch_options_temperature(self):
        assert _ARCH_LLM_OPTIONS["temperature"] == 0.15

    def test_arch_options_top_p(self):
        assert _ARCH_LLM_OPTIONS["top_p"] == 0.9

    def test_arch_options_num_predict(self):
        assert _ARCH_LLM_OPTIONS["num_predict"] == 1024

    def test_sda_and_arch_options_identical(self):
        assert _SDA_LLM_OPTIONS == _ARCH_LLM_OPTIONS


class TestSDALLMOptionsPassedToChat:
    """Verify SoftwareDeveloperAgent passes _LLM_OPTIONS to every chat_fn call."""

    def _make_sda(self):
        calls: list[dict] = []

        def recording_chat_fn(model, messages, **kwargs):
            calls.append({"model": model, "messages": messages, "kwargs": kwargs})
            return {"message": {"content": "test response content here"}}

        sda = SoftwareDeveloperAgent(chat_fn=recording_chat_fn)
        return sda, calls

    def _make_ba(self, workflow_context="", is_workflow=False):
        from src.agents.development_team.contracts import BArtifact
        return BArtifact(
            source_request     = "test request",
            business_need      = "test need",
            goal_snapshot      = "test goal",
            requirements       = ("req1",),
            scope_boundary     = (),
            workflow_context   = workflow_context,
            constraints        = "",
            task_type          = "other",
            language           = "en",
            strategy_hint      = "direct",
            target_role        = "Developer Agent",
            is_execution_phase = False,
            missing_files      = (),
        )

    def _make_td(self):
        from src.agents.development_team.contracts import TechnicalDesign
        return TechnicalDesign(strategy="direct")

    def _make_task(self, workflow_step=""):
        return AgentTask(
            masked_input="test request",
            context={"workflow_step": workflow_step},
        )

    def test_workflow_draft_passes_options(self):
        sda, calls = self._make_sda()
        ba = self._make_ba(workflow_context="=== SCRUM MASTER SPRINT PLANI ===\nplan\n=== END SPRINT PLANI ===")
        task = self._make_task(workflow_step="developer")
        sda.implement(task, ba, self._make_td(), workflow_context=ba.workflow_context)
        assert len(calls) == 1
        # Workflow code-gen uses a larger token budget than the direct/debug paths
        # so the mandatory code blocks are not truncated.
        assert calls[0]["kwargs"].get("options") == _SDA_WORKFLOW_LLM_OPTIONS
        assert calls[0]["kwargs"]["options"]["num_predict"] == 4096

    def test_direct_prose_draft_passes_options(self):
        sda, calls = self._make_sda()
        ba = self._make_ba()
        task = self._make_task()
        sda.implement(task, ba, self._make_td(), codebase_context="")
        assert len(calls) == 1
        assert calls[0]["kwargs"].get("options") == _SDA_LLM_OPTIONS

    def test_debug_draft_passes_options(self):
        sda, calls = self._make_sda()
        ba = self._make_ba()
        task = self._make_task()
        # "fix" keyword + codebase_context triggers the debug JSON path
        import dataclasses
        ba_debug = dataclasses.replace(ba, source_request="fix the bug in pipeline.py")
        sda.implement(
            task, ba_debug, self._make_td(),
            codebase_context="=== CODEBASE CONTEXT ===\nsrc/pipeline/pipeline.py\n...",
        )
        assert len(calls) == 1
        assert calls[0]["kwargs"].get("options") == _SDA_LLM_OPTIONS

    def test_options_temperature_value(self):
        sda, calls = self._make_sda()
        sda.implement(self._make_task(), self._make_ba(), self._make_td())
        assert calls[0]["kwargs"]["options"]["temperature"] == 0.15

    def test_options_top_p_value(self):
        sda, calls = self._make_sda()
        sda.implement(self._make_task(), self._make_ba(), self._make_td())
        assert calls[0]["kwargs"]["options"]["top_p"] == 0.9

    def test_options_num_predict_value(self):
        sda, calls = self._make_sda()
        sda.implement(self._make_task(), self._make_ba(), self._make_td())
        assert calls[0]["kwargs"]["options"]["num_predict"] == 1024


class TestArchitectLLMOptionsPassedToChat:
    """Verify ArchitectAgent passes _LLM_OPTIONS to _generate_design_sections."""

    def test_design_sections_call_passes_options(self):
        """When ArchitectAgent makes an LLM design call, options must be passed."""
        from src.agents.development_team.contracts import BArtifact

        calls: list[dict] = []

        def recording_chat_fn(model, messages, **kwargs):
            calls.append({"kwargs": kwargs})
            return {"message": {"content": "## Component Design\ntest"}}

        agent = ArchitectAgent(chat_fn=recording_chat_fn)

        # Call _generate_design_sections directly
        agent._generate_design_sections(
            requirements         = ("req1",),
            acceptance_criteria  = [],
            workflow_context     = "",
            goal_snapshot        = "test goal",
            scope_boundary       = (),
            ontology_constraints = [],
            task_type            = "other",
            language             = "en",
        )

        assert len(calls) == 1
        assert calls[0]["kwargs"].get("options") == _ARCH_LLM_OPTIONS

    def test_design_sections_temperature(self):
        calls: list[dict] = []

        def recording_chat_fn(model, messages, **kwargs):
            calls.append(kwargs)
            return {"message": {"content": "## Component Design\ntest"}}

        agent = ArchitectAgent(chat_fn=recording_chat_fn)
        agent._generate_design_sections(
            requirements=(), acceptance_criteria=[],
            workflow_context="", goal_snapshot="g",
            scope_boundary=(), ontology_constraints=[],
            task_type="other", language="en",
        )
        assert calls[0]["options"]["temperature"] == 0.15


# ===========================================================================
# chat() response normalisation — production bug regression
#
# The provider backends (Anthropic/OpenAI/Gemini/Ollama) return a
# _SimpleResponse object exposing .message.content, NOT a dict.  Every modular
# sub-agent parses the response with resp.get("message"), so chat() must
# normalise the object to {"message": {"content": ...}} or every LLM call
# raises "'_SimpleResponse' object has no attribute 'get'" and silently falls
# back — the production cause of empty/blocked sprints.
# ===========================================================================

class TestChatResponseNormalisation:

    class _SimpleResponse:
        def __init__(self, content: str) -> None:
            self.message = type("Msg", (), {"content": content})()

    def test_object_response_normalised_to_dict(self, monkeypatch):
        monkeypatch.setattr(
            _runner, "_get_llm",
            lambda: (lambda model, messages, **kw: self._SimpleResponse("hello world")),
        )
        result = _runner.chat("m", [{"role": "user", "content": "hi"}])
        assert isinstance(result, dict)
        assert result["message"]["content"] == "hello world"
        # The dict must be consumable by the sub-agents' .get() parsing.
        assert (result or {}).get("message", {}).get("content") == "hello world"

    def test_dict_response_passed_through(self, monkeypatch):
        payload = {"message": {"content": "already a dict"}}
        monkeypatch.setattr(
            _runner, "_get_llm",
            lambda: (lambda model, messages, **kw: payload),
        )
        assert _runner.chat("m", [{"role": "user", "content": "hi"}]) == payload
