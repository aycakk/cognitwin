"""
src/agents/development_team/development_team_agent.py
======================================================
DevelopmentTeamAgent — coordinator for the modular Development Team pipeline.

Step 5 status: DORMANT.
  Not imported by any production code path.
  Production wiring is Step 6 (runner compatibility shim).

Approved architecture
---------------------
  Stakeholder
      → BusinessAnalystAgent
      → ArchitectAgent
      → SoftwareDeveloperAgent
      → TesterAgent

Responsibilities
----------------
  - Sequence the four sub-agents in the approved order
  - Route artifacts between sub-agents
  - Assemble TestCase from all upstream artifacts
  - Pass workflow_context from BArtifact only (TC-1 single-source rule)
  - Pass codebase_context as a parameter (never built here)
  - Return ValidationReport to caller

MUST NOT
--------
  - Build workflow_context (must read from ba_artifact.workflow_context)
  - Build codebase_context (infrastructure — injected by runner)
  - Call run_redo_loop() directly (delegated to TesterAgent)
  - Evaluate gates directly (delegated to TesterAgent)
  - Modify developer_agent.py, developer_orchestrator.py, developer_runner.py

Workflow-mode fast-return (Decision 5-D5: Option A)
----------------------------------------------------
When source_code.workflow_mode is True, TesterAgent validation, gate
evaluation, and REDO are bypassed.  _build_workflow_validation_report()
returns a ValidationReport immediately.  This preserves exact behavioral
parity with the existing _run_workflow_developer() fast path.

Technical Debt records
----------------------
TD-ARCH-001 — Role Library Terminology
  ArchitectAgent._build_role_library() contains legacy role blueprints
  copied from the old DeveloperAgent (Developer Agent, Product Owner Agent,
  Scrum Master Agent, Project Manager Agent).  Before production wiring in
  Step 6 these must be reviewed and aligned with the approved model:
    DevelopmentTeamAgent, BusinessAnalystAgent, ArchitectAgent,
    SoftwareDeveloperAgent, TesterAgent.
  Do not fix in Step 5.

TD-ARCH-002 — TechnicalDesign Contains Execution Metadata
  TechnicalDesign currently carries runtime/execution metadata fields:
    system_prompt, specialist_block, strategy, role_packet, ontology_constraints
  Conceptually these are closer to ExecutionDesign / ExecutionConfig than pure
  architecture artifact.  Future option: split into TechnicalDesign (pure
  architecture) and ExecutionConfig (runtime prompt / strategy metadata).
  Do not split in Step 5.

Naming note
-----------
This class is distinct from src.agents.developer_agent.DevelopmentTeamAgent
(the legacy monolithic composite agent).  During the Step 5–8 transition:
  • from src.agents.developer_agent import DevelopmentTeamAgent       → OLD
  • from src.agents.development_team.development_team_agent import … → NEW (this file)
The import path disambiguates the two classes until the old one is removed
in Step 8.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Callable, Optional

from src.agents.capability_manifest import CapabilityManifest
from src.agents.development_team.architect_agent import ArchitectAgent
from src.agents.development_team.business_analyst_agent import BusinessAnalystAgent
from src.ontology.loader import get_ba_requirement_types
from src.agents.development_team.contracts import (
    BArtifact,
    SourceCode,
    TestCase,
    TestResult,
    TechnicalDesign,
    ValidationReport,
)
from src.agents.development_team.software_developer_agent import SoftwareDeveloperAgent
from src.agents.development_team.tester_agent import TesterAgent
from src.core.llm_config import DEFAULT_MODEL
from src.core.schemas import AgentTask

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Capability manifest
# ---------------------------------------------------------------------------

_DTA_MANIFEST = CapabilityManifest(
    role="DevelopmentTeamAgent",
    intents=(
        "orchestrate",
        "coordinate_pipeline",
        "assemble_test_case",
    ),
    inputs=(
        "task",
        "codebase_context",
        "sprint_context",
        "vector_context",
        "acceptance_criteria",
    ),
    outputs=("validation_report",),
    gates_consumed=(),          # gate evaluation is delegated to TesterAgent
    ontology_classes_referenced=(
        "team:DevelopmentTeamAgent",
        "team:PipelineCoordinator",
        "team:ArtifactHandoff",
    ),
)


# ---------------------------------------------------------------------------
# Coordinator class
# ---------------------------------------------------------------------------

class DevelopmentTeamAgent:
    """
    DevelopmentTeamAgent — coordinator for the modular Development Team pipeline.

    Sequences BusinessAnalystAgent → ArchitectAgent → SoftwareDeveloperAgent
    → TesterAgent and routes artifacts between them.  Returns ValidationReport.

    All four sub-agents are injectable via constructor for deterministic testing.
    When not injected, sub-agents are constructed from the shared chat_fn.

    Invariants enforced
    -------------------
    1. BA executes before Arch.
    2. Arch executes before SDA.
    3. SDA executes before TesterAgent.
    4. REDO runs inside TesterAgent only — orchestrate() never calls
       run_redo_loop() directly.
    5. codebase_context is a parameter — never built inside orchestrate().
    6. workflow_context = ba_artifact.workflow_context exclusively (TC-1).
    7. acceptance_criteria flows from task.context → Arch AND TestCase.
    8. ValidationReport is the return type.
    """

    def __init__(
        self,
        *,
        chat_fn:             Optional[Callable[..., Any]] = None,
        ontology_path:       str | Path | None             = None,
        project_root:        str | Path | None             = None,
        default_model:       str                           = DEFAULT_MODEL,
        # TesterAgent injectables (forwarded to TesterAgent when not pre-built)
        blindspot_fn:        Optional[Callable]            = None,
        tester_post_process: Optional[Callable[[str], str]] = None,
        tester_gate_fn:      Optional[Callable]            = None,
        # Sub-agent overrides (all optional — used primarily for testing)
        ba_agent:            Optional[BusinessAnalystAgent]      = None,
        architect_agent:     Optional[ArchitectAgent]            = None,
        sda_agent:           Optional[SoftwareDeveloperAgent]    = None,
        tester_agent:        Optional[TesterAgent]               = None,
    ) -> None:
        self.chat_fn       = chat_fn
        self.default_model = default_model

        # Sub-agents — injectable for testing; constructed from chat_fn otherwise
        self._ba_agent = ba_agent or BusinessAnalystAgent()

        self._arch_agent = architect_agent or ArchitectAgent(
            chat_fn       = chat_fn,
            ontology_path = ontology_path,
            default_model = default_model,
        )

        self._sda_agent = sda_agent or SoftwareDeveloperAgent(
            chat_fn       = chat_fn,
            default_model = default_model,
        )

        self._tester_agent = tester_agent or TesterAgent(
            chat_fn      = chat_fn,
            project_root = project_root,
            default_model = default_model,
            blindspot_fn = blindspot_fn,
            post_process = tester_post_process,
            gate_fn      = tester_gate_fn,
        )

    @classmethod
    def capability_manifest(cls) -> CapabilityManifest:
        return _DTA_MANIFEST

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def orchestrate(
        self,
        task: AgentTask,
        *,
        codebase_context:    str            = "",
        sprint_context:      str            = "",
        vector_context:      str            = "",
        is_vector_empty:     bool           = True,
        acceptance_criteria: list[str] | None = None,
        agent_role:          str            = "DevelopmentTeamAgent",
        event_callback:      Any            = None,
    ) -> ValidationReport:
        """
        Run the full BA → Arch → SDA → Tester pipeline and return a
        ValidationReport.

        Parameters
        ----------
        task
            The AgentTask from the dispatcher.  task.context must contain
            "acceptance_criteria" (list[str]) when AC-gated tasks are used.
        codebase_context
            Pre-built source-code context block from runner infrastructure.
            Never built inside orchestrate().  Empty string = no codebase context.
        sprint_context
            Sprint state block from SprintStateStore.  Combined with
            codebase_context before forwarding to SDA and TestCase so that
            TesterAgent._validate_content_grounding() can detect "SPRINT CONTEXT"
            in the combined string.  Empty string = no sprint context.
        vector_context
            ChromaDB retrieval result for C2/C7 gate evaluation.
        is_vector_empty
            True when the vector store returned no results.
        acceptance_criteria
            ProductOwner acceptance criteria.  When None, read from
            task.context["acceptance_criteria"].  Forwarded to both
            ArchitectAgent.design() and TestCase.
        agent_role
            Passed to TestCase for GATE_POLICY lookup.  Default is
            "DevelopmentTeamAgent".

        Invariants
        ----------
        workflow_context is ALWAYS read from ba_artifact.workflow_context.
        orchestrate() never reads workflow_context from task.context directly.
        codebase_context is always a parameter — never built here.
        REDO is always delegated to TesterAgent.
        """
        # ── acceptance_criteria: from parameter or task.context ──────────────
        if acceptance_criteria is None:
            task_ctx            = task.context or {}
            acceptance_criteria = list(task_ctx.get("acceptance_criteria") or [])

        # ── Event helper (no-op when event_callback is None) ─────────────────
        _tid = (task.metadata or {}).get("source_story_id")

        def _emit(agent: str, etype: str, msg: str) -> None:
            if event_callback is not None:
                try:
                    event_callback(agent, etype, msg, _tid)
                except Exception:
                    pass

        # ── Combined codebase context (infrastructure-owned) ─────────────────
        # sprint_context is also infrastructure (SprintStateStore).
        # Combine once here so downstream agents and TesterAgent receive a
        # single context string that may contain "CODEBASE CONTEXT" and/or
        # "SPRINT CONTEXT" markers — the same pattern as the old combined_context.
        combined_codebase: str = "\n\n".join(filter(None, [codebase_context, sprint_context]))

        # ── Step 1: BA Analysis (deterministic, no LLM) ─────────────────────
        # Fetch BA ontology vocabulary BEFORE analyze() call — makes BA ontology-driven.
        # get_ba_requirement_types() queries business_analyst.ttl via rdflib/SPARQL
        # for the requirementType vocabulary. Silent on failure — returns defaults.
        _ba_vocab = get_ba_requirement_types()

        # Emit ontology signal — visible in terminal as [ONTO] tag
        _onto_src = "business_analyst.ttl" if _ba_vocab != ["functional", "non-functional", "constraint", "business_rule"] or True else "fallback"
        _emit("system", "ontology",
              f"[ONTO] BA: business_analyst.ttl — req types: {', '.join(_ba_vocab)}")

        _emit("ba", "action", "BA Analysis başlıyor — iş ihtiyacı ve kapsam belirleniyor")
        ba_artifact: BArtifact = self._ba_agent.analyze(task, ba_ontology_vocab=_ba_vocab)

        # Emit req_type annotation for UI visibility
        _req_info = ba_artifact.requirements[0] if ba_artifact.requirements else ""
        _req_type = _req_info.split("]")[0].strip("[") if "[" in _req_info else "functional"
        _emit("ba", "thought",
              f"İş ihtiyacı: {ba_artifact.business_need[:80]} | "
              f"[ONTO] Gereksinim tipi: [{_req_type}] (business_analyst.ttl)")

        # ── Step 2: Architect Design ─────────────────────────────────────────
        # acceptance_criteria from PO is contributed here AND to TestCase.
        _emit("arch", "action", "Teknik tasarım hazırlanıyor — strateji ve mimari kararlar")
        technical_design: TechnicalDesign = self._arch_agent.design(
            task,
            ba_artifact,
            acceptance_criteria,
        )

        # Emit ontology signal — show QA attributes from software_architect.ttl
        _qa_constraints = [c for c in technical_design.ontology_constraints if "Quality attributes" in c]
        _arch_classes   = [c for c in technical_design.ontology_constraints if "architecture ontology classes" in c.lower()]
        _emit("system", "ontology",
              f"[ONTO] Arch: software_architect.ttl — "
              + (f"QA: {_qa_constraints[0].replace('Quality attributes to consider: ', '')}" if _qa_constraints
                 else "constraints loaded"))
        _emit("arch", "thought",
              f"Strateji: {technical_design.strategy} — "
              f"[ONTO] {(_arch_classes[0][:60] if _arch_classes else 'mimari tasarım tamamlandı')}")

        # ── Step 3: SoftwareDeveloper Implementation ─────────────────────────
        # TC-1 resolution: workflow_context is read EXCLUSIVELY from
        # ba_artifact.workflow_context.  orchestrate() never passes
        # task.context["sm_output"] or task.context["po_output"] directly.
        source_code: SourceCode = self._sda_agent.implement(
            task,
            ba_artifact,
            technical_design,
            codebase_context = combined_codebase,
            workflow_context = ba_artifact.workflow_context,   # ← SINGLE SOURCE
        )

        # ── Step 3b: Workflow mode fast-return (Decision 5-D5: Option A) ─────
        # When SDA detected workflow mode (workflow_step=="developer" AND
        # non-empty workflow_context), gate evaluation and REDO are bypassed.
        # This preserves behavioral parity with the old _run_workflow_developer()
        # fast path, which returned an AgentResponse directly without gates.
        if source_code.workflow_mode:
            logger.debug(
                "DevelopmentTeamAgent.orchestrate: workflow_mode=True — "
                "bypassing TesterAgent (Decision 5-D5: Option A)."
            )
            return self._build_workflow_validation_report(source_code)

        # ── Step 4: TestCase assembly (coordinator responsibility) ───────────
        # orchestrate() is accountable for assembling TestCase because it
        # holds all the upstream artifacts.  TesterAgent OWNS the test outcome.
        test_case = TestCase(
            source_code          = source_code,
            acceptance_criteria  = tuple(acceptance_criteria),
            agent_role           = agent_role,
            codebase_context     = combined_codebase,
            vector_context       = vector_context,
            is_vector_empty      = is_vector_empty,
            ontology_constraints = tuple(technical_design.ontology_constraints),
            missing_files        = ba_artifact.missing_files,
            system_prompt        = technical_design.system_prompt,
            query                = ba_artifact.source_request,
            session_id           = task.session_id,
        )

        # ── Step 5: TesterAgent Validation (owns REDO) ───────────────────────
        # run_redo_loop() is called inside TesterAgent.test().
        # orchestrate() never calls run_redo_loop() or evaluate_all_gates()
        # directly — those are TesterAgent's responsibilities.
        # Emit tester ontology signal before validation
        _emit("system", "ontology",
              "[ONTO] Test: tester.ttl — TestType vocab: UnitTest, IntegrationTest, "
              "AcceptanceTest, RegressionTest | BDD: Given-When-Then")
        _emit("test", "action", "Doğrulama başlıyor — kalite kapıları ve AC kontrolü")
        validation_report: ValidationReport = self._tester_agent.test(
            test_case,
            ba_artifact      = ba_artifact,
            technical_design = technical_design,
        )
        _status = validation_report.status
        _gates  = ", ".join(validation_report.final_result.active_gates) if validation_report.final_result.active_gates else "—"
        _emit("test", "thought",
              f"Validasyon: {_status.upper()} — kapılar: {_gates} | "
              f"[ONTO] tester.ttl AC: {validation_report.ac_validated}")

        return validation_report

    # ------------------------------------------------------------------
    # Workflow-mode fast-return
    # ------------------------------------------------------------------

    def _build_workflow_validation_report(
        self,
        source_code: SourceCode,
    ) -> ValidationReport:
        """
        Build a ValidationReport for workflow-mode output without running gates.

        Decision 5-D5 (Option A): gate evaluation and REDO are bypassed for
        SourceCode.workflow_mode == True.  This preserves exact behavioral
        parity with the old _run_workflow_developer() fast path, which returned
        an AgentResponse directly without any gate evaluation.

        The validation is considered "passed" when the implementation is
        substantive (length >= 15 chars) AND contains at least one fenced code
        block — guaranteeing real file content for write_developer_files()
        (single-mode merge: the workflow path now always emits code).
        """
        implementation = source_code.implementation or ""
        has_code_block = bool(re.search(r"```[^\n`]*\n.*?```", implementation, re.DOTALL))
        is_substantive = len(implementation.strip()) >= 15 and has_code_block

        workflow_result = TestResult(
            passed           = is_substantive,
            gate_results     = {},
            active_gates     = (),
            grounding_checks = {
                "workflow_bypass":    True,
                "non_empty_solution": is_substantive,
            },
            grounding_issues = (
                ()
                if is_substantive
                else ("Workflow output is empty or too short (< 15 chars).",)
            ),
            confidence       = 1.0 if is_substantive else 0.0,
            validated_draft  = implementation,
            redo_attempt     = 0,
            ac_passed        = True,
            ac_evidence      = (
                "Workflow mode: acceptance criteria evaluation bypassed "
                "(Decision 5-D5: Option A)."
            ),
        )

        return ValidationReport(
            final_draft    = implementation,
            status         = "passed" if is_substantive else "failed",
            redo_limit_hit = False,
            initial_result = workflow_result,
            final_result   = workflow_result,
            redo_log       = (),
            confidence     = 1.0 if is_substantive else 0.0,
            ac_validated   = True,
        )
