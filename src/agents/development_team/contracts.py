"""
src/agents/development_team/contracts.py
=========================================
Inter-agent data contracts for the Development Team pipeline.

BArtifact            — output of BusinessAnalystAgent.analyze()
TechnicalDesign      — output of ArchitectAgent.design()           [Step 2 stub]
ArchitectureDecision — one ADR entry inside TechnicalDesign        [Step 2 stub]
SourceCode           — output of SoftwareDeveloperAgent.implement()[Step 3 stub]
TestCase             — test specification produced by TesterAgent   [Step 4 stub]
TestResult           — single-pass validation result                [Step 4 stub]
ValidationReport     — final aggregate validation artifact          [Step 4 stub]

Ontology traceability chain
---------------------------
BArtifact.requirements
    → TechnicalDesign
        → SourceCode
            → TestCase → TestResult → ValidationReport

These dataclasses are the typed handoff objects that flow between sub-agents
inside DevelopmentTeamAgent.orchestrate().  No agent should pass bare dicts
across its public boundary once wiring is complete (Step 5+).

Technical Debt records
----------------------
TD-BA-001  BArtifact.requirements is a placeholder in Step 1.
           See the inline comment on that field for the full record.
"""

from __future__ import annotations

from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# RoleBlueprint  (promoted from developer_agent.py:48 — Step 2)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RoleBlueprint:
    """
    Typed contract for a role's design packet.
    Promoted from DevelopmentTeamAgent to contracts.py so ArchitectAgent can
    import it without depending on developer_agent.py.

    The original definition in developer_agent.py:48 remains until Step 5
    (orchestrator wiring), after which the local copy will be removed.
    """
    role_name:            str
    purpose:              str
    responsibilities:     list[str]
    concepts:             list[str]
    outputs:              list[str]
    competency_questions: list[str]
    validation_rules:     list[str]


# ---------------------------------------------------------------------------
# BArtifact
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BArtifact:
    """
    Output of BusinessAnalystAgent.analyze().
    Immutable — produced once per pipeline invocation, passed downstream read-only.

    Field notes
    -----------
    source_request
        The original task.masked_input preserved verbatim.  Downstream agents
        use this field instead of reconstructing the request from goal_snapshot
        or business_need.

    requirements
        TD-BA-001 — placeholder value in Step 1.  See the inline technical debt
        record below for details.  Do NOT treat this field as semantically
        reliable until NLU extraction is implemented.
    """

    # ── Core request ────────────────────────────────────────────────────────
    source_request:     str              # task.masked_input verbatim
    business_need:      str              # task understanding: "why" this request exists
    goal_snapshot:      str              # first meaningful line, max 180 chars

    # ── TD-BA-001: requirements placeholder ─────────────────────────────────
    # TECHNICAL DEBT
    # ID       : TD-BA-001
    # Owner    : BusinessAnalystAgent
    # Filed    : Step 1 implementation
    # Field    : BArtifact.requirements
    # Problem  : In Step 1 this is set to (goal_snapshot,) — a one-item tuple
    #            that is structurally valid but semantically hollow.  It exists
    #            so that downstream code can iterate over requirements without
    #            branching on None.
    # Fix      : Replace the placeholder assignment in
    #            BusinessAnalystAgent.analyze() with NLU-based extraction that
    #            identifies discrete, testable requirements from business_need.
    #            The extraction must remain LLM-free (pattern/rule-based).
    # Risk     : Downstream agents that interpret this as meaningful system
    #            requirements will receive misleading data until fixed.
    # ────────────────────────────────────────────────────────────────────────
    requirements:       tuple[str, ...]

    # ── Scope and context ───────────────────────────────────────────────────
    scope_boundary:     tuple[str, ...]  # explicitly deferred items from SM/PO outputs
    workflow_context:   str              # PO stories + SM plan assembled verbatim
    constraints:        str              # explicit constraints from the prompt

    # ── Classification ──────────────────────────────────────────────────────
    task_type:          str              # "ontology" | "other"
    language:           str              # "en" | "tr"
    strategy_hint:      str              # "direct" | "rules"  (Arch resolves final)
    target_role:        str              # "Developer Agent" | "Scrum Master Agent" | …
    is_execution_phase: bool

    # ── File gate ───────────────────────────────────────────────────────────
    missing_files:      tuple[str, ...]  # required files absent from uploaded_files


# ---------------------------------------------------------------------------
# ArchitectureDecision  (Step 2 stub)
# ---------------------------------------------------------------------------

@dataclass
class ArchitectureDecision:
    """
    A single ADR entry produced by ArchitectAgent.
    """
    title:        str = ""   # short ADR name, max 80 chars
    decision:     str = ""
    context:      str = ""
    consequences: str = ""
    alternatives: str = ""


# ---------------------------------------------------------------------------
# TechnicalDesign  (Step 2 stub)
# ---------------------------------------------------------------------------

@dataclass
class TechnicalDesign:
    """
    Output of ArchitectAgent.design().
    Step 2 stub — all fields empty.  Populated when ArchitectAgent is extracted.

    Design sections (LLM-produced; may be empty for non-design tasks)
    -----------------------------------------------------------------
    component_design, api_design, database_design, integration_design

    Execution metadata (deterministic; always populated after Step 2)
    -----------------------------------------------------------------
    system_prompt, specialist_block, strategy, role_packet, ontology_constraints
    """
    # Real design artifact sections
    component_design:       str                        = ""
    api_design:             str                        = ""
    database_design:        str                        = ""
    integration_design:     str                        = ""
    technical_constraints:  list[str]                  = field(default_factory=list)
    architecture_decisions: list[ArchitectureDecision] = field(default_factory=list)

    # Execution metadata
    system_prompt:          str       = ""
    specialist_block:       str       = ""
    strategy:               str       = "direct"   # resolved; never "auto"
    role_packet:            dict      = field(default_factory=dict)
    ontology_constraints:   list[str] = field(default_factory=list)

    # Populated by ArchitectAgent when the LLM design call ran successfully.
    # DeveloperAgent embeds a "Design Reference" block when True.
    # TesterAgent enables design-compliance REDO checks when True.
    has_design_sections:    bool      = False


# ---------------------------------------------------------------------------
# SourceCode  (Step 3 stub)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SourceCode:
    """
    Output of SoftwareDeveloperAgent.implement().
    Third position in the approved ontology traceability chain:

        BArtifact.requirements → TechnicalDesign → SourceCode → TestCase

    Immutable — produced once per implement() call, passed to TesterAgent
    read-only.

    Field notes
    -----------
    implementation
        Raw text produced by the LLM.  When is_debug_analysis is True this is
        a valid JSON string matching _DEBUG_SCHEMA (structured code analysis).
        When False it is prose text.  Empty string only when has_fallback is
        True (LLM unavailable or raised an exception).

    specialist_block
        NOT present — ArchitectAgent execution metadata must not appear in
        developer output (Step 3 Correction 1).  The specialist_block from
        TechnicalDesign is consumed by SoftwareDeveloperAgent during LLM call
        construction but is not forwarded into SourceCode.

    strategy_used
        NOT present — orchestration routing metadata, not a developer artifact
        field (Step 3 Correction 3).
    """

    # ── Core implementation artifact ────────────────────────────────────────
    implementation:        str    # raw LLM text: code, debug JSON, or sprint plan

    # ── Ontology traceability ────────────────────────────────────────────────
    language:              str    # "en" | "tr"
    task_type:             str    # "ontology" | "other"

    # ── Execution flags — consumed by TesterAgent in Step 4 ─────────────────
    is_debug_analysis:     bool   # True → implementation is structured JSON
    workflow_mode:         bool   # True → agile workflow sprint task generation
    codebase_context_used: bool   # True → non-empty codebase_context was provided

    # ── Quality signal ───────────────────────────────────────────────────────
    has_fallback:          bool   # True → LLM unavailable or raised exception


# ---------------------------------------------------------------------------
# TestCase  (Step 4 stub)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TestCase:
    """
    Test specification — SourceCode + validation context.
    Owned by TesterAgent.  Produced once per test() invocation.

    Fourth in the approved ontology traceability chain:
        … → SourceCode → TestCase → TestResult → ValidationReport

    Immutable — all field types are hashable (str, bool, tuple, SourceCode).

    Field notes
    -----------
    source_code
        The SourceCode artifact produced by SoftwareDeveloperAgent.
        Read-only; TesterAgent never writes to it.

    system_prompt
        TA-D1 (APPROVED OPTION A): authoritative source for REDO
        base_messages construction.  Comes from TechnicalDesign.system_prompt
        (or _TESTER_REDO_FALLBACK_PROMPT when empty).

    acceptance_criteria
        From ProductOwnerAgent, routed by the orchestrator.  Passed to C8
        gate.  C8 does NOT block the gate conjunction — it is evaluated and
        surfaced separately so sprint_loop can read it without inspecting
        individual gate results.
    """

    # ── Artifact under test ─────────────────────────────────────────────────
    source_code:          SourceCode         # produced by SoftwareDeveloperAgent

    # ── Gate context ────────────────────────────────────────────────────────
    acceptance_criteria:  tuple[str, ...]    # from ProductOwnerAgent, routed by orchestrator
    agent_role:           str                # passed to evaluate_all_gates() for GATE_POLICY lookup
    codebase_context:     str                # for C2_DEV gate + repository grounding validation
    vector_context:       str                # for C2 and C7 gates
    is_vector_empty:      bool               # for C7/C2 gate logic
    ontology_constraints: tuple[str, ...]    # from TechnicalDesign.ontology_constraints

    # ── Repository validation ────────────────────────────────────────────────
    missing_files:        tuple[str, ...]    # from BArtifact.missing_files

    # ── REDO context (TA-D1: Option A) ──────────────────────────────────────
    system_prompt:        str                # from TechnicalDesign.system_prompt;
                                             # used to build base_messages for REDO revision
    query:                str                # original user query (from BArtifact.source_request)
    session_id:           str                # for REDO audit trail persistence


# ---------------------------------------------------------------------------
# TestResult  (Step 4 stub)
# ---------------------------------------------------------------------------

@dataclass
class TestResult:
    """
    Result of ONE validation pass (without REDO).
    Owned by TesterAgent.  Produced per gate evaluation attempt.

    Fifth in the traceability chain:
        … → TestCase → TestResult → ValidationReport

    NOT frozen — contains dict fields (gate_results, grounding_checks) produced
    by evaluate_all_gates() and _validate_content_grounding().  Mutating these
    fields after production is not intended.

    Field notes
    -----------
    passed
        True when ALL non-C8 gates pass (conjunction from evaluate_all_gates).
        C8 (acceptance criteria) does NOT block the conjunction per
        evaluator.py:408.  Its result is surfaced separately in ac_passed.

    gate_results
        Keyed by gate ID ("C1", "C2_DEV", "C4", …).  Each entry has
        {"pass": bool, "evidence": str}.  Shape mirrors evaluate_all_gates()
        report["gates"].

    validated_draft
        The draft text AFTER repository grounding annotation
        ([NOT FOUND IN REPO] / [NOT VERIFIED IN FILES] tags applied).
        For workflow_mode drafts, equals source_code.implementation verbatim.
    """

    # ── Gate evaluation output ───────────────────────────────────────────────
    passed:              bool              # True when ALL non-C8 gates pass
    gate_results:        dict              # gate_id → {"pass": bool, "evidence": str}
    active_gates:        tuple[str, ...]   # ordered gate IDs that were evaluated

    # ── Pre-gate content grounding (from _validate_content_grounding) ────────
    grounding_checks:    dict              # "non_empty_solution", "file_gate_passed", …
    grounding_issues:    tuple[str, ...]   # human-readable validation problems
    confidence:          float             # 0.0–1.0 grounding-based confidence

    # ── Annotated draft ──────────────────────────────────────────────────────
    validated_draft:     str               # post-annotation draft text
    redo_attempt:        int               # 0 = initial; 1+ = REDO attempts

    # ── Acceptance criteria (C8 — non-blocking) ──────────────────────────────
    ac_passed:           bool              # C8 gate result (does NOT block passed)
    ac_evidence:         str               # C8 evidence string


# ---------------------------------------------------------------------------
# ValidationReport  (Step 4 stub)
# ---------------------------------------------------------------------------

@dataclass
class ValidationReport:
    """
    Final output of TesterAgent.test() — aggregate validation artifact.
    Owned by TesterAgent.  Consumed by DevelopmentTeamAgent.orchestrate() (Step 5).

    Sixth (and final) artifact in the approved traceability chain:
        BArtifact.requirements → TechnicalDesign → SourceCode
            → TestCase → TestResult → ValidationReport

    NOT frozen — contains TestResult fields (mutable) and tuple[dict, ...] for
    redo_log.  Mutating fields after production is not intended.

    Field notes
    -----------
    final_draft
        The text to deliver to the user.  Equals source_code.implementation
        when gates passed on the first attempt (no REDO).  Equals the
        REDO-revised text when REDO ran and passed.  Equals the REDO-limit
        failure message when redo_limit_hit is True.

    status
        "passed"          — all non-C8 gates passed (initial or post-REDO).
        "failed"          — gates still fail after REDO, or source has_fallback.
        "redo_limit_hit"  — REDO limit reached; final_draft is the limit message.

    ac_validated
        Mirrors final_result.ac_passed (C8 gate result, non-blocking).
        Surfaced at ValidationReport level so sprint_loop does not need to
        inspect individual gate_results.
    """

    # ── Delivery artifact ────────────────────────────────────────────────────
    final_draft:          str              # validated, post-REDO text

    # ── Outcome ──────────────────────────────────────────────────────────────
    status:               str              # "passed" | "failed" | "redo_limit_hit"
    redo_limit_hit:       bool

    # ── Result chain ─────────────────────────────────────────────────────────
    initial_result:       TestResult       # result before any REDO
    final_result:         TestResult       # result of last attempt (= initial if no REDO)

    # ── REDO audit ───────────────────────────────────────────────────────────
    redo_log:             tuple            # tuple[dict, …] — REDO cycle records

    # ── Quality signals ──────────────────────────────────────────────────────
    confidence:           float            # from final_result.confidence
    ac_validated:         bool             # C8 gate result (non-blocking)
