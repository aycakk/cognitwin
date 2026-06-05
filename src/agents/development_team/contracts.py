"""
src/agents/development_team/contracts.py
=========================================
Inter-agent data contracts for the Development Team pipeline.

BArtifact          — output of BusinessAnalystAgent.analyze()
TechnicalDesign    — output of ArchitectAgent.design()          [Step 2 stub]
ArchitectureDecision — one ADR entry inside TechnicalDesign     [Step 2 stub]
SourceCode         — output of SoftwareDeveloperAgent.implement()[Step 3 stub]

Ontology traceability chain
---------------------------
BArtifact.requirements → TechnicalDesign → SourceCode → TestCase (Step 4)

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
