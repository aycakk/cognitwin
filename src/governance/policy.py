"""governance/policy.py — gate assignment policy.

Single source of truth for which gates run for which agent role.

Rules
-----
- C1 (PII masking) is intentionally absent from every role's gate list here.
  It is applied at the API Gateway layer (openai_routes.py / pipeline.py)
  before any agent sees the input. It is not a post-generation quality gate.

- C2 (memory grounding) does not apply to DevelopmentTeamAgent because the
  development-team path uses injected codebase/sprint context, not student
  academic memory.  C2_DEV is the development-team-specific variant.
  "DeveloperAgent" is kept as a backward-compatible alias for the same gates.

- ScrumMasterAgent runs only C4 (hallucination) because it produces
  deterministic rule-based output.  All other content gates are irrelevant
  for a non-LLM agent.

Adding a new gate
-----------------
Add its key to the relevant roles below. The evaluator reads this table
at call-time; no other file needs to change.

Adding a new role
-----------------
Add an entry to GATE_POLICY.  The evaluator will handle it automatically.
"""

from __future__ import annotations

# Shared gate list for the Development Team role.
# Referenced by both "DevelopmentTeamAgent" (primary) and "DeveloperAgent" (alias).
_DEV_TEAM_GATES: list[str] = [
    # C2 (academic memory grounding) intentionally omitted.
    # C2_DEV is the development-team-specific variant: checks grounding
    # against injected codebase + sprint context instead.
    "C2_DEV",  # codebase/sprint grounding
    "C3",      # ontology compliance
    # C4 (hallucination hedge-word markers) intentionally omitted for the
    # development team. The C4 patterns ("tahminim|sanırım|galiba|muhtemelen")
    # are tuned for the academic Q&A tutor agents, where hedging signals an
    # ungrounded answer. In generated code and its Turkish design rationale
    # those words occur naturally, so C4 false-positives blocked every story
    # before any file could be written. Grounding for the dev team is enforced
    # by C2_DEV (codebase/sprint context) instead.
    "C5",      # role-permission boundary
    "C8",      # acceptance criteria coverage (PASS when no AC defined)
    "A1",      # REDO cycle audit
]

# role identifier → ordered list of gate IDs to evaluate
GATE_POLICY: dict[str, list[str]] = {
    "StudentAgent": [
        "C2",      # memory grounding (academic namespace)
        "C3",      # ontology compliance (no triple contradiction)
        "C4",      # hallucination markers
        "C5",      # role-permission boundary
        "C6",      # anti-sycophancy
        "C7",      # blindspot completeness
        "C9",      # ontology-attribution prefix ("Akademik yapıya göre…")
        "C_STAB",  # output stability (no jargon leak, length cap)
        "A1",      # REDO cycle audit
    ],
    "InstructorAgent": [
        "C2",
        "C3",
        "C4",
        "C5",
        "C6",
        "C7",
        "C9",
        "C_STAB",
        "A1",
    ],
    "ResearcherAgent": [
        "C2",
        "C3",
        "C4",
        "C5",
        "C6",
        "C7",
        "C9",
        "C_STAB",
        "A1",
    ],
    # Primary name for the composite Development Team role.
    # This agent currently combines BA + Architect + Developer + Tester responsibilities.
    # Future work will extract specialist sub-agents with their own gate policies.
    "DevelopmentTeamAgent": _DEV_TEAM_GATES,
    # Backward-compatible alias — kept so existing call sites using the old
    # string literal "DeveloperAgent" continue to resolve the correct gate set.
    # Do not add new code that references "DeveloperAgent" — use "DevelopmentTeamAgent".
    "DeveloperAgent": _DEV_TEAM_GATES,
    "ScrumMasterAgent": [
        # Rule-based deterministic agent — only hallucination guard needed.
        "C4",
        # Phase 6: Scrum-shape contract — facilitates events and emits
        # Sprint/Increment/Impediment artefacts. Safe when no agile_payload
        # is supplied (gate returns "not applicable").
        "C3_AGILE",
    ],
    "ProductOwnerAgent": [
        # Rule-based deterministic agent — same gate profile as ScrumMaster.
        # C3_AGILE intentionally NOT added in Phase 6: the rule-based PO
        # currently does not emit Scrum-shaped facilitation payloads;
        # POLLMAgent is the LLM-backed PO that does.
        "C4",
    ],
    "POLLMAgent": [
        # LLM-backed PO used by the autonomous sprint loop.
        # Produces goal/story text — hallucination guard applies.
        "C4",
        # Phase 6: Scrum-shape contract — emits SprintGoal / Increment /
        # SprintReview-shaped output. Safe when no agile_payload is supplied.
        "C3_AGILE",
    ],
    # ── Personal Product Owner Agent ──────────────────────────────────────────
    # Independent personal agent — NOT part of the Agile sprint workflow.
    # Retrieves PO's own notes, decisions, roadmap items from persona_product_owner namespace.
    # C3_PO: PO ontology terminology compliance (po_ontology.ttl).
    # C6 intentionally omitted (anti-sycophancy not critical for personal PO context).
    # C8 intentionally omitted (Agile AC gate is sprint-specific, not personal PO).
    "PersonalProductOwnerAgent": [
        "C2",    # memory grounding (persona_product_owner namespace)
        "C3_PO", # PO ontology terminology compliance
        "C4",    # hallucination markers
        "C5",    # role-permission boundary
        "C7",    # blindspot completeness
        "A1",    # REDO cycle audit
    ],
}

# Default gate list for any role not explicitly listed above.
# Keeps the system safe when a new role is added before its policy entry.
DEFAULT_GATE_POLICY: list[str] = ["C4", "A1"]
