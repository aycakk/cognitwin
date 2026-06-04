# CogniTwin — Scrum-Compliant Sprint Lifecycle

## Overview

CogniTwin runs a fully autonomous Scrum team composed of AI agents.
The flow below reflects the Scrum Guide and is enforced end-to-end
in both the backend sprint engine and the cockpit UI.

---

## Full Lifecycle

```
STAKEHOLDER NEED
      ↓
GOAL  (entered by human supervisor)
      ↓
PO Analysis
      ↓
Epic
      ↓
Story
      ↓
Acceptance Criteria
      ↓
Priority  (MoSCoW + Story Points)
      ↓
Product Backlog

══════════════════════════════════════
          SPRINT PLANNING
══════════════════════════════════════

      ↓  SM Agent: backlog readiness check
      ↓             risk detection
      ↓             health baseline (healthy / at_risk / critical)
      ↓  Developer: work selection (self-managed, SM does not assign)

Sprint Goal
Sprint Backlog
Developer Work Strategy

══════════════════════════════════════
          HUMAN REVIEW  ← Supervisor approves plan
══════════════════════════════════════

══════════════════════════════════════
          SPRINT STARTS HERE
══════════════════════════════════════

      ↓
Developer Execution
      ↓
Gate Array  (C1 · C2 · C2_DEV · C3 · C4 · C5 · C6 · C7)
            C8 is NOT in the conjunction — surfaced separately below
      ↓
Artifact Readiness Check  [CogniTwin quality mechanism]
      • Artifact exists
      • No critical gate violations (C1, C4)
      ↓
Acceptance Criteria Validation  (C8 — separate step)
      • Evidence mapping per criterion
      • PASSED / FAILED / SKIPPED
      ↓
PO Acceptance
      • PO Agent reviews output against AC + Sprint Goal
      • Accepted → continue
      • Rejected → Developer rework (max 3 retries)
      ↓
Definition of Done Check  [Scrum commitment]
      • gates_passed   AND
      • ac_validated   AND
      • po_accepted
      → DONE
      ↓
Increment

══════════════════════════════════════
          SPRINT ENDS HERE
══════════════════════════════════════

      ↓
Sprint Review
      • System Review (auto-generated)
      • Human Review Notes (supervisor)
      • Synthesize → Final Sprint Notes
      ↓
Backlog Feedback
      • Carry-over items → automatically returned to Product Backlog (status: new)
      ↓
Retrospective
      • What went well?
      • What can improve?
      • Action items?
      ↓
Retro Actions
      • Automatically seeded into Product Backlog as new items
      ↓
Sprint Memory
      • Sprint Goal, Stories, Risks, Review Notes, Retro Notes, Decisions
      • Stored in SprintMemoryStore (cross-sprint learning)
      ↓
Updated Product Backlog
      ↓
Next Sprint
```

---

## Roles

### Product Owner Agent (POLLMAgent)
- Accountable for: Product Goal, Product Backlog, Product Value
- Produces: Epics, User Stories, Acceptance Criteria, Priority (MoSCoW)
- Reviews and accepts/rejects developer output per story

**PO Agent CAN:**
- Generate epics and user stories
- Set priorities and story points
- Review developer output against acceptance criteria
- Accept or reject stories with reasoning

**PO Agent CANNOT:**
- Write code
- Assign tasks to developers
- Override gate failures

---

### Scrum Master Agent (ScrumMasterAgent)
- Facilitates Sprint Planning, Daily Scrum, Sprint Review, Retrospective
- Detects risks and sprint health signals

**SM Agent CAN:**
- Inspect backlog stories (read-only)
- Detect missing acceptance criteria
- Generate risk signals and health baseline
- Facilitate ceremonies

**SM Agent CANNOT:**
- Edit, create, or modify stories
- Change priorities or acceptance criteria
- Assign tasks to developers
  → These remain Product Owner and Developer responsibilities

---

### Developer Agent (DeveloperAgent)
- Selects work from Sprint Backlog (self-managed — SM does not assign)
- Produces implementation artifacts
- Provides DoD evidence

---

### ComposerOrchestrator
- Control-flow agent — NO LLM calls
- Deterministic rule-based routing: RETRY / SKIP / ESCALATE
- Safety limits: MAX_STEPS = 20, MAX_REROUTE_PER_TASK = 3

---

## Gate Array

| Gate | Description | Blocks Sprint? |
|------|-------------|---------------|
| C1 | PII leak detection | ✅ Yes |
| C2 | Vector memory grounding | ✅ Yes |
| C2_DEV | Codebase grounding | ✅ Yes |
| C3 | Ontology compliance | ✅ Yes |
| C4 | Hallucination check | ✅ Yes |
| C5 | Role permission scope | ✅ Yes |
| C6 | Anti-sycophancy | ✅ Yes |
| C7 | Blindspot disclosure | ✅ Yes |
| **C8** | **Acceptance Criteria coverage** | **❌ No — surfaced separately** |
| A1 | REDO audit cycle integrity | ✅ Yes |

C8 is evaluated but does **not** block the gate conjunction.
It runs as an explicit, visible Acceptance Criteria Validation step
after Artifact Readiness Check.

---

## Artifact Readiness Check (CogniTwin)

A CogniTwin-specific quality mechanism — **not** a Scrum Definition of Done.

Checks:
1. `artifact_exists` — developer output is non-empty
2. `no_critical_violations` — C1 (PII) and C4 (hallucination) passed

---

## Definition of Done (Scrum)

A story achieves **Done** only when **all three** conditions hold:

```
gates_passed   (C1–C7 conjunction = true)
ac_validated   (C8 passed)
po_accepted    (PO Agent accepted the story)
        ↓
    DONE → add_to_increment()
```

PO acceptance alone does **not** equal Done.
Only Done work enters the Increment.

---

## Sprint Health Signals (Scrum Master)

| Signal | Severity | Trigger |
|--------|----------|---------|
| `BLOCKER` | 🔴 Critical | Blocked task exists |
| `HIGH_PRIORITY_UNSTARTED` | 🔴 Critical | High-priority story not started |
| `WIP_LIMIT_EXCEEDED` | 🟡 Medium | In-progress > team_size × 2 |
| `BUS_FACTOR` | 🟡 Medium | All tasks on one developer |
| `DELIVERY_PRESSURE` | 🟡 Medium | <30% completion + blockers |
| `CAPACITY_IMBALANCE` | 🟡 Medium | Uneven task distribution |
| `UNASSIGNED` | 🟢 Low | Sprint backlog has unassigned items |

Sprint Health Baseline: `healthy` / `at_risk` / `critical`

---

## Cockpit UI — Event Sequence

When a sprint runs, the cockpit event log shows this sequence:

```
[PO]       Analyzing product goal: ...
[PO]       Decomposed into N epic(s) — generating user stories
[PO]       Backlog: [S-001] Title — HIGH | 3 pts
[CEREMONY] Sprint Planning — Scrum Master reviewing backlog readiness
[SM]       Risk detected: missing_acceptance_criteria:S-003
[CEREMONY] Sprint Backlog ready — 5 stories | Health: healthy

★ HUMAN REVIEW — Supervisor approves the plan

[DEV]      Task T-001 selected — Developer starting work
[DEV]      Work Strategy for [T-001]: Title
[GATE]     Artifact Readiness: READY for T-001           ← ARC
[GATE]     Acceptance Criteria: PASSED for T-001         ← C8
[PO]       Product Owner Agent reviewing output for T-001
[PO]       Product Owner Agent accepted T-001
[SYSTEM]   Definition of Done achieved for T-001
[SYSTEM]   Increment updated — T-001 added

[CEREMONY] Sprint Review — N done, M blocked
[SYSTEM]   Sprint complete — confidence X%
```

---

## Backend Architecture

```
POST /api/sprint/start
      ↓ (async thread)
sprint_loop.run_sprint()
      ↓
  PHASE 1 — ANALYZE
      ComposerOrchestrator.analyze(goal)
      ↓
  PHASE 2 — PLAN
      POLLMAgent.decompose_goal()
      POLLMAgent.generate_stories()
      ↓
  PHASE 2.5 — SM SPRINT PLANNING
      ScrumMasterAgent.sprint_planning_check()
      (read-only inspection — does NOT modify stories)
      ↓
  PHASE 3 — EXECUTE (per story)
      Developer → Gate Array (C1-C7)
      → Artifact Readiness Check
      → AC Validation (C8)
      → PO Acceptance
      → DoD Check
      → add_to_increment()
      ↓
  PHASE 4 — VALIDATE
      compute_summary() → derive_phase()
      validate_sprint_compliance() (advisory C3_AGILE)
      SprintMemoryStore.append_sprint()
```

---

## Key Files

| File | Responsibility |
|------|---------------|
| `src/loop/sprint_loop.py` | Sprint engine — all 4 phases |
| `src/agents/po_llm_agent.py` | PO: decompose, generate, review |
| `src/agents/scrum_master_agent.py` | SM: planning check, risk signals |
| `src/agents/developer_agent.py` | Developer: implementation |
| `src/agents/composer_orchestrator.py` | Control flow: RETRY / SKIP / ESCALATE |
| `src/gates/evaluator.py` | Gate array (C1-C7, C8 separate) |
| `src/gates/artifact_readiness.py` | CogniTwin quality check |
| `src/pipeline/scrum_team/sprint_state_store.py` | Sprint state persistence |
| `src/memory/sprint_memory_store.py` | Cross-sprint learning |
| `src/services/api/cockpit_routes.py` | REST API: start, board, review, retro |
| `infra/portal/cockpit.html` | Cockpit UI |

---

## LLM Provider

Default: **Ollama (local)** — no API key required.

Override via `.env`:
```env
LLM_PROVIDER=ollama       # default
OLLAMA_MODEL=llama3.2

# Optional — Anthropic API
# LLM_PROVIDER=anthropic
# LLM_MODEL=claude-opus-4-8
# ANTHROPIC_API_KEY=sk-ant-...
```

---

## Ontology Layer

Sprint lifecycle is grounded in OWL ontologies:

| File | Covers |
|------|--------|
| `ontologies/agile.ttl` | Scrum roles, ceremonies, backlog items |
| `ontologies/po_ontology.ttl` | PO: MoSCoW, roadmap, AC, decisions |
| `ontologies/scrum_master.ttl` | SM: health signals, risk types, remediations |
| `ontologies/developer_ontology.ttl` | Developer: PR, code review, tech debt |
| `ontologies/cognitwin-upper.ttl` | Base: Agent, Person, Task, Artifact |

Role isolation is enforced by `AllDisjointClasses` axioms:
```
ScrumMaster ⊥ Developer ⊥ ProductOwner
```

C3 gate validates every agent output against these ontologies at runtime.
