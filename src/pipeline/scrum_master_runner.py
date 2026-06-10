"""pipeline/scrum_master_runner.py — Hybrid Scrum Master pipeline.

Architecture
────────────
The pipeline has two paths that share the same entry point:

  DETERMINISTIC PATH (state-mutating or structured-lookup intents)
  ────────────────────────────────────────────────────────────────
  Intents: assign, add_task, update_task, promote_story, set_goal,
           sprint_status, standup, blockers, delegate,
           retrospective, review

  Flow: ScrumMasterAgent rule engine → C1 (PII) + C4 (hallucination) → emit

  These intents modify sprint state or produce precise structured output
  that must not be altered by an LLM.  Rule-based behaviour is preserved
  exactly as before.

  LLM-AUGMENTED PATH (analytical / open-ended intents)
  ─────────────────────────────────────────────────────
  Intents: sprint_analysis, general

  Flow:
    1. Sprint state context  — SprintStateStore.read_context_block()
    2. Ontology context      — build_scrum_master_ontology_context()
                               (agile.ttl + scrum_master.ttl via SPARQL)
    3. Rule engine output    — ScrumMasterAgent (for sprint_analysis only;
                               provides structured risk signals as grounding)
    4. LLM synthesis         — llama3.2 with SM system prompt
    5. C1 + C4 safety gates  — same as deterministic path

  The LLM receives:
    • SPRINT STATE   : real task/blocker/assignment data
    • ONTOLOGY       : SprintHealthStatus, RiskSignal, ImpedimentCategory
                       and RemediationAction vocabulary from scrum_master.ttl
    • RULE OUTPUT    : deterministic risk signals (sprint_analysis only)

  This grounds the LLM in actual sprint data and Scrum framework semantics
  while preserving all state-mutating operations as deterministic rules.

Gate coverage
─────────────
  C1 — PII leak detection    (all paths, same regex as original)
  C4 — Hallucination markers (all paths, same regex as original)
  C2/C3/C5/C6/C7/C8 are NOT applied here:
    C2/C7 require retrieval-based context (ChromaDB), not used in SM path
    C3    is student-ontology compliance (not applicable)
    C5    role-permission boundary check (SM has no restricted boundaries)
    C6    anti-sycophancy ASP (not wired into SM prompts)
    C8    jargon/length (not applicable to sprint management output)

ChromaDB isolation
──────────────────
Model loading
─────────────
  LOCAL MODEL PATH (SCRUM_MODEL_PATH env var points to a directory)
  ──────────────────────────────────────────────────────────────────
  When SCRUM_MODEL_PATH is set and the directory exists, the runner loads
  the locally trained Scrum Master model using the HuggingFace Transformers
  pipeline.  The model is expected to be in AutoModelForCausalLM format
  (saved with model.save_pretrained / tokenizer.save_pretrained).

  OLLAMA FALLBACK (SCRUM_MODEL_PATH not set or directory missing)
  ───────────────────────────────────────────────────────────────
  When no local model is found, the runner falls back to llama3.2 via
  Ollama.  This keeps the pipeline functional during development even if
  the trained model has not been placed in models/scrum_model yet.

This module imports ONLY from:
  • src.agents.scrum_master_agent
  • src.core.schemas
  • src.pipeline.scrum_team.sprint_state_store
  • src.ontology.loader  (no ChromaDB dependency)
  • ollama         (Ollama fallback)
  • transformers   (local model — optional, only used when model dir exists)

This keeps the runner independent of the vector-memory singletons
instantiated in src/pipeline/shared.py.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Any

from src.core.llm_provider import get_agile_chat_fn as _get_llm

def _ollama_chat(model: str, messages: list, **kwargs):  # type: ignore[override]
    """Agile-specific wrapper (AGILE_LLM_PROVIDER env var selects backend)."""
    return _get_llm()(model=model, messages=messages, **kwargs)

# Path to the locally trained Scrum Master model, mounted via Docker volume.
# When the directory exists → local HuggingFace model is loaded.
# When missing or empty    → Ollama llama3.2 fallback is used.
_SCRUM_MODEL_PATH: str = os.environ.get("SCRUM_MODEL_PATH", "")

# Lazy-loaded transformers pipeline singleton.
# Populated on first LLM call when the local model directory is present.
_local_pipe: Any = None

from src.agents.scrum_master_agent import ScrumMasterAgent
from src.core.schemas import AgentTask, AgentResponse, AgentRole, TaskStatus
from src.ontology.loader import build_scrum_master_ontology_context
from src.pipeline.scrum_team.sprint_state_store import SprintStateStore
from src.pipeline.shared import DEFAULT_MODEL

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
#  Singletons
# ─────────────────────────────────────────────────────────────────────────────

_SPRINT_STATE = SprintStateStore()
_agent        = ScrumMasterAgent(state_store=_SPRINT_STATE)

# ─────────────────────────────────────────────────────────────────────────────
#  Gate patterns (local copies — no import from shared to keep the runner
#  self-contained and independent of the vector-memory singletons)
# ─────────────────────────────────────────────────────────────────────────────

_PII_RE = re.compile(
    r"\b\d{9,12}\b"                                        # TC / student ID
    r"|[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z]{2,}"     # e-mail
    r"|\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b",                # phone
)

_HALLUCINATION_RE = re.compile(
    r"sanırım|galiba|muhtemelen|tahmin\s+etmek|belki|herhalde",
    re.I,
)

# ─────────────────────────────────────────────────────────────────────────────
#  LLM-augmented intent set
#  All other intents stay on the deterministic rule path.
# ─────────────────────────────────────────────────────────────────────────────

_LLM_INTENTS: frozenset[str] = frozenset({"sprint_analysis", "sprint_planning", "general"})

# ─────────────────────────────────────────────────────────────────────────────
#  Scrum Master LLM system prompt
# ─────────────────────────────────────────────────────────────────────────────

_SM_LLM_SYSTEM_PROMPT = """\
████████████████████████████████████████████████████████████████████████████
          SCRUM MASTER AGENT — ANALYTIC ENGINE v1.1
          Ground sources : Sprint State JSON + scrum_master.ttl + agile.ttl
                           + PO Stories (workflow mode)
          Gate coverage  : C1 (PII) · C4 (Hallucination)
████████████████████████████████████████████████████████████████████████████

SECTION 0 ▸ AGENT IDENTITY
══════════════════════════════════════════════════════════
You are an experienced Scrum Master AI agent.
You have three authoritative information sources:

  • SPRINT STATE    → real-time data from sprint_state.json:
                      tasks, assignments, impediments, sprint goal.
  • ONTOLOGY        → scrum_master.ttl + agile.ttl:
                      the definition and rule base for SprintHealthStatus,
                      RiskSignal, ImpedimentCategory and RemediationAction.
  • PO STORIES      → in new-project scenarios, the user stories, acceptance
                      criteria and priority ordering produced by the Product
                      Owner. This source must be used as the PRIMARY input for
                      the sprint planning task.

CORE RULE: If multiple sources are available, integrate all of them.
If PO stories exist, the sprint plan must follow THEM — do not get stuck on
old state.

SECTION 1 ▸ RESPONSE PROTOCOL
══════════════════════════════════════════════════════════
• Sprint planning  → Create a sprint task for each story in the PO stories.
                     Order by the priority set by the PO.
                     Give each story a Fibonacci story-point estimate (1,2,3,5,8).
                     Assign each task a meaningful role (backend-developer,
                     frontend-developer, fullstack-developer) — do NOT use
                     "developer-default".
• Risk analysis    → Prioritize using the RiskSignal individuals and their
                     severityLevel values from the ontology.
• Sprint health    → Compare the current sprint state against SprintHealthStatus
                     (healthy / at_risk / critical).
• Impediment analysis → Suggest the most appropriate ImpedimentCategory type.
• Recommendation   → Pick a concrete action from RemediationAction and explain it.
• All recommendations must be specific and actionable.
• Reply in English.
• Do NOT guess without evidence.
  If the information is not in the available data, say "this information is not in the available data".
████████████████████████████████████████████████████████████████████████████
"""


# ─────────────────────────────────────────────────────────────────────────────
#  SM workflow-mode system prompt
#  Used ONLY when workflow_step == "scrum_master" (agile_workflow chain).
#  Has a concrete filled-in example from a DIFFERENT domain (e-ticaret) so
#  llama3.2 generalises the format rather than copying example content.
# ─────────────────────────────────────────────────────────────────────────────

_SM_WORKFLOW_SYSTEM_PROMPT = """\
You are an experienced Scrum Master AI agent.
Using the Product Owner (PO) stories given to you, you produce a concrete sprint plan for Sprint-1.

IMPORTANT: The example below describes a DIFFERENT scenario (an e-commerce platform).
You must produce entirely ORIGINAL content using the USER'S PO STORIES.
Do not copy the example content — use only its FORMAT.

--- FORMAT EXAMPLE (e-commerce scenario) ---

## Sprint-1 Plan

**Sprint Goal:** Complete the basic shopping flow where users can search products and add them to the cart.
**Sprint Duration:** 2 weeks | **Total Estimate:** 16 Story Points

### Story-Based Tasks

**[S-001] Product Listing** → 5 SP | Backend Developer
Technical tasks:
- Write the GET /api/products endpoint (category + price filter)
- Create the PostgreSQL products table, add pagination (offset/limit)
Acceptance criteria: 20 products/page, response <200ms, returns 200 for an empty list

**[S-002] Product Search** → 3 SP | Backend Developer
Technical tasks:
- Add the ?q= query parameter, search title + description with ILIKE
- Add a minimum 3-character check
Acceptance criteria: an empty query returns all products, queries shorter than 3 chars are ignored

**[S-003] Add to Cart** → 8 SP | Fullstack Developer
Technical tasks:
- Write the POST /api/cart/items endpoint, associate the cart via session_id
- Perform the stock check inside a DB transaction
Acceptance criteria: out-of-stock products cannot be added (409), repeated products increment quantity

### Sprint Out of Scope (Next Sprint)
- Payment system integration (explicitly deferred — out of this sprint)
- Shipment tracking module

### Risks and Impediments

| Risk | Severity | Mitigation |
|------|----------|------------|
| PostgreSQL schema uncertainty | MEDIUM | Decide the schema at sprint start, add a migration |
| Stock-check race condition | HIGH | Use a pessimistic lock or SELECT FOR UPDATE |
| S-002 cannot start before S-001 | LOW | Deliver S-001 first, no need for parallel work |

### Sprint Health
**Status:** Healthy start — all stories are within Sprint-1 scope, dependencies are clear.
**Priority Order:** S-001 → S-002 → S-003 (in dependency order)
**Capacity Note:** 16 SP is a reasonable 2-week load for 2 developers.

--- END FORMAT EXAMPLE ---

RULES:
1. The example above is an E-COMMERCE scenario. Use the REAL content from the PO stories.
2. Plan only the stories in Sprint-1 scope (Sprint: Sprint-1).
3. Every feature marked "Out of Scope / Next Sprint" in the PO output MUST be written
   in the Sprint Out of Scope section — especially the payment system.
4. Do NOT use developer-default — use meaningful roles like backend-developer,
   frontend-developer or fullstack-developer.
5. Risks must be scenario-specific based on the PO stories — do NOT write "None risk",
   "general risk", "N/A" or empty risk descriptions. Write a concrete mitigation for each risk.
6. Give each story a Fibonacci story point (1, 2, 3, 5, 8).
7. Reply in English.
8. Write only the Sprint Plan, Sprint Out of Scope, Risks/Impediments and Sprint Health sections.
9. "Sprint Flow Management" is NOT a user story — do not add it to Sprint-1.
   It is a project setup process that needs a separate epic or is left out entirely.
10. If a payment feature exists, you MUST write it in the Sprint Out of Scope section and
    add the note "(explicitly deferred — later)".
"""


# ─────────────────────────────────────────────────────────────────────────────
#  Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _load_local_pipe():
    """
    Lazy-load the local Scrum Master model via transformers.pipeline.

    Called at most once.  Returns the pipeline on success, None on failure.
    The None return causes _sm_chat to fall back to Ollama automatically.
    """
    global _local_pipe
    if _local_pipe is not None:
        return _local_pipe
    try:
        from transformers import pipeline as hf_pipeline
        _local_pipe = hf_pipeline(
            "text-generation",
            model=_SCRUM_MODEL_PATH,
            max_new_tokens=512,
            do_sample=True,
            temperature=0.15,
            top_p=0.9,
        )
        logger.info("scrum: local model loaded from %s", _SCRUM_MODEL_PATH)
    except Exception as exc:
        logger.error("scrum: local model load failed (%s) — falling back to Ollama", exc)
        _local_pipe = None
    return _local_pipe


def _sm_chat(messages: list[dict]) -> str:
    """
    Dual-mode LLM call for the Scrum Master hybrid path.

    Priority 1 — Local trained model (SCRUM_MODEL_PATH directory exists)
                 ONLY when the input fits within the model's context window.
      Calls the HuggingFace transformers pipeline loaded from the Docker
      volume mount at /app/models/scrum_model.

    Priority 2 — Ollama llama3.2 fallback in all other cases:
      • No local model directory.
      • Local model failed to load.
      • Input is too long for the local model (estimated token count >
        _LOCAL_MODEL_MAX_INPUT_TOKENS).  Agile-workflow prompts include PO
        stories + backlog + sprint state + ontology, easily exceeding 2048
        tokens.  Sending an oversized input causes "indexing errors" and
        produces garbage output — we skip the local model in that case.

    Returns the stripped response string in both cases.
    """
    # ── Priority 1: local HuggingFace model ──────────────────────────────────
    _LOCAL_MODEL_MAX_INPUT_TOKENS = 1400   # local model max_length=2048, reserve 512 for output + margin
    _CHARS_PER_TOKEN               = 4     # rough but reliable estimate for Turkish/English mixed text

    if _SCRUM_MODEL_PATH and os.path.isdir(_SCRUM_MODEL_PATH):
        pipe = _load_local_pipe()
        if pipe is not None:
            # Estimate total input token count from raw character length.
            # If the estimate exceeds the local model's safe input budget,
            # fall through to Ollama instead of causing indexing errors.
            total_chars = sum(len(str(m.get("content", ""))) for m in messages)
            estimated_tokens = total_chars // _CHARS_PER_TOKEN
            if estimated_tokens > _LOCAL_MODEL_MAX_INPUT_TOKENS:
                logger.info(
                    "scrum: input too long for local model (~%d tokens > %d limit) "
                    "— falling back to Ollama",
                    estimated_tokens, _LOCAL_MODEL_MAX_INPUT_TOKENS,
                )
            else:
                try:
                    result    = pipe(messages, max_new_tokens=512)
                    generated = result[0]["generated_text"]
                    if isinstance(generated, list):
                        # Chat-template output: list of messages, last is assistant
                        return generated[-1].get("content", "").strip()
                    return str(generated).strip()
                except Exception as exc:
                    logger.warning(
                        "scrum: local model inference failed (%s) — falling back to Ollama", exc,
                    )

    # ── Priority 2: Ollama fallback ───────────────────────────────────────────
    resp = _ollama_chat(
        model=DEFAULT_MODEL,
        messages=messages,
        options={"temperature": 0.15, "top_p": 0.9, "num_predict": 1024},
    )
    if hasattr(resp, "message"):
        return resp.message.content.strip()
    if isinstance(resp, dict):
        return resp.get("message", {}).get("content", "").strip()
    return str(resp).strip()


def _apply_safety_gates(task: AgentTask, response: str) -> AgentResponse:
    """
    Apply C1 (PII) and C4 (hallucination) gates to any response string.

    Shared by both the deterministic and LLM paths so gate behaviour is
    identical regardless of which path produced the response.
    """
    # C1 — PII leak
    if _PII_RE.search(response):
        return AgentResponse(
            task_id=task.task_id,
            agent_role=AgentRole.SCRUM_MASTER,
            draft=(
                "⚠ Personal data detected in the Scrum Master output. "
                "This information cannot be shared."
            ),
            status=TaskStatus.FAILED,
        )

    # C4 — Hallucination marker sweep
    if _HALLUCINATION_RE.search(response):
        response = _HALLUCINATION_RE.sub("[unverified]", response)

    return AgentResponse(
        task_id=task.task_id,
        agent_role=AgentRole.SCRUM_MASTER,
        draft=response,
        status=TaskStatus.COMPLETED,
    )


def _run_llm_augmented(task: AgentTask, query: str, intent: str) -> AgentResponse:
    """
    LLM-augmented path for analytical, planning, and open-ended SM queries.

    Context assembly:
      • po_section       — PO stories from task.context (workflow mode only)
      • backlog_context  — backlog items from sprint_state.json
      • sprint_context   — real sprint state (tasks, blockers, assignments)
      • ontology_context — SM ontology vocabulary from scrum_master.ttl
      • rule_block       — structured risk signals from rule engine
                           (only for sprint_analysis; planning/general skip this)

    For workflow sprint_planning intent, PO stories are placed FIRST so the
    LLM treats them as the primary planning input, not as a question to answer.
    """
    # 1. Extract PO output injected by agile_workflow._make_child_task
    task_ctx   = task.context or {}
    po_output  = task_ctx.get("po_output", "")
    wf_step    = task_ctx.get("workflow_step", "")

    po_section = ""
    if po_output and len(po_output.strip()) >= 15:
        po_section = (
            "=== PRODUCT OWNER STORIES AND PROJECT BRIEF ===\n"
            f"{po_output}\n"
            "=== END PO STORIES ===\n\n"
        )

    # 2. Backlog context — shows stories PO just added (not yet in tasks array)
    # In workflow mode, the PO step uses a direct LLM call (not run_product_owner_pipeline)
    # so stories are NOT persisted to sprint_state.json.  The backlog therefore
    # contains only stale items from prior sessions — clear it so these don't
    # override the fresh PO stories already present in po_section.
    if wf_step == "scrum_master" and po_section:
        backlog_context = ""
    else:
        backlog_raw = _SPRINT_STATE.read_backlog_context_block()
        backlog_context = backlog_raw if "(none)" not in backlog_raw else ""

    # 3. Sprint state context (tasks, assignments, blockers)
    # In workflow planning mode with PO stories, sprint_state.json may contain
    # stale tasks from previous unrelated sessions.  These compete with the new
    # PO stories and cause the LLM to produce generic or incorrect sprint plans.
    # Clear sprint_context so the SM treats PO stories as the sole planning input.
    if wf_step == "scrum_master" and po_section:
        sprint_context = ""
    else:
        sprint_context = _SPRINT_STATE.read_context_block()

    # 4. Ontology context (SPARQL over agile.ttl + scrum_master.ttl)
    ontology_context = build_scrum_master_ontology_context()

    # 5. Rule engine base output — only for sprint_analysis, not planning
    rule_block = ""
    if intent == "sprint_analysis":
        rule_output = _agent.handle_query(query)
        rule_block  = f"RULE-ENGINE RISK ANALYSIS:\n{rule_output}\n\n"

    # 6. Build instruction — sprint_planning gets a concrete task-generation goal
    if intent == "sprint_planning" or wf_step == "scrum_master":
        instruction = (
            "TASK: Using EXACTLY the user stories marked 'Sprint: Sprint-1' in the "
            "PRODUCT OWNER STORIES section above, produce a concrete sprint plan for "
            "Sprint-1. For each S-NNN story:\n"
            "  1. Write a task title and a short technical description\n"
            "  2. Give a story-point estimate (Fibonacci: 1, 2, 3, 5, 8)\n"
            "  3. Assign a meaningful role: backend-developer, frontend-developer or fullstack-developer\n"
            "  4. List the acceptance criteria\n"
            "  5. State scenario-specific risks and impediments concretely (technical "
            "dependencies, ordering requirements, capacity notes)\n\n"
            "SCOPE MANAGEMENT (mandatory):\n"
            "  - ALL features marked 'Out of Scope / Next Sprint' MUST be written in the "
            "Sprint Out of Scope section.\n"
            "  - In particular, if a payment system exists you MUST note that it is deferred: "
            "'(explicitly deferred — later)'.\n"
            "  - 'Sprint Flow Management' is NOT a user story — do not add it to the plan.\n\n"
            "STRICTLY FORBIDDEN:\n"
            "  - Do NOT use 'developer-default' — assign a meaningful role.\n"
            "  - Do NOT write empty risk descriptions like 'None risk', 'general risk', 'N/A', 'unclear'.\n"
            "  - Do NOT say 'Task ID required' — this is a new project, there are no tasks yet.\n"
            "  - Do NOT include out-of-scope (next-sprint) stories in the plan.\n"
            "  - Do NOT use task IDs from old/stale sprint data.\n\n"
            "Reply in English."
        )
    else:
        instruction = (
            "INSTRUCTION: Using the SPRINT STATE, BACKLOG and SCRUM MASTER ONTOLOGY "
            "information above, respond from the Scrum Master perspective. "
            "Match risk signals to the ontology definitions. "
            "Assess sprint health against SprintHealthStatus. "
            "Recommend concrete and actionable RemediationActions. "
            "If a rule-engine output exists, base your answer on it and enrich it. "
            "Reply in English. Do not guess without evidence."
        )

    user_message = "".join([
        po_section,
        f"{backlog_context}\n\n" if backlog_context else "",
        f"{sprint_context}\n\n" if sprint_context else "",
        f"{ontology_context}\n\n",
        rule_block,
        f"USER REQUEST: {query}\n\n",
        instruction,
    ])

    # Workflow mode uses a dedicated system prompt with a concrete sprint-plan
    # example (e-ticaret domain) so llama3.2 has a format anchor.
    # Non-workflow mode keeps the analytical SM prompt.
    system_prompt = (
        _SM_WORKFLOW_SYSTEM_PROMPT if wf_step == "scrum_master"
        else _SM_LLM_SYSTEM_PROMPT
    )

    base_messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user",   "content": user_message},
    ]

    logger.debug("scrum-llm: intent=%r wf_step=%r query=%r", intent, wf_step, query[:80])

    # 7. LLM call
    draft = _sm_chat(base_messages)

    # 8. Belt-and-suspenders: strip any leaked developer-default role labels.
    # llama3.2 may ignore the prohibition in the system prompt — we catch it here
    # regardless of what the model produces.  Only applied in workflow mode where
    # role labels must be specific (backend/frontend/fullstack-developer).
    if wf_step == "scrum_master":
        draft = re.sub(r"\bdeveloper[-\s]default\b", "fullstack-developer", draft, flags=re.I)

    # 9. Safety gates (C1 + C4) — same as deterministic path
    return _apply_safety_gates(task, draft)


# ─────────────────────────────────────────────────────────────────────────────
#  Public entry point
# ─────────────────────────────────────────────────────────────────────────────

def run_scrum_master_pipeline(task: AgentTask) -> AgentResponse:
    """
    Execute the hybrid Scrum Master pipeline.

    Routing decision
    ────────────────
    workflow_step == "scrum_master"  →  LLM sprint_planning path (always)
                                        Bypasses keyword detection — agile_workflow
                                        already built an enriched prompt with PO output;
                                        the SM's only job here is sprint planning.
    intent in _LLM_INTENTS           →  LLM-augmented path (_run_llm_augmented)
    all other intents                →  Deterministic rule path (ScrumMasterAgent)

    Both paths apply C1 + C4 safety gates before emitting.
    """
    query       = task.masked_input
    task_ctx    = task.context or {}
    workflow_step = task_ctx.get("workflow_step", "")

    # ── Workflow fast-path: always plan the sprint when called from agile_workflow
    if workflow_step == "scrum_master":
        # Clear stale tasks and backlog from previous sessions before planning.
        # sprint_state.json may contain unrelated T-001/T-002 tasks from prior
        # runs — these must not pollute the new project's sprint plan.
        _SPRINT_STATE.reset_for_workflow()
        return _run_llm_augmented(task, query, "sprint_planning")

    intent = _agent.detect_intent(query)

    # ── Deterministic path ────────────────────────────────────────────────────
    if intent not in _LLM_INTENTS:
        response = _agent.handle_query(query)
        return _apply_safety_gates(task, response)

    # ── LLM-augmented path ────────────────────────────────────────────────────
    return _run_llm_augmented(task, query, intent)
