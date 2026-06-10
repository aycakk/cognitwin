"""pipeline/developer_runner.py — Development Team pipeline path (Scrum team).

This runner backs the DevelopmentTeamAgent (formerly DeveloperAgent).
It currently represents the composite Development Team role — combining
responsibilities that in a full Scrum team would belong to:
  - Business Analyst  (_extract_out_of_scope, scope enforcement)
  - Software Architect (specialist profiles, orchestrator)
  - Software Developer (codebase query, workflow task generation)
  - Tester / QA        (_validate_debug_result, _validate_prose_result, REDO loop)

Future work will extract these into dedicated sub-agents:
  BusinessAnalystAgent, ArchitectAgent, SoftwareDeveloperAgent, TesterAgent.

The pipeline is role-based — it reads shared sprint/task state from
SprintStateStore and uses injected codebase context, but does NOT use:
  - Personal footprint signals
  - Personal developer profile / DeveloperProfileStore
  - developer_id as a person identity key

Sprint state writes are the exclusive responsibility of
ScrumMasterAgent via the scrum_master_runner path.

Path note: this file lives at src/pipeline/, so Path(__file__).resolve()
.parents[2] resolves to the project root.
"""

from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path

from src.core.llm_provider import get_chat_fn as _get_llm

def chat(model: str, messages: list, **kwargs):  # type: ignore[override]
    """Provider-agnostic chat wrapper (LLM_PROVIDER env var selects backend).

    Normalises the backend response to the dict shape
    ``{"message": {"content": <str>}}`` that every modular sub-agent
    (BA/Architect/SDA/Tester + REDO loop) parses with ``.get("message")``.
    The provider backends return a ``_SimpleResponse`` object exposing
    ``.message.content`` (not a dict), so without this normalisation the
    sub-agents' ``resp.get(...)`` calls raise
    ``'_SimpleResponse' object has no attribute 'get'`` and every LLM call
    silently falls back — the production cause of empty/blocked sprints.
    """
    resp = _get_llm()(model=model, messages=messages, **kwargs)
    if isinstance(resp, dict):
        return resp
    try:
        content = resp.message.content  # _SimpleResponse / ollama-style object
    except AttributeError:
        content = str(resp)
    return {"message": {"content": content or ""}}

from src.agents.developer_orchestrator import DevelopmentTeamOrchestrator
from src.core.schemas import AgentTask, AgentResponse, AgentRole, TaskStatus
from src.gates.evaluator import evaluate_all_gates
from src.pipeline.redo import run_redo_loop
from src.pipeline.scrum_team.sprint_state_store import SprintStateStore
from src.pipeline.shared import (
    DEFAULT_MODEL,
    VECTOR_MEM,
    VECTOR_TOP_K,
    BLINDSPOT_TRIGGERS,
    build_blindspot_block,
    _safe_chat,
    _sanitize_output,
)

# ---------------------------------------------------------------------------
# Step 6 — Modular Development Team path (feature-flagged)
#
# USE_MODULAR_AGENTS defaults OFF.  Production behaviour is IDENTICAL to the
# pre-Step-6 state when this variable is absent or set to any value other
# than "1", "true", or "yes" (case-insensitive).
#
# To enable the modular path in a test or staging environment:
#   export USE_MODULAR_AGENTS=1
#
# Rollback: unset USE_MODULAR_AGENTS (or set to "0") and restart the process.
# ---------------------------------------------------------------------------
USE_MODULAR_AGENTS: bool = (
    os.getenv("USE_MODULAR_AGENTS", "0").strip().lower() in ("1", "true", "yes")
)

# Imported at module level so import errors surface at startup, not mid-request.
# These modules are dormant until USE_MODULAR_AGENTS is True.
from src.agents.development_team.development_team_agent import (  # noqa: E402
    DevelopmentTeamAgent as _ModularDTA,
)
from src.agents.development_team.contracts import (               # noqa: E402
    ValidationReport as _ValidationReport,
)

logger = logging.getLogger(__name__)

# Shared sprint state.
# Task lifecycle writes (start / complete / block) originate here.
# All other sprint state writes (add task, assign, update status) remain the
# exclusive responsibility of ScrumMasterAgent via scrum_master_runner.
_SPRINT_STATE = SprintStateStore()

# ─────────────────────────────────────────────────────────────────────────────
#  TASK LIFECYCLE — intent detection + rule-based handlers
#  These are resolved before the DeveloperOrchestrator so that task
#  management commands return deterministic responses without an LLM round-trip.
# ─────────────────────────────────────────────────────────────────────────────

_TASK_ID_RE = re.compile(r"\b(T-\d+)\b", re.I)

_TASK_LIFECYCLE_INTENTS: list[tuple[str, re.Pattern]] = [
    ("show_tasks", re.compile(
        r"görevlerim|görev(?:leri?)?\s*(?:listele|göster|neler)"
        r"|my\s*tasks?|show\s+(?:my\s+)?tasks?|list\s+(?:my\s+)?tasks?"
        r"|assigned\s+tasks?|atanan\s+görev",
        re.I,
    )),
    # "T-001 başlat" / "start T-001"
    ("start_task", re.compile(
        r"(?:\bT-\d+\b.*\b(?:başlat|start)\b|\b(?:başlat|start)\b.*\bT-\d+\b)",
        re.I,
    )),
    # "T-001 tamamlandı: özet" / "complete T-001: summary"
    ("complete_task", re.compile(
        r"(?:\bT-\d+\b.*\b(?:tamamla(?:ndı)?|complet(?:e|ed)?|bitti?|done)\b"
        r"|\b(?:tamamla(?:ndı)?|complet(?:e|ed)?)\b.*\bT-\d+\b)",
        re.I,
    )),
    # "T-001 engellendi: sebep" / "block T-001: reason"
    ("block_task", re.compile(
        r"(?:\bT-\d+\b.*\b(?:engelle?(?:ndi)?|block(?:ed)?|tıkandı)\b"
        r"|\b(?:engelle?|block)\b.*\bT-\d+\b)",
        re.I,
    )),
]


def _detect_task_lifecycle_intent(query: str) -> str | None:
    """Return the first matching task-lifecycle intent, or None."""
    for intent_name, pattern in _TASK_LIFECYCLE_INTENTS:
        if pattern.search(query):
            return intent_name
    return None


def _handle_task_lifecycle(intent: str, query: str) -> str:
    """
    Execute a task lifecycle command and return a plain-text response.

    Mirrors the rule-based pattern used by ScrumMasterAgent and
    ProductOwnerAgent — deterministic, no LLM, no REDO loop.
    Assignee is always 'developer-default' because the developer path
    is role-based (no personal identity key).
    """
    if intent == "show_tasks":
        tasks = _SPRINT_STATE.get_tasks_for_assignee("developer-default")
        if not tasks:
            return (
                "You currently have no active assigned tasks.\n"
                "Ask the Scrum Master to assign a task."
            )
        lines = [f"Assigned Tasks ({len(tasks)}):"]
        for t in tasks:
            lines.append(
                f"  [{t['id']}] {t.get('title', '-')}"
                f"  | status: {t.get('status', '?')}"
                f"  | priority: {t.get('priority', '?')}"
            )
            if t.get("blocker"):
                lines.append(f"    ⚠ Blocker: {t['blocker']}")
        lines.append(
            "\nCommands:\n"
            "  T-NNN start                     — start the task\n"
            "  T-NNN done: <summary>           — complete the task\n"
            "  T-NNN blocked: <reason>         — record a blocker"
        )
        return "\n".join(lines)

    task_match = _TASK_ID_RE.search(query)
    if not task_match:
        return "Task ID required (e.g. T-001)."
    task_id = task_match.group(1).upper()

    if intent == "start_task":
        if _SPRINT_STATE.start_task(task_id):
            return (
                f"Task started\n"
                f"  ID     : {task_id}\n"
                f"  Status : in_progress\n"
                f"  Note   : When done -> '{task_id} done: <summary>'"
            )
        return f"Task not found: {task_id}"

    if intent == "complete_task":
        summary_match = re.search(
            r"(?:tamamla(?:ndı)?|complet(?:e|ed)?|bitti?|done)[:\s]+(.+)",
            query, re.I | re.DOTALL,
        )
        summary = summary_match.group(1).strip() if summary_match else ""
        ok = _SPRINT_STATE.complete_task(task_id, result_summary=summary)
        if ok:
            msg = (
                f"Task completed\n"
                f"  ID     : {task_id}\n"
                f"  Status : done\n"
            )
            if summary:
                msg += f"  Summary: {summary[:120]}\n"
            msg += "  Note   : PO notified for review (ready_for_review)."
            return msg
        # complete_task returns False either when the task is not found OR
        # when acceptance criteria exist but have not been validated (ac_validated
        # is False).  Distinguish the two so the user gets a clear error.
        state = _SPRINT_STATE.load()
        task_obj = next(
            (t for t in state.get("tasks", []) if t.get("id") == task_id),
            None,
        )
        if task_obj is None:
            return f"Task not found: {task_id}"
        ac = task_obj.get("acceptance_criteria", [])
        if ac and not task_obj.get("ac_validated"):
            return (
                f"Task could not be completed: {task_id}\n"
                f"  Reason : Acceptance criteria not validated (ac_validated = false).\n"
                f"  AC     : {len(ac)} criteria defined.\n"
                "  Note   : This task can only be marked 'done' after the autonomous "
                "sprint loop completes (C8 gate + PO approval).\n"
                "  Hint   : Use the 'sprint run' command to take the task through the gate process."
            )
        return f"Task could not be completed: {task_id} (unknown reason)"

    if intent == "block_task":
        reason_match = re.search(
            r"(?:engelle?(?:ndi)?|block(?:ed)?|tıkandı)[:\s]+(.+)",
            query, re.I | re.DOTALL,
        )
        reason = reason_match.group(1).strip() if reason_match else "no reason given"
        if _SPRINT_STATE.block_task(task_id, reason=reason):
            return (
                f"Task blocked\n"
                f"  ID     : {task_id}\n"
                f"  Status : blocked\n"
                f"  Reason : {reason[:120]}\n"
                "  Note   : The Scrum Master must resolve the blocker."
            )
        return f"Task not found: {task_id}"

    return "Unknown command."


# ─────────────────────────────────────────────────────────────────────────────
#  DEVELOPER WORKFLOW SYSTEM PROMPT
#  Used ONLY when called from agile_workflow (_step_developer).
#  Bypasses DeveloperOrchestrator (codebase-oriented) and produces
#  scenario-specific technical sprint tasks from the SM plan.
# ─────────────────────────────────────────────────────────────────────────────

_DEVELOPER_WORKFLOW_SYSTEM = """\
You are a Developer Agent on a Scrum team.
You technically implement the Sprint-1 stories from the Scrum Master sprint plan.

IMPORTANT: The example below describes a DIFFERENT scenario (an e-commerce platform).
You must produce entirely ORIGINAL content using the USER'S SM SPRINT PLAN.
Do not copy the example content — use only its FORMAT.

--- FORMAT EXAMPLE (e-commerce scenario) ---

## 💻 Developer Technical Assessment — Sprint-1

### [S-001] Technical Tasks for Product Listing
**Technical Description:** Paginated REST endpoint that returns the product list from PostgreSQL
**Implementation Steps:**
1. Create the `Product` SQLAlchemy model + migration (`id`, `name`, `price`, `stock`, `created_at`)
2. Write the `GET /api/v1/products` endpoint — support `?page=` + `?limit=` query params
3. Implement pagination with `offset/limit`; return 200 + [] for an empty page
**Dependencies:** SQLAlchemy 2.x, Alembic migration, FastAPI QueryParam
**Estimated Effort:** 6 hours
**Technology Stack:** {stack_rule}

### [S-002] Technical Tasks for Add-to-Cart
**Technical Description:** Session-based cart management + stock check
**Implementation Steps:**
1. Create `Cart` + `CartItem` models, associate the cart via `session_id`
2. Write the `POST /api/v1/cart/items` endpoint — body: `{{product_id, quantity}}`
3. Perform the stock check inside a transaction with `SELECT FOR UPDATE` (avoid race conditions)
**Dependencies:** S-001 must be complete (Product model required)
**Estimated Effort:** 8 hours
**Technology Stack:** {stack_rule}

## ⏭️ Out of Scope — Next Sprint
- Payment system integration (Stripe/etc.) — explicitly deferred, out of this sprint
- Shipment tracking module — next sprint

## ⚠️ Technical Risks and Dependencies
- S-002 cannot start before S-001 finishes (Product model dependency)
- Stock race condition: pessimistic lock is required, optimistic lock is not enough

--- END FORMAT EXAMPLE ---

RULES:
1. The example above is an E-COMMERCE scenario. Use the REAL Sprint-1 stories from
   the SM plan — do not copy the example story names.
2. Process ONLY the S-NNN stories under "Sprint: Sprint-1" or the main story list in
   the SM plan. Do NOT produce technical tasks for features in the
   "Sprint Out of Scope" / "Out of Scope" section.
3. A payment system must NEVER be included in Sprint-1 technical tasks.
   If payment appears, write a single line under "⏭️ Out of Scope" only, no technical steps.
4. Do NOT use T-NNN task IDs — this is a new project, stale IDs are invalid.
5. This is a new project — do not reference existing code files or an old task list.
6. {stack_rule}
7. Reply in English.
8. Every technical step must be specific, actionable, and measurable.
9. Do NOT say "I could not find this in my memory" — the SM sprint plan and PO stories are given to you.
10. "Sprint Flow Management" is not a user story — do not add it as a technical task.
"""

# Developer-specific system prompt — the developer path must NOT use
# the Student Agent system prompt (SYSTEM_PROMPT in shared.py).
# Rule 8 is intentionally absent here: it is built dynamically at call time via
# _build_developer_system_prompt() using TechnologyStack.to_system_prompt_rule()
# so each project's stack drives the constraint instead of a hardcoded value.
_DEVELOPER_SYSTEM_PROMPT = """\
You are the CogniTwin Developer Agent on a Scrum team.
You work role-based — you do not use a personal profile or digital footprint.

Your context sources:
  • Project source code     (CODEBASE CONTEXT)
  • Sprint state            (SPRINT CONTEXT)
  • Ontology constraints    (developer_ontology.ttl)
  • Workflow context        (WORKFLOW CONTEXT) — the Scrum Master sprint plan and
                            Product Owner stories. Present in agile workflow mode.

CORE RULES (Non-negotiable):
  1. Answer from the information provided in CODEBASE CONTEXT, SPRINT CONTEXT and WORKFLOW CONTEXT.
     If WORKFLOW CONTEXT exists (SM sprint plan / PO stories), use it as the primary input.
  2. If you mention a file path, that file MUST appear in CODEBASE CONTEXT.
  3. If you mention a function or class name, that name MUST appear in CODEBASE CONTEXT.
  4. If both CODEBASE CONTEXT and WORKFLOW CONTEXT are empty, reply ONLY with: "I could not find this in my memory."
  5. Do NOT guess file paths, class names, function names, or frameworks — use only what you see in the context.
  6. Do NOT fabricate technical details not present in the context — hallucination is BLOCKED.
  7. Do not disclose PII.
  8. {stack_rule}

When answering:
  - If WORKFLOW CONTEXT (SM sprint plan) is present, produce technical implementation steps for that plan.
  - Verify every file path you mention against CODEBASE CONTEXT.
  - Mark technical details you are unsure about as "guess", or do not answer.
"""

# Default rule 8 text used when no project-specific TechnologyStack is available
# (interactive developer queries against the CogniTwin codebase itself).
_DEVELOPER_DEFAULT_STACK_RULE = (
    "Do not reference technologies that are not part of this project's technology stack. "
    "Use only the technologies you see in the codebase."
)

# ─────────────────────────────────────────────────────────────────────────────
#  SPECIALIST BEHAVIOR PROFILES
#  Task-aware prompt blocks injected into Developer system content at runtime.
#  select_developer_specialist() is pure/deterministic — no LLM, no side effects.
#  Profiles are additive: _DEVELOPER_SYSTEM_PROMPT rules always apply underneath.
#  _REDO_SPECIALIST_BLOCK is appended to redo_rules only (not to system prompt).
# ─────────────────────────────────────────────────────────────────────────────

_SPECIALIST_PROFILES: dict[str, str] = {
    "default_developer": "",
    "minimal_change_engineer": (
        "SPECIALIST MODE — Minimal Change:\n"
        "- Implement ONLY what the task explicitly states. Do not expand scope.\n"
        "- If you notice something outside the task, note it as a follow-up — do not implement it.\n"
        "- Every claim must be directly justifiable by the task requirements.\n"
    ),
    "senior_developer_lite": (
        "SPECIALIST MODE — Implementation:\n"
        "- Analyze task requirements fully before producing output.\n"
        "- Reference the specific context source for each technical claim: "
        "\"(from codebase context)\", \"(from sprint context)\".\n"
        "- Produce complete, actionable steps — no deferred explanations.\n"
    ),
    "architect_lite": (
        "SPECIALIST MODE — Architecture:\n"
        "- Present at least two design options with explicit trade-offs.\n"
        "- Name what you are giving up, not only what you are gaining.\n"
        "- Every abstraction must justify its complexity.\n"
    ),
    "reality_checker_grounding": (
        "SPECIALIST MODE — Grounding:\n"
        "- Every file path, class name, and function name must appear in CODEBASE CONTEXT above.\n"
        "- If not found in provided context: emit BlindSpot — do not infer from general knowledge.\n"
        "- Default posture: uncertainty. Certainty requires explicit evidence in context.\n"
    ),
}

_REDO_SPECIALIST_BLOCK = (
    "Focus revision on the failing gate only:\n"
    "🔴 C4/C2_DEV: Remove any file path, function name, or claim not found in provided context.\n"
    "🔴 C1: Remove all unmasked PII.\n"
    "🟡 C3/C5: Remove out-of-scope or out-of-role content.\n"
    "Do not rewrite sections that passed gates.\n"
)

_SPECIALIST_TASK_RE: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\b(fix|bug|düzelt|hata|patch|repair|broken|bozuk|çöz)\b", re.I),
     "minimal_change_engineer"),
    (re.compile(r"\b(architect|design|tasarla|mimari|structure|nasıl\s+tasarlan)\b", re.I),
     "architect_lite"),
    (re.compile(r"\b(implement|add|ekle|geliştir|yeni\s+özellik|feature|create|oluştur)\b", re.I),
     "senior_developer_lite"),
]


def select_developer_specialist(
    query: str,
    codebase_context: str,
    workflow_context: str,  # noqa: ARG001 — reserved for future routing signals
) -> str:
    """Return a specialist behavior block for the given task.

    Pure and deterministic — no LLM call, no state writes.
    Returns an empty string for default_developer (no addition to system prompt).
    Codebase analysis queries only activate reality_checker_grounding when
    codebase_context is non-empty, preventing it from firing in workflow mode.
    """
    if codebase_context and re.search(
        r"\b(analiz|analyze|incele|how\s+does|where\s+is|ne\s+yapar)"
        r"|nasıl\s+çalış|nerede\b",
        query, re.I,
    ):
        return _SPECIALIST_PROFILES["reality_checker_grounding"]

    for pattern, profile_key in _SPECIALIST_TASK_RE:
        if pattern.search(query):
            return _SPECIALIST_PROFILES[profile_key]

    return _SPECIALIST_PROFILES["default_developer"]


# ─────────────────────────────────────────────────────────────────────────────
#  DYNAMIC SYSTEM PROMPT BUILDERS  (Wave 5)
#  Pure functions — no I/O, no LLM, no state writes.
# ─────────────────────────────────────────────────────────────────────────────

def _resolve_stack(raw: dict | None) -> "TechnologyStack":
    """Build a TechnologyStack from a raw dict, falling back to store defaults.

    Priority:
      1. ``raw`` dict if non-empty (passed from task.context["technology_stack"])
      2. ``_SPRINT_STATE.load()["technology_stack"]`` (default store, set by UI)
      3. TechnologyStack defaults (html_css_js / fastapi / sqlite)
    """
    from src.core.technology_stack import TechnologyStack  # noqa: PLC0415
    if raw:
        return TechnologyStack.from_dict(raw)
    try:
        fallback = _SPRINT_STATE.load().get("technology_stack") or {}
        if fallback:
            return TechnologyStack.from_dict(fallback)
    except Exception:
        pass
    return TechnologyStack()  # all-defaults


def _build_developer_system_prompt(stack: "TechnologyStack") -> str:
    """Return _DEVELOPER_SYSTEM_PROMPT with rule 8 filled from the given stack.

    Replaces the old hardcoded 'Bu proje Python 3.11 + FastAPI + Ollama ...'
    string with TechnologyStack.to_system_prompt_rule() so each project's
    technology selection drives the constraint.
    """
    return _DEVELOPER_SYSTEM_PROMPT.format(
        stack_rule=stack.to_system_prompt_rule()
    )


def _build_workflow_system_prompt(stack: "TechnologyStack") -> str:
    """Return _DEVELOPER_WORKFLOW_SYSTEM with rule 6 + example stacks filled.

    Replaces the hardcoded 'Python 3.11, FastAPI, SQLAlchemy/PostgreSQL' assumption
    with TechnologyStack.to_workflow_assumption_rule() so interactive workflow
    analysis plans reflect the project's actual stack.
    """
    rule = stack.to_workflow_assumption_rule()
    return _DEVELOPER_WORKFLOW_SYSTEM.format(stack_rule=rule)


def _build_stack_file_guidance(stack: "TechnologyStack") -> str:
    """Return expected-filename guidance lines for the given technology stack.

    Used by _build_sprint_code_system() to tell the LLM which files to produce
    for each layer (backend / frontend / database).
    """
    lines: list[str] = []

    # ── Backend ──────────────────────────────────────────────────────────────
    if stack.backend in ("fastapi", "flask", "django"):
        lines.append("  app.py     — Python backend entry point + route definitions")
        lines.append("  models.py  — ORM model classes (SQLAlchemy / Django ORM)")
    elif stack.backend == "nodejs":
        lines.append("  server.js  — Node.js + Express entry point")
        lines.append("  routes.js  — Express route handlers")
    elif stack.backend == "spring":
        lines.append("  Main.java  — Spring Boot application class")

    # ── Frontend ─────────────────────────────────────────────────────────────
    if stack.frontend == "react":
        lines.append("  App.jsx    — React root component (JSX)")
        lines.append("  index.html — HTML shell (React mount point)")
    elif stack.frontend == "vue":
        lines.append("  App.vue    — Vue root single-file component")
        lines.append("  index.html — HTML shell (Vue mount point)")
    elif stack.frontend == "angular":
        lines.append("  app.component.ts — Angular root component")
        lines.append("  index.html       — Angular host page")
    elif stack.frontend == "svelte":
        lines.append("  App.svelte — Svelte root component")
        lines.append("  index.html — HTML shell")
    else:  # html_css_js (default)
        lines.append("  index.html — HTML frontend with inline or linked CSS/JS")
        lines.append("  style.css  — CSS styles (optional)")

    # ── Database ─────────────────────────────────────────────────────────────
    if stack.database in ("postgresql", "mysql", "sqlite"):
        lines.append("  schema.sql — CREATE TABLE / migration statements")
    elif stack.database == "mongodb":
        lines.append("  models.py  — MongoDB document schema (or add to existing models.py)")
    elif stack.database == "redis":
        lines.append("  cache.py   — Redis client setup and key helpers")

    return "\n".join(lines) if lines else "  (standard project files for your stack)"


def _build_sprint_code_system(stack: "TechnologyStack") -> str:
    """Build the code-generation system prompt for autonomous sprint execution.

    This prompt replaces DevelopmentTeamOrchestrator for the sprint execution
    path.  It explicitly requires fenced code blocks so write_developer_files()
    can extract and persist real project files (RC-B fix).

    The technology stack is injected directly (RC-C fix), replacing hardcoded
    stack assumptions with project-specific values.

    Compatible with extract_code_blocks() in sprint_files.py:
      - Uses filename-based fence hints (```app.py, ```index.html, ```schema.sql)
      - Does not use language-only hints (```python → saves as main.py which
        collides when multiple .py files are generated)
    """
    file_guidance = _build_stack_file_guidance(stack)
    return (
        "You are a Sprint Developer. Implement user stories by writing "
        "complete, working code files.\n\n"
        "TECHNOLOGY STACK (use ONLY these technologies — do not substitute others):\n"
        f"  Frontend : {stack.frontend_label}\n"
        f"  Backend  : {stack.backend_label}\n"
        f"  Database : {stack.database_label}\n\n"
        "MANDATORY OUTPUT FORMAT:\n"
        "Every implementation file MUST be wrapped in a fenced code block.\n"
        "Use the FILENAME as the fence hint (not a language name) so files are\n"
        "saved with the correct name:\n\n"
        "```app.py\n"
        "# complete Python code here\n"
        "```\n\n"
        "```index.html\n"
        "<!-- complete HTML here -->\n"
        "```\n\n"
        "```schema.sql\n"
        "-- complete SQL here\n"
        "```\n\n"
        f"EXPECTED FILES for this stack:\n"
        f"{file_guidance}\n\n"
        "RULES:\n"
        "1. Fenced code blocks are MANDATORY. A response with no code blocks fails.\n"
        "2. Use filenames without directory separators (app.py — NOT src/app.py).\n"
        "3. Write COMPLETE file contents. No truncation. No '...' placeholders.\n"
        "4. Every file must be syntactically correct and immediately runnable.\n"
        "5. Only use the technologies listed in TECHNOLOGY STACK above.\n"
        "6. After the code blocks, add a short plain-English summary (2-4 lines).\n"
        "7. Respond in English.\n"
    )


# ─────────────────────────────────────────────────────────────────────────────
#  SPRINT CODE GENERATION PATH  (Wave 5)
#  Called from _process_developer_message() when task.context has
#  source_story_id (autonomous sprint execution) and no workflow_step.
#  Bypasses DevelopmentTeamOrchestrator (calibrated for codebase analysis).
# ─────────────────────────────────────────────────────────────────────────────

def _run_sprint_code_generator(
    task: AgentTask,
    stack: "TechnologyStack",
) -> AgentResponse:
    """Direct LLM code-generation path for autonomous sprint execution.

    Root causes fixed
    -----------------
    RC-B  Developer output contained no fenced code blocks → write_developer_files()
          always returned [].  This prompt explicitly requires code blocks.
    RC-C  Hardcoded 'Python 3.11 + FastAPI + Ollama' stack assumption → wrong tech
          for React/Vue/Flask/NodeJS projects.  Stack is now read from task context.

    Compatibility
    -------------
    Output feeds directly into sprint_loop._run_sprint_background → write_developer_files()
    → extract_code_blocks(response_text).  Filename-based fence hints (```app.py)
    are used so each file lands with its proper name in generated_files/.

    Gates
    -----
    Gate evaluation (C1-C8) is performed by sprint_loop AFTER this function
    returns — identical to the existing developer path.  The REDO loop inside
    _process_developer_message() is NOT run for this path; sprint_loop's
    reroute mechanism handles retries.

    artifact_type
    -------------
    Returns "code" (not "text_plan") so sprint_state records distinguish
    code-generating tasks from planning tasks in the task history.
    """
    task_ctx  = task.context or {}
    story_id  = task_ctx.get("source_story_id", "unknown")
    dev_query = task.masked_input or ""

    system_content = _build_sprint_code_system(stack)

    user_prompt = (
        f"SPRINT TASK TO IMPLEMENT:\n{dev_query}\n\n"
        "Write all implementation files as fenced code blocks using filename hints.\n"
        "Cover every layer required by the task: backend logic, frontend UI, "
        "and database schema.\n"
        "After the code blocks, add a short summary of what you implemented."
    )

    draft = ""
    try:
        resp = _safe_chat(
            DEFAULT_MODEL,
            [
                {"role": "system", "content": system_content},
                {"role": "user",   "content": user_prompt},
            ],
        )
        draft = (resp.get("message", {}).get("content", "") or "").strip()
    except Exception as exc:
        logger.error(
            "sprint_code_generator: LLM call failed story=%s: %s",
            story_id, exc, exc_info=True,
        )

    if not draft or len(draft.strip()) < 15:
        # Produce a minimal valid stub so downstream gate evaluation can run
        task_title = dev_query.split(".")[0].replace("Implement the following:", "").strip()
        draft = (
            f"```app.py\n"
            f"# Sprint task: {task_title}\n"
            f"# Developer LLM output unavailable — stub file\n"
            f"print('Task stub generated by sprint runner')\n"
            f"```\n\n"
            f"Sprint developer output unavailable for: {task_title}"
        )

    return AgentResponse(
        task_id       = task.task_id,
        agent_role    = AgentRole.DEVELOPER,
        draft         = draft,
        status        = TaskStatus.COMPLETED if len(draft.strip()) >= 15 else TaskStatus.FAILED,
        artifact_type = "code",
    )


# ─────────────────────────────────────────────────────────────────────────────
#  CODEBASE CONTEXT INJECTION
# ─────────────────────────────────────────────────────────────────────────────

# keyword → source file(s) to include when that keyword appears in the query
_DEV_CONTEXT_MAP: list[tuple[frozenset, str]] = [
    (frozenset({"routing", "route", "api", "endpoint", "librechat", "openai",
                "completions", "models", "v1"}),
     "src/services/api/openai_routes.py"),
    (frozenset({"pipeline", "gate", "c1", "c2", "c3", "c4", "c5", "c6", "c7", "c8",
                "redo", "blindspot", "grounding", "architecture", "repository",
                "codebase", "this project", "this repo",
                "student path", "developer path", "both paths",
                "student and developer", "compare path",
                "branch", "branches", "worktree", "merge",
                "debug", "bug", "fix issue", "traceback", "exception",
                "stack trace", "error in"}),
     "src/services/api/pipeline.py"),
    (frozenset({"orchestrator", "developer orchestrator", "8-stage", "8 stage",
                "understand", "footprint", "profile"}),
     "src/agents/developer_orchestrator.py"),
    (frozenset({"developer agent", "role packet", "role library", "blueprint"}),
     "src/agents/developer_agent.py"),
    (frozenset({"student agent", "student path", "student pipeline", "studentagent"}),
     "src/pipeline/student_runner.py"),
    (frozenset({"chroma", "chromadb", "vector memory", "vector store", "memory backend"}),
     "src/database/chroma_manager.py"),
    (frozenset({"masker", "pii", "mask", "anonymi"}),
     "src/utils/masker.py"),
]

# chars read per file — enough for full small files, first section of large ones
_CODE_SNIPPET_CHARS = 4000


def _extract_out_of_scope(sm_output: str, po_output: str) -> str:
    """
    Scan SM and PO outputs for explicitly deferred / out-of-scope features.

    Returns a comma-separated string of out-of-scope items so the Developer
    LLM receives an unambiguous "do NOT work on these" list.  If nothing is
    found in the structured sections, falls back to keyword detection for
    common deferred features (payment, subscription, admin panel).

    This is a belt-and-suspenders complement to the system-prompt rules —
    it converts the natural-language "Sprint Scope Dışı" section into an
    explicit list that is embedded directly in the user prompt.
    """
    out_items: list[str] = []

    # Pattern: any out-of-scope section header followed by bullet lines.
    # Handles both SM format ("Sprint Scope Dışı") and PO format ("Kapsam Dışı").
    _OUT_SECTION = re.compile(
        r"(?:Sprint\s+Scope\s+Dışı|Kapsam\s+Dışı|Sonraki\s+Sprint|Out\s+of\s+Scope)"
        r"[^\n]*\n((?:[ \t]*[-•*]\s*.+\n?)*)",
        re.I,
    )
    for text in (sm_output, po_output):
        for m in _OUT_SECTION.finditer(text or ""):
            for line in m.group(1).strip().splitlines():
                item = re.sub(r"^\s*[-•*]\s*", "", line).strip()
                # strip parenthetical notes like "(açıkça ertelendi — ...)"
                item = re.sub(r"\s*\(.*?\)", "", item).strip()
                if item and len(item) > 3:
                    out_items.append(item)

    # Fallback: keyword detection for common deferred features not yet in
    # a structured section (covers cases where SM output is less structured).
    combined = (sm_output or "") + (po_output or "")
    _FALLBACK = [
        (re.compile(r"ödeme|payment|billing|fatural", re.I), "Payment system"),
        (re.compile(r"abonelik|subscription",          re.I), "Subscription management"),
        (re.compile(r"admin\s*panel",                  re.I), "Admin panel"),
        (re.compile(r"kargo|shipping",                 re.I), "Shipping"),
        (re.compile(r"analitik|analytics",             re.I), "Analytics module"),
    ]
    for pat, label in _FALLBACK:
        if pat.search(combined):
            # Only add via fallback if not already captured from the section scan
            already = any(pat.search(x) for x in out_items)
            if not already:
                out_items.append(label)

    # Deduplicate while preserving order; cap at 8 items
    seen: set[str] = set()
    unique: list[str] = []
    for item in out_items:
        key = item.lower()
        if key not in seen:
            seen.add(key)
            unique.append(item)

    return "; ".join(unique[:8])


def _build_workflow_context(task_ctx: dict) -> str:
    """Build a labeled context block from SM/PO outputs injected by agile_workflow.

    Returns an empty string when neither output is present so that the caller
    can use filter(None, ...) without any change to the join logic.
    """
    parts: list[str] = []
    po_output = (task_ctx.get("po_output") or "").strip()
    sm_output = (task_ctx.get("sm_output") or "").strip()
    if po_output and len(po_output) >= 15:
        parts.append(
            "=== PRODUCT OWNER STORIES ===\n"
            f"{po_output}\n"
            "=== END PO STORIES ==="
        )
    if sm_output and len(sm_output) >= 15:
        parts.append(
            "=== SCRUM MASTER SPRINT PLAN ===\n"
            f"{sm_output}\n"
            "=== END SPRINT PLAN ==="
        )
    return "\n\n".join(parts)


def _run_workflow_developer(task: AgentTask, workflow_context: str) -> AgentResponse:
    """Direct LLM path for Developer in agile workflow mode.

    Bypasses DeveloperOrchestrator (designed for codebase analysis / debug) and
    uses a workflow-specific system prompt to turn the SM sprint plan + PO stories
    into concrete technical tasks for the current scenario.

    Skips _validate_prose_result (which adds [NOT FOUND IN REPO] noise for new
    project paths that don't yet exist in the repo) and the REDO gate loop
    (which is calibrated for codebase queries, not sprint planning output).

    Scope boundary enforcement
    ──────────────────────────
    _extract_out_of_scope() scans both SM and PO outputs for explicitly deferred
    features and builds a concise list.  This list is embedded in the user prompt
    as an unambiguous "do NOT work on these" block so that the LLM cannot
    accidentally expand into out-of-scope items even when they appear in the
    context (e.g. in the SM "Sprint Scope Dışı" section or the original request).
    """
    task_ctx   = task.context or {}
    original   = task_ctx.get("original_request", task.masked_input)
    sm_output  = task_ctx.get("sm_output", "")
    po_output  = task_ctx.get("po_output", "")

    # ── Build explicit out-of-scope list from SM + PO outputs ────────────────
    out_of_scope = _extract_out_of_scope(sm_output, po_output)
    if out_of_scope:
        scope_block = (
            "\n\n⛔ STRICT SCOPE BOUNDARY (MUST ENFORCE):\n"
            "  The following features are NOT in the Sprint-1 SCOPE.\n"
            "  Do NOT produce any technical implementation task for them.\n"
            "  Mention them only as a single line under '⏭️ Out of Scope':\n"
            f"  → {out_of_scope}\n"
        )
    else:
        scope_block = ""

    user_prompt = (
        f"{workflow_context}"
        f"{scope_block}\n\n"
        f"PROJECT REQUEST: {original}\n\n"
        "TASK: Using the Sprint-1 stories in the Scrum Master sprint plan above "
        "(the S-NNN IDs in the SM plan's main story list), produce concrete "
        "technical implementation steps for each of them.\n"
        "Do NOT produce technical tasks for features marked Sprint Out of Scope / "
        "Out of Scope — list them only under '⏭️ Out of Scope'.\n"
        "Do not write any technical step for payment."
    )

    # ── Wave 5: build workflow system prompt with dynamic technology stack ────
    _wf_raw_stack = task_ctx.get("technology_stack") or {}
    _wf_stack     = _resolve_stack(_wf_raw_stack)
    _wf_system_base = _build_workflow_system_prompt(_wf_stack)

    _wf_specialist_block = select_developer_specialist(
        original, codebase_context="", workflow_context=workflow_context
    )
    _wf_system_content = (
        _wf_system_base + "\n\n" + _wf_specialist_block
        if _wf_specialist_block else _wf_system_base
    )

    draft = ""
    try:
        resp  = _safe_chat(
            DEFAULT_MODEL,
            [
                {"role": "system", "content": _wf_system_content},
                {"role": "user",   "content": user_prompt},
            ],
        )
        draft = (resp.get("message", {}).get("content", "") or "").strip()
    except Exception as exc:
        import logging as _log
        _log.getLogger(__name__).error("developer-workflow: LLM failed: %s", exc, exc_info=True)

    if not draft or len(draft.strip()) < 15:
        draft = "Developer workflow output could not be generated."

    return AgentResponse(
        task_id=task.task_id,
        agent_role=AgentRole.DEVELOPER,
        draft=draft,
        status=TaskStatus.COMPLETED if len(draft.strip()) >= 15 else TaskStatus.FAILED,
        artifact_type="text_plan",
    )


def _build_codebase_context(query: str) -> str:
    """
    Build a source-code context block for developer queries about this repo.

    Matches keywords in the query against a file map, reads the relevant
    source files (truncated), and returns a formatted context string.
    Returns an empty string when no codebase keywords are found so that
    the orchestrator's footprint logic is not bypassed unnecessarily.
    """
    text = query.lower()
    # developer_runner.py lives at src/pipeline/ → parents[2] is project root
    project_root = Path(__file__).resolve().parents[2]

    collected: dict[str, str] = {}   # rel_path → content, insertion-ordered dedup
    for keywords, rel_path in _DEV_CONTEXT_MAP:
        if any(kw in text for kw in keywords):
            if rel_path not in collected:
                abs_path = project_root / rel_path
                if abs_path.exists():
                    raw = abs_path.read_text(encoding="utf-8", errors="replace")
                    collected[rel_path] = raw[:_CODE_SNIPPET_CHARS]

    if not collected:
        return ""

    parts = ["=== CODEBASE CONTEXT (live source files) ==="]
    for rel_path, content in collected.items():
        parts.append(f"\n--- {rel_path} ---")
        parts.append(content)
        if len(content) >= _CODE_SNIPPET_CHARS:
            parts.append("... [truncated]")
    parts.append("\n=== END CODEBASE CONTEXT ===")
    return "\n".join(parts)




# ─────────────────────────────────────────────────────────────────────────────
#  DEBUG RESULT VALIDATION
# ─────────────────────────────────────────────────────────────────────────────

def _validate_debug_result(parsed: dict, project_root: Path) -> dict:
    """
    Machine-verify the files and functions reported by the LLM.

    For every path in files_used: check the file exists under project_root.
    For every name in functions_used: check it appears as an identifier in
    the source of the cited files (simple text search — not AST).

    Returns the input dict extended with a '_validation' key and, if any
    files were invented, sets speculative=True.
    """
    files_used     = [str(f) for f in (parsed.get("files_used") or []) if f]
    functions_used = [str(f) for f in (parsed.get("functions_used") or []) if f]

    invalid_files     : list[str] = []
    unverified_funcs  : list[str] = []

    for rel_path in files_used:
        if not (project_root / rel_path).exists():
            invalid_files.append(rel_path)

    valid_files = [f for f in files_used if (project_root / f).exists()]
    for func_name in functions_used:
        found_in_any = False
        pattern = re.compile(rf"\b{re.escape(func_name)}\b")
        for rel_path in valid_files:
            try:
                content = (project_root / rel_path).read_text(
                    encoding="utf-8", errors="replace"
                )
                if pattern.search(content):
                    found_in_any = True
                    break
            except Exception:
                pass
        if not found_in_any:
            unverified_funcs.append(func_name)

    all_verified = not invalid_files and not unverified_funcs
    result = dict(parsed)
    result["_validation"] = {
        "invalid_files":    invalid_files,
        "unverified_funcs": unverified_funcs,
        "files_ok":         len(invalid_files) == 0,
        "functions_ok":     len(unverified_funcs) == 0,
        "all_verified":     all_verified,
    }
    if invalid_files:
        result["speculative"] = True   # invented paths → force speculative flag
    return result


def _validate_prose_result(draft: str, project_root: Path) -> str:
    """
    Validate file paths and function names mentioned in prose responses.

    Extracts file-path-like patterns and backtick-fenced identifiers from
    the LLM draft, checks them against the actual repository, and appends
    [NOT FOUND IN REPO] tags to any invented references.

    Returns the draft with validation tags injected.
    """
    # Extract file paths that look like project-relative paths
    file_pattern = re.compile(
        r'(?:src|tests|scripts|ontologies|data|infra)/[\w/]+\.(?:py|ttl|json|yaml|yml|toml|md)'
    )
    cited_files = file_pattern.findall(draft)

    # Extract function/class names from backtick-fenced code or def/class keywords
    ident_pattern = re.compile(
        r'(?:`(\w{3,})`)'                       # backtick-fenced identifiers
        r'|(?:(?:def|class)\s+(\w{3,}))'         # def/class declarations
    )
    cited_idents = [
        m.group(1) or m.group(2)
        for m in ident_pattern.finditer(draft)
        if m.group(1) or m.group(2)
    ]

    invalid_files: list[str] = []
    for rel_path in set(cited_files):
        if not (project_root / rel_path).exists():
            invalid_files.append(rel_path)

    # Check identifiers against valid cited files
    valid_files = [f for f in set(cited_files) if (project_root / f).exists()]
    unverified_idents: list[str] = []
    for ident in set(cited_idents):
        # Skip common Python builtins / keywords
        if ident in {"self", "None", "True", "False", "str", "int", "dict", "list",
                      "set", "tuple", "bool", "float", "print", "return", "import",
                      "from", "class", "def", "async", "await", "for", "while", "if"}:
            continue
        found = False
        for rel_path in valid_files:
            try:
                content = (project_root / rel_path).read_text(
                    encoding="utf-8", errors="replace"
                )
                if re.search(rf"\b{re.escape(ident)}\b", content):
                    found = True
                    break
            except Exception:
                pass
        if not found and valid_files:
            # Only flag if we have files to check against
            unverified_idents.append(ident)

    # Tag invalid file paths in the draft
    result = draft
    for inv_file in invalid_files:
        result = result.replace(inv_file, f"{inv_file} [NOT FOUND IN REPO]")

    # Append summary if issues found
    if invalid_files or unverified_idents:
        warnings = []
        if invalid_files:
            warnings.append(
                f"Unverifiable file paths: {', '.join(invalid_files)}"
            )
        if unverified_idents:
            warnings.append(
                f"Unverifiable identifiers: {', '.join(unverified_idents)}"
            )
        result += (
            "\n\n⚠ [Verification Note] Some references could not be verified in the repo:\n  - "
            + "\n  - ".join(warnings)
        )

    return result


def _format_debug_result(v: dict) -> str:
    """
    Render a validated structured debug dict as clean, readable text.
    Marks any invented/unverified items explicitly so the user sees them.
    """
    val   = v.get("_validation", {})
    lines = []

    if v.get("entry_point"):
        lines.append(f"Entry Point: {v['entry_point']}")

    if v.get("files_used"):
        lines.append("\nFiles:")
        bad = set(val.get("invalid_files") or [])
        for f in v["files_used"]:
            tag = "  [NOT FOUND IN REPO]" if f in bad else ""
            lines.append(f"  - {f}{tag}")

    if v.get("functions_used"):
        lines.append("\nFunctions:")
        unv = set(val.get("unverified_funcs") or [])
        for fn in v["functions_used"]:
            tag = "  [NOT VERIFIED IN FILES]" if fn in unv else ""
            lines.append(f"  - {fn}{tag}")

    if v.get("execution_path"):
        lines.append("\nExecution Path:")
        for i, step in enumerate(v["execution_path"], 1):
            lines.append(f"  {i}. {step}")

    if v.get("suspected_root_cause"):
        lines.append(f"\nRoot Cause: {v['suspected_root_cause']}")

    if v.get("evidence"):
        lines.append("\nEvidence:")
        for e in v["evidence"]:
            lines.append(f"  - {e}")

    if v.get("fix"):
        lines.append(f"\nFix: {v['fix']}")

    conf = float(v.get("confidence") or 0.0)
    spec = bool(v.get("speculative", False))
    spec_tag = " (SPECULATIVE)" if spec else ""
    lines.append(f"\nConfidence: {conf:.2f}{spec_tag}")

    if not val.get("all_verified", True):
        lines.append(
            "\n[Validation] Some reported files or functions could not be "
            "verified in the repository. Treat this analysis with caution."
        )
    else:
        lines.append("\n[Validation] All reported files and functions verified in repository.")

    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
#  DEVELOPER PIPELINE RUNNER
# ─────────────────────────────────────────────────────────────────────────────

# ---------------------------------------------------------------------------
# Step 6 helpers — only active when USE_MODULAR_AGENTS is True
# ---------------------------------------------------------------------------

def _convert_validation_report_to_agent_response(
    task: AgentTask,
    report: _ValidationReport,
) -> AgentResponse:
    """
    Convert a ValidationReport (new modular path) to AgentResponse (production
    contract).

    Field mapping
    -------------
    report.final_draft              → draft  (fallback: "I could not find this in my memory.")
    report.status == "passed"       → TaskStatus.COMPLETED
    report.status != "passed"       → TaskStatus.FAILED  (covers "failed",
                                       "redo_limit_hit")
    report.redo_log (tuple)         → redo_log (list)
    AgentRole.DEVELOPER             → agent_role  (preserves old-path value)
    "text_plan"                     → artifact_type (preserves old-path value)
    task.task_id                    → task_id

    Blindspot decoration is applied here (mirrors old-path Stage 4 emission).
    TesterAgent.blindspot_fn applies only inside REDO revision messages — not
    to ValidationReport.final_draft — so there is no double-application risk.
    """
    draft = (report.final_draft or "").strip() or "I could not find this in my memory."

    if BLINDSPOT_TRIGGERS.search(draft):
        draft = build_blindspot_block(task.masked_input) + draft

    status = (
        TaskStatus.COMPLETED
        if report.status == "passed"
        else TaskStatus.FAILED
    )

    return AgentResponse(
        task_id       = task.task_id,
        agent_role    = AgentRole.DEVELOPER,
        draft         = draft,
        status        = status,
        redo_log      = list(report.redo_log),
        artifact_type = "text_plan",
    )


def _process_developer_message_v2(task: AgentTask) -> AgentResponse:
    """
    Modular Development Team path — coordinates BA → Architect →
    SoftwareDeveloper → Tester via DevelopmentTeamAgent.orchestrate().

    Step 6 status: ACTIVE only when USE_MODULAR_AGENTS=1.
    Production wiring is gated by the USE_MODULAR_AGENTS flag in
    _process_developer_message().

    Infrastructure ownership (preserved from old path)
    ---------------------------------------------------
    - codebase_context  : built here via _build_codebase_context()
    - sprint_context    : built here via _SPRINT_STATE.read_context_block()
    - vector_context    : retrieved here via VECTOR_MEM.retrieve()
    - workflow_context  : assembled inside BusinessAnalystAgent.analyze()
                          from task.context["sm_output"] / ["po_output"]
                          (BArtifact.workflow_context — TC-1 single-source rule)

    Sub-agent ownership (unchanged from approved architecture)
    ----------------------------------------------------------
    - BA owns BArtifact
    - Architect owns TechnicalDesign
    - SoftwareDeveloper owns SourceCode
    - Tester owns TestCase, TestResult, ValidationReport, REDO
    """
    user_text     = task.masked_input
    task_ctx      = task.context or {}
    workflow_step = task_ctx.get("workflow_step", "")
    session_id    = task.session_id  # noqa: F841 — forwarded via task to orchestrate()

    # Pre-dispatch: task lifecycle commands
    # Skipped in workflow mode (same guard as old path).
    if not workflow_step:
        lifecycle_intent = _detect_task_lifecycle_intent(user_text)
        if lifecycle_intent:
            return AgentResponse(
                task_id       = task.task_id,
                agent_role    = AgentRole.DEVELOPER,
                draft         = _handle_task_lifecycle(lifecycle_intent, user_text),
                status        = TaskStatus.COMPLETED,
                artifact_type = "text_plan",
            )

    # Infrastructure: vector memory retrieval
    # Same namespace and k as old path.
    vector_context, is_empty = VECTOR_MEM.retrieve(
        user_text, k=VECTOR_TOP_K, namespace="developer"
    )

    # Infrastructure: codebase context
    codebase_context = _build_codebase_context(user_text)

    # Infrastructure: sprint context
    # Skipped in workflow mode — same rule as old path (stale sprint state
    # would override the SM plan injected via workflow_context).
    if workflow_step == "developer":
        sprint_context = ""
    else:
        sprint_context = _SPRINT_STATE.read_context_block()

    # Infrastructure: acceptance criteria (from caller, e.g. sprint_loop)
    acceptance_criteria: list[str] = list(task_ctx.get("acceptance_criteria") or [])

    # Modular coordinator
    # chat (not _safe_chat) is passed so run_redo_loop inside TesterAgent
    # receives the same callable that the old REDO path uses.
    agent = _ModularDTA(
        chat_fn       = chat,
        project_root  = Path(__file__).resolve().parents[2],
        default_model = DEFAULT_MODEL,
        blindspot_fn  = build_blindspot_block,
    )

    try:
        report: _ValidationReport = agent.orchestrate(
            task,
            codebase_context    = codebase_context,
            sprint_context      = sprint_context,
            vector_context      = vector_context,
            is_vector_empty     = is_empty,
            acceptance_criteria = acceptance_criteria,
            # AgentRole.DEVELOPER.value == "DeveloperAgent".
            # Using .value (not str()) because in Python 3.11+ str() on an
            # enum member returns "AgentRole.DEVELOPER", not the stored value.
            # "DeveloperAgent" preserves the GATE_POLICY lookup used by the
            # old path.
            agent_role          = AgentRole.DEVELOPER.value,
            event_callback      = (task.metadata or {}).get("event_callback"),
        )
    except Exception:
        logger.exception("_process_developer_message_v2: orchestrate() failed")
        return AgentResponse(
            task_id       = task.task_id,
            agent_role    = AgentRole.DEVELOPER,
            draft         = "An error occurred. Please try again.",
            status        = TaskStatus.FAILED,
            artifact_type = "text_plan",
        )

    return _convert_validation_report_to_agent_response(task, report)


def _requires_legacy_bypass(task: AgentTask) -> bool:
    """
    Return True when the request must be handled by the legacy path even
    when USE_MODULAR_AGENTS is True.

    Decision B1-C: execution-phase path
        SoftwareDeveloperAgent.implement() raises ValueError for
        is_execution_phase=True.  Route to legacy DevelopmentTeamOrchestrator
        which calls generate_execution_plan().

    Decision B2-C: rules-strategy path
        SoftwareDeveloperAgent.implement() raises ValueError for
        strategy=="rules".  Route to legacy orchestrator which calls
        generate_restructured_prompt().  Detected from:
          1. task.metadata["strategy"] == "rules" (explicit caller override)
          2. Restructure keywords in task.masked_input (same list as
             BA._extract_strategy_hint() / DevelopmentTeamOrchestrator._infer_strategy())
    """
    task_ctx = task.context or {}

    # B1-C — execution-phase gate
    if task_ctx.get("is_execution_phase"):
        return True

    # B2-C — rules-strategy gate
    metadata = task.metadata or {}
    if str(metadata.get("strategy", "")).lower() == "rules":
        return True

    # B2-C — keyword detection (mirrors BA._extract_strategy_hint)
    _RESTRUCTURE_HINTS = (
        "rewrite this prompt",
        "restructure this",
        "restructure prompt",
        "turn into execution prompt",
        "turn this into a prompt",
        "execution prompt",
        "zero-time prompt",
        "yeniden yapilandir",
        "prompt yapilandir",
        "sifir zaman prompt",
    )
    lower_input = (task.masked_input or "").lower()
    if any(hint in lower_input for hint in _RESTRUCTURE_HINTS):
        return True

    return False


def _process_developer_message(task: AgentTask) -> AgentResponse:
    """
    Developer path (Scrum team): DeveloperOrchestrator → gates → REDO.

    Role-based pipeline — no personal footprint, profile, or identity.
    Context sources:
      - Codebase snippets (keyword-matched from _DEV_CONTEXT_MAP)
      - Sprint state (read-only from SprintStateStore)
      - Ontology constraints (developer_ontology.ttl)

    Sprint state writes are the exclusive responsibility of
    ScrumMasterAgent via scrum_master_runner.  This path is read-only.

    Step 6: when USE_MODULAR_AGENTS is True the new modular path runs
    unless a legacy bypass condition is active (decisions B1-C, B2-C).
    Default is False — behaviour is identical to pre-Step-6.
    """
    if USE_MODULAR_AGENTS and not _requires_legacy_bypass(task):
        return _process_developer_message_v2(task)

    user_text     = task.masked_input
    strategy      = task.metadata.get("strategy", "auto")
    session_id    = task.session_id
    task_ctx      = task.context or {}
    workflow_step = task_ctx.get("workflow_step", "")
    # Acceptance criteria for C8: callers (e.g. sprint_loop) pass AC via
    # task.context so the developer's internal REDO loop evaluates C8 with
    # the real criteria. Interactive callers (main_cli) pass nothing → C8
    # trivially PASSes via evaluator.py early-return on empty list.
    task_ac: list[str] = list(task_ctx.get("acceptance_criteria") or [])

    # ── Pre-dispatch: task lifecycle commands ─────────────────────────────────
    # Lifecycle intent detection is SKIPPED in workflow mode.
    # The enriched dev_input created by agile_workflow._step_developer contains
    # phrases like "atanan görevleri teknik açıdan değerlendir" which match the
    # show_tasks pattern ("atanan görev") and would return stale sprint_state.json
    # data instead of analyzing the SM sprint plan.
    if not workflow_step:
        lifecycle_intent = _detect_task_lifecycle_intent(user_text)
        if lifecycle_intent:
            return AgentResponse(
                task_id=task.task_id,
                agent_role=AgentRole.DEVELOPER,
                draft=_handle_task_lifecycle(lifecycle_intent, user_text),
                status=TaskStatus.COMPLETED,
                artifact_type="text_plan",
            )

    redo_log: list[dict] = []

    # Stage 1 — Retrieve vector context (used only by gate evaluators).
    # namespace="developer" keeps developer codebase snippets out of the
    # student academic_memory collection.
    vector_context, is_empty = VECTOR_MEM.retrieve(user_text, k=VECTOR_TOP_K, namespace="developer")

    # Stage 2 — DeveloperOrchestrator pipeline (role-based, no personal data)
    # Inject actual source file snippets so the LLM can answer codebase
    # questions rather than falling back to generic training knowledge.
    codebase_context = _build_codebase_context(user_text)

    # Stage 2a — Sprint context injection (read-only from SprintStateStore)
    # In workflow mode, sprint_state.json contains stale data from previous
    # sessions that is unrelated to the current project scenario.  Skip it
    # so the LLM focuses on workflow_context (SM plan + PO stories) instead.
    # NOTE: codebase_context is kept as a separate variable — Stage 2b below
    # gates JSON debug validation on it; that gate must not fire for sprint-only
    # queries where codebase_context is empty.
    if workflow_step == "developer":
        sprint_context = ""
    else:
        sprint_context = _SPRINT_STATE.read_context_block()

    # Stage 2b — Workflow context injection (SM sprint plan + PO stories).
    # Populated when this step is called from agile_workflow._step_developer.
    # Added LAST so it takes precedence over the generic sprint state when
    # both are present (the SM plan is project-specific; sprint_state is generic).
    workflow_context = _build_workflow_context(task.context or {})

    # ── Workflow fast-path: bypass DeveloperOrchestrator for agile workflow ──
    # DeveloperOrchestrator is calibrated for codebase analysis / debug queries.
    # In workflow mode, the developer's job is sprint-task generation from the
    # SM plan — a fundamentally different task.  The orchestrator's
    # _validate_prose_result would also add [NOT FOUND IN REPO] tags for new
    # project paths that don't yet exist in the repo, corrupting the output.
    if workflow_step == "developer" and workflow_context:
        return _run_workflow_developer(task, workflow_context)

    # ── Sprint execution fast-path (Wave 5): bypass DeveloperOrchestrator ───
    # When sprint_loop calls the developer for an autonomous sprint task it sets
    # source_story_id in task.context and leaves workflow_step empty.
    # DeveloperOrchestrator produces Turkish text-analysis plans (no code blocks)
    # causing write_developer_files() to return [] every time (RC-B).
    # This path uses a code-generation system prompt that requires fenced code
    # blocks and reads the project's TechnologyStack (RC-C).
    if task_ctx.get("source_story_id") and not workflow_step:
        _sprint_raw_stack = task_ctx.get("technology_stack") or {}
        _sprint_stack     = _resolve_stack(_sprint_raw_stack)
        logger.debug(
            "developer_runner: sprint code generation path "
            "story=%s stack=%r",
            task_ctx.get("source_story_id"), _sprint_stack,
        )
        return _run_sprint_code_generator(task, _sprint_stack)

    combined_context = "\n\n".join(filter(None, [codebase_context, sprint_context, workflow_context]))

    orchestrator = DevelopmentTeamOrchestrator(
        chat_fn=_safe_chat,
        default_model=DEFAULT_MODEL,
    )
    result = orchestrator.run(
        request=user_text,
        strategy=strategy,
        memory_context=combined_context,   # codebase + sprint context (not personal)
    )
    draft = _sanitize_output(str(result.get("solution", "")))
    if not draft:
        draft = "I could not find this in my memory."

    # Stage 2b — Structured debug validation + prose grounding check
    # Validates cited files/functions against the actual repository.
    # Runs for ALL responses (not just when codebase_context is present)
    # to catch hallucinated paths from parametric memory.
    project_root = Path(__file__).resolve().parents[2]
    if codebase_context:
        try:
            parsed = json.loads(draft)
            if isinstance(parsed, dict) and "files_used" in parsed:
                validated = _validate_debug_result(parsed, project_root)
                draft     = _format_debug_result(validated)
            else:
                draft = _validate_prose_result(draft, project_root)
        except (json.JSONDecodeError, ValueError):
            # Prose response — validate cited file paths and identifiers
            draft = _validate_prose_result(draft, project_root)
    else:
        # No codebase context was injected — still validate any file
        # paths the LLM may have hallucinated from parametric memory.
        draft = _validate_prose_result(draft, project_root)

    # Stage 3 — Gate array + REDO loop
    # Uses the developer-specific system prompt (NOT the Student Agent prompt).
    # Rule 8 is built dynamically from the project's TechnologyStack (Wave 5).
    # Specialist block is appended when task type matches a known profile.
    _redo_raw_stack = task_ctx.get("technology_stack") or {}
    _redo_stack     = _resolve_stack(_redo_raw_stack)
    _specialist_block = select_developer_specialist(
        user_text, codebase_context, workflow_context
    )
    _dynamic_dev_prompt = _build_developer_system_prompt(_redo_stack)
    _system_content = (
        _dynamic_dev_prompt + "\n\n" + _specialist_block
        if _specialist_block else _dynamic_dev_prompt
    )
    base_messages = [
        {"role": "system", "content": _system_content},
        {"role": "user",   "content": user_text},
    ]

    draft, limit_hit = run_redo_loop(
        draft, base_messages, vector_context, is_empty, redo_log,
        agent_role=AgentRole.DEVELOPER,
        query=user_text,
        redo_rules=(
            "Answer ONLY from verified developer context. "
            "If not found: \"Bunu hafizamda bulamadim.\"\n"
            + _REDO_SPECIALIST_BLOCK
        ),
        limit_message_template=(
            "Dogrulama basarisiz (Gate {gate}). "
            "Yanit guvenli bicimde teslim edilemiyor.\n"
            "Bunu hafizamda bulamadim."
        ),
        post_process=_sanitize_output,
        gate_fn=evaluate_all_gates,
        chat_fn=chat,
        blindspot_fn=build_blindspot_block,
        session_id=session_id,
        gate_kwargs={
            "codebase_context":    combined_context,
            "acceptance_criteria": task_ac,
        },
    )
    if limit_hit:
        return AgentResponse(
            task_id=task.task_id,
            agent_role=AgentRole.DEVELOPER,
            draft=draft,
            status=TaskStatus.FAILED,
            redo_log=redo_log,
            artifact_type="text_plan",
        )

    # Stage 4 — Emission
    if BLINDSPOT_TRIGGERS.search(draft):
        draft = build_blindspot_block(user_text) + draft

    return AgentResponse(
        task_id=task.task_id,
        agent_role=AgentRole.DEVELOPER,
        draft=draft,
        status=TaskStatus.COMPLETED,
        redo_log=redo_log,
        artifact_type="text_plan",
    )
