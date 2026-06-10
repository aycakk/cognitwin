"""
src/agents/development_team/software_developer_agent.py
=========================================================
SoftwareDeveloperAgent — owns implementation generation, direct technical
responses, workflow sprint task generation, and SourceCode production.

Step 3 status: DORMANT.
  Not imported by any production code path.
  Wired into DevelopmentTeamAgent.orchestrate() in Step 5.

Responsibilities
----------------
  - Direct technical / debug response generation (LLM call)
  - Workflow sprint task generation from SM plan
  - Structured JSON debug output extraction
  - SourceCode artifact production (typed handoff to TesterAgent)

MUST NOT
--------
  - Build codebase context (infrastructure; injected by runner — Step 3 Correction 2)
  - Inject memory instruction blocks (orchestration — Step 3 Correction 3)
  - Handle execution-phase path (raises ValueError; orchestrator's concern)
  - Handle rules-path strategy (raises ValueError; orchestrator's concern)
  - Evaluate gates (C1-C8) or run REDO loop (TesterAgent — Step 4)
  - Access sprint state
  - Produce AcceptanceCriteria
  - Import from product_owner module

Source mapping — functions copied from existing files
------------------------------------------------------
Every private helper documents its origin file and line number so the
originals can be cleanly removed in Step 5.

  _WORKFLOW_SYSTEM_PROMPT    ← developer_runner.py:216   _DEVELOPER_WORKFLOW_SYSTEM
  _CODEBASE_SYSTEM_PROMPT    ← developer_runner.py:277   _DEVELOPER_SYSTEM_PROMPT
  _generate_workflow_draft() ← developer_runner.py:506   _run_workflow_developer()
  _DEBUG_SCHEMA              ← developer_orchestrator.py:16   _DEBUG_SCHEMA
  _extract_json_block()      ← developer_orchestrator.py:319  _extract_json_block()
  _generate_direct_draft()   ← developer_orchestrator.py:363  _generate_direct_solution()

Source mapping — new capability (does not exist in any existing file)
----------------------------------------------------------------------
  implement()                NEW — main public entry point
  _is_debug_request()        NEW — debug keyword detector

Structural changes from source
-------------------------------
  _generate_workflow_draft():
    - Return type: tuple[str, bool] = (draft, has_fallback) not AgentResponse
    - scope_boundary: from ba_artifact.scope_boundary (tuple → joined str) instead
      of calling _extract_out_of_scope(sm_output, po_output)
    - specialist_block: from technical_design.specialist_block instead of
      calling select_developer_specialist()
    - LLM call: self.chat_fn(model=self.default_model, ...) instead of
      _safe_chat(DEFAULT_MODEL, ...)

  _generate_direct_draft():
    - Return type: tuple[str, bool, bool] = (draft, is_debug_analysis, has_fallback)
      not str
    - codebase_context: explicit parameter instead of memory_context sentinel-guarded
    - system_prompt: from technical_design.system_prompt with _CODEBASE_SYSTEM_PROMPT
      fallback instead of selected inline
    - No system_prompt_override parameter (removed — orchestration concern)
    - No model parameter (removed — uses self.default_model)
    - Includes design_ref block from TechnicalDesign when has_design_sections is True

  _extract_json_block():
    - Promoted from instance method to @staticmethod
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Callable, Optional

from src.agents.capability_manifest import CapabilityManifest
from src.agents.development_team.contracts import (
    BArtifact,
    SourceCode,
    TechnicalDesign,
)
from src.core.llm_config import DEFAULT_MODEL
from src.core.schemas import AgentTask
from src.core.technology_stack import TechnologyStack

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Inference parameters — Decision BD-1
# Aligned with legacy path (_safe_chat in pipeline/shared.py).
# Applied to every LLM call inside this agent.
# REDO revision calls (run_redo_loop via TesterAgent) use the bare chat_fn
# without these options, matching the legacy REDO path behaviour.
# ---------------------------------------------------------------------------
_LLM_OPTIONS: dict = {"temperature": 0.15, "top_p": 0.9, "num_predict": 1024}

# Sprint code generation emits a technical summary + full file contents, which
# overruns the 1024-token budget before the mandatory code blocks appear.
# num_predict maps to Anthropic max_tokens in the provider backend.
_WORKFLOW_LLM_OPTIONS: dict = {"temperature": 0.15, "top_p": 0.9, "num_predict": 4096}

# Detects at least one fenced code block (```...```) in a draft.
_CODE_BLOCK_RE = re.compile(r"```[^\n`]*\n.*?```", re.DOTALL)


# ---------------------------------------------------------------------------
# Sprint code-generation helpers (single-mode: modular SDA emits real files)
#
# The modular workflow path historically emitted prose with no fenced code
# blocks, so write_developer_files() wrote nothing and the C8 acceptance gate
# found no matching keywords -> sprint blocked.  These helpers append a
# MANDATORY fenced-code instruction driven by the project's TechnologyStack so
# the SDA produces real, runnable file content for sprint execution tasks.
# All prompt text is ENGLISH (agile workspace is English-only).
# ---------------------------------------------------------------------------

def _resolve_stack(raw: dict | None) -> TechnologyStack:
    """Build a TechnologyStack from task.context['technology_stack'].

    Unknown / missing values are coerced to defaults by from_dict.
    """
    return TechnologyStack.from_dict(raw or {})


def _build_stack_file_guidance(stack: TechnologyStack) -> str:
    """Return expected-filename guidance lines for the given technology stack."""
    lines: list[str] = []

    # Backend
    if stack.backend in ("fastapi", "flask", "django"):
        lines.append("  app.py     — Python backend entry point + route definitions")
        lines.append("  models.py  — ORM model classes (SQLAlchemy / Django ORM)")
    elif stack.backend == "nodejs":
        lines.append("  server.js  — Node.js + Express entry point")
        lines.append("  routes.js  — Express route handlers")
    elif stack.backend == "spring":
        lines.append("  Main.java  — Spring Boot application class")

    # Frontend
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

    # Database
    if stack.database in ("postgresql", "mysql", "sqlite"):
        lines.append("  schema.sql — CREATE TABLE / migration statements")
    elif stack.database == "mongodb":
        lines.append("  models.py  — MongoDB document schema (or add to existing models.py)")
    elif stack.database == "redis":
        lines.append("  cache.py   — Redis client setup and key helpers")

    return "\n".join(lines) if lines else "  (standard project files for your stack)"


def _build_code_mandate(stack: TechnologyStack) -> str:
    """Return the mandatory fenced-code-block system prompt for sprint execution.

    Uses FILENAME fence hints (```app.py) — compatible with extract_code_blocks()
    in sprint_files.py so each file lands with its real name in generated_files/.
    """
    file_guidance = _build_stack_file_guidance(stack)
    return (
        "You are a Sprint Developer on a Scrum team. Implement the assigned "
        "user story by writing complete, working code files.\n\n"
        "TECHNOLOGY STACK (use ONLY these technologies — do not substitute others):\n"
        f"  Frontend : {stack.frontend_label}\n"
        f"  Backend  : {stack.backend_label}\n"
        f"  Database : {stack.database_label}\n\n"
        "MANDATORY OUTPUT FORMAT:\n"
        "Every implementation file MUST be wrapped in a fenced code block whose\n"
        "fence hint is the FILENAME (not a language name) so files are saved with\n"
        "the correct name:\n\n"
        "```app.py\n# complete Python code here\n```\n\n"
        "```index.html\n<!-- complete HTML here -->\n```\n\n"
        "```schema.sql\n-- complete SQL here\n```\n\n"
        f"EXPECTED FILES for this stack:\n{file_guidance}\n\n"
        "RULES:\n"
        "1. Fenced code blocks are MANDATORY. A response with no code blocks fails.\n"
        "2. Use filenames without directory separators (app.py — NOT src/app.py).\n"
        "3. Write COMPLETE file contents. No truncation, no '...' placeholders.\n"
        "4. Every file must be syntactically correct and immediately runnable.\n"
        "5. Only use the technologies listed in TECHNOLOGY STACK above.\n"
        "6. After the code blocks, add a short plain-English summary (2-4 lines).\n"
        "7. Respond entirely in English (code, comments, and prose).\n"
    )


def _build_code_stub(stack: TechnologyStack, task_title: str) -> str:
    """Return a minimal but valid fenced code block when the LLM produced none.

    Guarantees write_developer_files() always has at least one file to write, so
    the sprint never hard-blocks on empty developer output.
    """
    safe_title = (task_title or "sprint task").strip()[:120]
    if stack.backend == "nodejs":
        return (
            "\n\n```server.js\n"
            f"// Sprint task: {safe_title}\n"
            "// Developer LLM output unavailable — generated stub.\n"
            "console.log('Task stub generated by sprint runner');\n"
            "```\n"
        )
    if stack.backend in ("fastapi", "flask", "django", "spring", ""):
        return (
            "\n\n```app.py\n"
            f"# Sprint task: {safe_title}\n"
            "# Developer LLM output unavailable — generated stub.\n"
            "print('Task stub generated by sprint runner')\n"
            "```\n"
        )
    return (
        "\n\n```index.html\n"
        f"<!-- Sprint task: {safe_title} -->\n"
        "<!doctype html><html><body><p>Task stub generated by sprint runner</p></body></html>\n"
        "```\n"
    )


# ---------------------------------------------------------------------------
# Structured debug output schema
# Source: developer_orchestrator.py:16  _DEBUG_SCHEMA
# ---------------------------------------------------------------------------

_DEBUG_SCHEMA = """\
{
  "entry_point": "<first route/function called for this request, or empty string>",
  "files_used": ["<relative path from project root, e.g. src/services/api/pipeline.py>"],
  "functions_used": ["<exact function name as it appears in the source>"],
  "execution_path": ["<step 1: description>", "<step 2: description>"],
  "suspected_root_cause": "<concise root cause, or empty string if none found>",
  "evidence": ["<direct quote or line reference from the codebase context>"],
  "fix": "<proposed fix, or empty string>",
  "confidence": 0.0,
  "speculative": false
}"""


# ---------------------------------------------------------------------------
# Developer domain system prompts
# Source: developer_runner.py:216  _DEVELOPER_WORKFLOW_SYSTEM
# ---------------------------------------------------------------------------

_WORKFLOW_SYSTEM_PROMPT = """\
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
**Technology Stack:** Python 3.11, FastAPI, SQLAlchemy, PostgreSQL

### [S-002] Technical Tasks for Add-to-Cart
**Technical Description:** Session-based cart management + stock check
**Implementation Steps:**
1. Create `Cart` + `CartItem` models, associate the cart via `session_id`
2. Write the `POST /api/v1/cart/items` endpoint — body: `{product_id, quantity}`
3. Perform the stock check inside a transaction with `SELECT FOR UPDATE` (avoid race conditions)
**Dependencies:** S-001 must be complete (Product model required)
**Estimated Effort:** 8 hours
**Technology Stack:** Python 3.11, FastAPI, SQLAlchemy, PostgreSQL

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
6. Technology assumption: Python 3.11, FastAPI, SQLAlchemy/PostgreSQL, JWT auth.
7. Reply in English.
8. Every technical step must be specific, actionable, and measurable.
9. Do NOT say "I could not find this in my memory" — the SM sprint plan and PO stories are given to you.
10. "Sprint Flow Management" is not a user story — do not add it as a technical task.
"""

# Source: developer_runner.py:277  _DEVELOPER_SYSTEM_PROMPT
# Used as fallback when TechnicalDesign.system_prompt is empty.
_CODEBASE_SYSTEM_PROMPT = """\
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
  8. Do not reference technologies that are NOT in the project (e.g. JavaScript, React, Node.js).
     This project uses Python 3.11 + FastAPI + Ollama + ChromaDB + rdflib.

When answering:
  - If WORKFLOW CONTEXT (SM sprint plan) is present, produce technical implementation steps for that plan.
  - Verify every file path you mention against CODEBASE CONTEXT.
  - Mark technical details you are unsure about as "guess", or do not answer.
"""


# ---------------------------------------------------------------------------
# Capability manifest
# ---------------------------------------------------------------------------

_SDA_MANIFEST = CapabilityManifest(
    role="SoftwareDeveloperAgent",
    intents=(
        "implement",
        "generate_direct_draft",
        "generate_workflow_draft",
    ),
    inputs=(
        "ba_artifact",
        "technical_design",
        "codebase_context",
        "workflow_context",
    ),
    outputs=("source_code",),
    gates_consumed=(),          # gate evaluation is TesterAgent's concern (Step 4)
    ontology_classes_referenced=(
        "dev:SourceCode",
        "dev:Implementation",
        "dev:DebugAnalysis",
        "dev:WorkflowTask",
        "dev:SprintImplementation",
    ),
)


# ---------------------------------------------------------------------------
# Agent class
# ---------------------------------------------------------------------------

class SoftwareDeveloperAgent:
    """
    SoftwareDeveloperAgent — produces SourceCode from BArtifact + TechnicalDesign.

    Two execution modes:
    1. Workflow mode (workflow_context non-empty + workflow_step == "developer"):
       Generates sprint task implementations from SM plan + PO stories.
       Uses _WORKFLOW_SYSTEM_PROMPT + technical_design.specialist_block.

    2. Direct mode (default):
       Generates a direct technical response for the developer request.
       When codebase_context contains real source code and the request is a
       debug query, produces structured JSON matching _DEBUG_SCHEMA.
       Otherwise produces prose.

    Guards
    ------
    implement() raises ValueError when ba_artifact.is_execution_phase is True
    or when technical_design.strategy == "rules".  Both cases belong to the
    orchestrator or ArchitectAgent — not to SoftwareDeveloperAgent.

    Always produces a valid SourceCode regardless of LLM availability.
    When chat_fn is None, returns SourceCode with has_fallback=True and
    implementation="".
    """

    def __init__(
        self,
        *,
        chat_fn: Optional[Callable[..., dict[str, Any]]] = None,
        default_model: str = DEFAULT_MODEL,
    ) -> None:
        self.chat_fn       = chat_fn
        self.default_model = default_model

    @classmethod
    def capability_manifest(cls) -> CapabilityManifest:
        return _SDA_MANIFEST

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def implement(
        self,
        task:             AgentTask,
        ba_artifact:      BArtifact,
        technical_design: TechnicalDesign,
        *,
        codebase_context: str = "",
        workflow_context: str = "",
    ) -> SourceCode:
        """
        Produce a SourceCode artifact from BA context and Technical Design.

        Parameters
        ----------
        task              : the full AgentTask (used to detect workflow_step)
        ba_artifact       : output of BusinessAnalystAgent.analyze()
        technical_design  : output of ArchitectAgent.design()
        codebase_context  : pre-built source-code context block injected by the
                            runner (not built here — Step 3 Correction 2)
        workflow_context  : SM sprint plan + PO stories assembled by runner
                            (injected by agile_workflow._step_developer)

        Guards
        ------
        Raises ValueError when ba_artifact.is_execution_phase is True — that
        path belongs to the orchestrator (ArchitectAgent.generate_execution_plan).
        Raises ValueError when technical_design.strategy == "rules" — that path
        belongs to the orchestrator's restructured-prompt route.
        """
        if ba_artifact.is_execution_phase:
            raise ValueError(
                "SoftwareDeveloperAgent.implement() does not handle "
                "execution-phase requests.  Route to "
                "ArchitectAgent.generate_execution_plan() via the orchestrator."
            )
        if technical_design.strategy == "rules":
            raise ValueError(
                "SoftwareDeveloperAgent.implement() does not handle "
                "strategy='rules'.  Route to the restructured-prompt path "
                "in the orchestrator."
            )

        # No LLM available — return minimal valid SourceCode
        if self.chat_fn is None:
            return SourceCode(
                implementation        = "",
                language              = ba_artifact.language,
                task_type             = ba_artifact.task_type,
                is_debug_analysis     = False,
                workflow_mode         = False,
                codebase_context_used = False,
                has_fallback          = True,
            )

        # Determine generation path
        task_ctx    = task.context or {}

        # Sprint execution: autonomous sprint task (sprint_loop sets
        # source_story_id and leaves workflow_step empty).  This path produces
        # real code files via a mandatory fenced-code prompt driven by the
        # project's TechnologyStack, so write_developer_files() persists them and
        # the C8 acceptance gate matches keywords -> the sprint does not block.
        is_sprint_exec = (
            bool(task_ctx.get("source_story_id"))
            and not task_ctx.get("workflow_step")
        )
        if is_sprint_exec:
            stack = _resolve_stack(task_ctx.get("technology_stack"))
            draft, has_fallback = self._generate_sprint_code_draft(
                ba_artifact, technical_design, stack,
                acceptance_criteria=list(task_ctx.get("acceptance_criteria") or []),
            )
            return SourceCode(
                implementation        = draft,
                language              = "en",
                task_type             = ba_artifact.task_type,
                is_debug_analysis     = False,
                # workflow_mode=True triggers the orchestrator fast-return so the
                # code draft is written and gate/REDO is delegated to sprint_loop.
                workflow_mode         = True,
                codebase_context_used = False,
                has_fallback          = has_fallback,
            )

        is_workflow = (
            bool(workflow_context.strip())
            and task_ctx.get("workflow_step") == "developer"
        )

        if is_workflow:
            draft, has_fallback = self._generate_workflow_draft(
                ba_artifact, technical_design, workflow_context
            )
            return SourceCode(
                implementation        = draft,
                language              = ba_artifact.language,
                task_type             = ba_artifact.task_type,
                is_debug_analysis     = False,
                workflow_mode         = True,
                codebase_context_used = False,
                has_fallback          = has_fallback,
            )

        # Direct implementation path
        draft, is_debug, has_fallback = self._generate_direct_draft(
            ba_artifact, technical_design, codebase_context
        )
        return SourceCode(
            implementation        = draft,
            language              = ba_artifact.language,
            task_type             = ba_artifact.task_type,
            is_debug_analysis     = is_debug,
            workflow_mode         = False,
            codebase_context_used = bool(codebase_context.strip()),
            has_fallback          = has_fallback,
        )

    # ------------------------------------------------------------------
    # Sprint code generation (autonomous sprint execution)
    # ------------------------------------------------------------------

    def _generate_sprint_code_draft(
        self,
        ba_artifact:      BArtifact,
        technical_design: TechnicalDesign,
        stack:            TechnologyStack,
        *,
        acceptance_criteria: list[str] | None = None,
    ) -> tuple[str, bool]:
        """Generate real code files for a sprint story.

        Returns (draft, has_fallback).  The system prompt mandates fenced code
        blocks (English) and the project's TechnologyStack.  A stub code block is
        appended when the LLM produces no code so the sprint never hard-blocks.
        """
        system_content = _build_code_mandate(stack)

        acceptance = ""
        _ac = list(acceptance_criteria or [])
        if _ac:
            acceptance = "ACCEPTANCE CRITERIA:\n" + "\n".join(f"- {a}" for a in _ac) + "\n\n"

        onto_block = ""
        if technical_design.ontology_constraints:
            onto_block = "ARCHITECT CONSTRAINTS:\n" + "\n".join(
                f"- {c}" for c in technical_design.ontology_constraints
            ) + "\n\n"

        user_prompt = (
            f"SPRINT STORY TO IMPLEMENT:\n{ba_artifact.source_request}\n\n"
            f"{acceptance}{onto_block}"
            "Write all implementation files as fenced code blocks using filename "
            "hints. Cover every layer the story needs (backend logic, frontend UI, "
            "and database schema). After the code blocks, add a short English summary."
        )

        draft        = ""
        has_fallback = False
        try:
            resp = self.chat_fn(
                model    = self.default_model,
                messages = [
                    {"role": "system", "content": system_content},
                    {"role": "user",   "content": user_prompt},
                ],
                options  = _WORKFLOW_LLM_OPTIONS,
            )
            draft = str((resp or {}).get("message", {}).get("content", "") or "").strip()
        except Exception as exc:
            logger.warning(
                "SoftwareDeveloperAgent._generate_sprint_code_draft failed (%s)", exc,
            )
            has_fallback = True

        # Guarantee at least one fenced code block so write_developer_files()
        # always has a file to write and the sprint never hard-blocks.
        if not _CODE_BLOCK_RE.search(draft):
            draft       += _build_code_stub(stack, ba_artifact.source_request)
            has_fallback = True

        return draft, has_fallback

    # ------------------------------------------------------------------
    # Workflow draft generation
    # ------------------------------------------------------------------

    def _generate_workflow_draft(
        self,
        ba_artifact:      BArtifact,
        technical_design: TechnicalDesign,
        workflow_context: str,
    ) -> tuple[str, bool]:
        """
        Generate sprint task implementation text from the SM plan + PO stories.

        Returns (draft, has_fallback).
        Source: developer_runner.py:506  _run_workflow_developer()

        Structural changes from source
        -------------------------------
        - scope_boundary: joined from ba_artifact.scope_boundary (tuple[str, ...])
          instead of calling _extract_out_of_scope(sm_output, po_output)
        - specialist_block: read from technical_design.specialist_block instead of
          calling select_developer_specialist()
        - LLM: self.chat_fn(model=self.default_model) instead of _safe_chat()
        - Return type: (str, bool) instead of AgentResponse
        """
        original = ba_artifact.source_request

        # Build out-of-scope block from BArtifact.scope_boundary.
        # In the original runner, _extract_out_of_scope() returned a "; "-joined str.
        # BArtifact already holds the pre-computed tuple — join it here.
        out_of_scope = "; ".join(ba_artifact.scope_boundary) if ba_artifact.scope_boundary else ""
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

        # Specialist block comes from ArchitectAgent via TechnicalDesign —
        # not re-computed here (that would duplicate ArchitectAgent's responsibility).
        specialist_block = technical_design.specialist_block or ""
        system_content   = (
            _WORKFLOW_SYSTEM_PROMPT + "\n\n" + specialist_block
            if specialist_block else _WORKFLOW_SYSTEM_PROMPT
        )

        draft        = ""
        has_fallback = False
        try:
            resp  = self.chat_fn(
                model    = self.default_model,
                messages = [
                    {"role": "system", "content": system_content},
                    {"role": "user",   "content": user_prompt},
                ],
                options  = _LLM_OPTIONS,
            )
            draft = str((resp or {}).get("message", {}).get("content", "") or "").strip()
            if not draft or len(draft.strip()) < 15:
                draft        = "Developer workflow output could not be generated."
                has_fallback = True
        except Exception as exc:
            logger.warning(
                "SoftwareDeveloperAgent._generate_workflow_draft failed (%s)",
                exc,
            )
            draft        = "Developer workflow output could not be generated."
            has_fallback = True

        return draft, has_fallback

    # ------------------------------------------------------------------
    # Direct draft generation
    # ------------------------------------------------------------------

    def _generate_direct_draft(
        self,
        ba_artifact:      BArtifact,
        technical_design: TechnicalDesign,
        codebase_context: str,
    ) -> tuple[str, bool, bool]:
        """
        Generate a direct technical response for the developer request.

        Returns (draft, is_debug_analysis, has_fallback).
        Source: developer_orchestrator.py:363  _generate_direct_solution()

        Structural changes from source
        -------------------------------
        - codebase_context: explicit parameter; has_codebase = bool(codebase_context)
          (no MEMORY_NOT_FOUND sentinel check needed)
        - system_prompt: from technical_design.system_prompt with _CODEBASE_SYSTEM_PROMPT
          fallback; debug analysis path uses its own hardcoded system prompt
        - design_ref block: included in user content when
          technical_design.has_design_sections is True
        - Return type: (str, bool, bool) so implement() can set SourceCode fields
          without re-computing is_debug or has_fallback
        """
        request      = ba_artifact.source_request
        language     = ba_artifact.language
        has_codebase = bool(codebase_context.strip())
        is_debug     = self._is_debug_request(request)

        # Optional design reference from ArchitectAgent
        design_ref = ""
        if technical_design.has_design_sections:
            parts = []
            if technical_design.component_design:
                parts.append(
                    f"## Component Design\n{technical_design.component_design}"
                )
            if technical_design.api_design:
                parts.append(
                    f"## API Design\n{technical_design.api_design}"
                )
            if parts:
                design_ref = "\n\nDESIGN REFERENCE:\n" + "\n\n".join(parts)

        # ── Structured JSON debug analysis path ─────────────────────────────
        # Activated only when real codebase source code is present AND the
        # request is a debug/bug query.  Uses a dedicated hardcoded system
        # prompt so the LLM returns machine-parseable analysis.
        if has_codebase and is_debug:
            debug_system_prompt = (
                "You are the CogniTwin Developer Agent performing a structured "
                "code analysis.\n"
                "You will be given source code from the actual repository.\n"
                "Return ONLY a single raw JSON object — no prose, no markdown, "
                "no code fences.\n"
                "The JSON must match this exact schema:\n"
                + _DEBUG_SCHEMA
                + "\n\nRules:\n"
                "- Only include files and functions that explicitly appear in "
                "the CODEBASE CONTEXT.\n"
                "- If a file or function is not visible in the context, do not "
                "invent it.\n"
                "- Set speculative=true if you cannot find direct textual evidence.\n"
                "- confidence must be between 0.0 and 1.0.\n"
                "- evidence items must be direct quotes or identifiers from the "
                "source code shown."
            )
            user_prompt = (
                f"REQUEST: {request}{design_ref}\n\n"
                "CODEBASE CONTEXT (only use what is shown here):\n"
                f"{codebase_context}"
            )
            try:
                response = self.chat_fn(
                    model    = self.default_model,
                    messages = [
                        {"role": "system", "content": debug_system_prompt},
                        {"role": "user",   "content": user_prompt},
                    ],
                    options  = _LLM_OPTIONS,
                )
                raw = str(
                    (response or {}).get("message", {}).get("content", "")
                ).strip()
                if not raw:
                    raise ValueError("Empty debug response from LLM")

                # Try to extract a clean JSON block.
                # If extraction fails return raw prose — never silently drop.
                json_str = self._extract_json_block(raw)
                if json_str:
                    return json_str, True, False
                return raw, False, False

            except Exception as exc:
                logger.warning(
                    "SoftwareDeveloperAgent._generate_direct_draft (debug) "
                    "failed (%s)",
                    exc,
                )
                return (
                    f"Direct technical response could not be generated ({exc}).",
                    False,
                    True,
                )

        # ── Prose response path ─────────────────────────────────────────────
        base_system = technical_design.system_prompt or _CODEBASE_SYSTEM_PROMPT

        user_prompt = (
            "Provide a direct technical response for this request.\n\n"
            f"REQUEST:\n{request}{design_ref}\n\n"
            "CODEBASE CONTEXT:\n"
            f"{codebase_context}"
        )

        try:
            response = self.chat_fn(
                model    = self.default_model,
                messages = [
                    {"role": "system", "content": base_system},
                    {"role": "user",   "content": user_prompt},
                ],
                options  = _LLM_OPTIONS,
            )
            raw = str(
                (response or {}).get("message", {}).get("content", "")
            ).strip()
            if not raw:
                raise ValueError("Empty prose response from LLM")
            return raw, False, False

        except Exception as exc:
            logger.warning(
                "SoftwareDeveloperAgent._generate_direct_draft (prose) "
                "failed (%s)",
                exc,
            )
            return (
                f"Direct technical response could not be generated ({exc}).",
                False,
                True,
            )

    # ------------------------------------------------------------------
    # JSON extraction
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_json_block(text: str) -> str:
        """
        Extract the first valid JSON object from an LLM response.

        llama3.2 often wraps JSON in prose or code fences.  Three attempts:
          1. Direct parse — model output is already clean JSON.
          2. ```json ... ``` fence — extract inner block.
          3. First { ... } span — pull outermost braces regardless of fencing.

        Returns the raw JSON string if a valid object is found, else "".
        Source: developer_orchestrator.py:319  _extract_json_block()
        Structural change: promoted from instance method to @staticmethod.
        """
        stripped = text.strip()

        # Attempt 1: already clean JSON
        try:
            json.loads(stripped)
            return stripped
        except (json.JSONDecodeError, ValueError):
            pass

        # Attempt 2: fenced block  ```json ... ``` or ``` ... ```
        m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", stripped, re.DOTALL)
        if m:
            candidate = m.group(1).strip()
            try:
                json.loads(candidate)
                return candidate
            except (json.JSONDecodeError, ValueError):
                pass

        # Attempt 3: outermost { ... } span
        start = stripped.find("{")
        end   = stripped.rfind("}")
        if start != -1 and end > start:
            candidate = stripped[start : end + 1]
            try:
                json.loads(candidate)
                return candidate
            except (json.JSONDecodeError, ValueError):
                pass

        return ""

    # ------------------------------------------------------------------
    # Debug request detection
    # ------------------------------------------------------------------

    @staticmethod
    def _is_debug_request(request_text: str) -> bool:
        """
        Return True when the request text contains debug/bug-fix intent.

        Source: inline detection in developer_orchestrator.py:248-252
        (_generate_direct_solution — is_debug computation block).
        Extracted to a static method for testability.
        """
        _DEBUG_HINTS = (
            "debug", "bug", "fix", "hata", "error", "exception",
            "traceback", "stack trace", "neden çalışmıyor",
            "neden calısmiyor", "why is it failing", "why does it fail",
        )
        lower = (request_text or "").lower()
        return any(hint in lower for hint in _DEBUG_HINTS)
