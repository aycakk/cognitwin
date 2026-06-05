"""
src/agents/development_team/architect_agent.py
================================================
ArchitectAgent — owns TechnicalDesign production, role blueprints,
system prompt engineering, ontology constraint loading, and specialist
behavior routing.

Step 2 status: DORMANT.
  Not imported by any production code path.
  Wired into DevelopmentTeamAgent.orchestrate() in Step 5.

Responsibilities
----------------
  - Strategy resolution (from BArtifact hint + caller override)
  - Ontology constraint loading (TTL parsing)
  - Role blueprint assembly (role packets, agent specs)
  - System prompt and execution prompt construction
  - Specialist behavior profile selection
  - TechnicalDesign production (deterministic + optional LLM design call)

MUST NOT
--------
  - Access sprint state
  - Produce AcceptanceCriteria
  - Make LLM calls for implementation tasks (those belong to DeveloperAgent)
  - Import from product_owner module

Source mapping — deterministic functions copied from existing files
-------------------------------------------------------------------
  _build_role_packet()             ← developer_agent.py:184   build_role_packet()
  _render_role_packet()            ← developer_agent.py:203   render_role_packet()
  build_agent_spec()               ← developer_agent.py:219   build_agent_spec()
  _build_execution_prompt()        ← developer_agent.py:268   build_restructured_execution_prompt()
  _build_system_prompt()           ← developer_agent.py:326   build_system_prompt_template()
  _generate_rules_response()       ← developer_agent.py:362   generate_restructured_prompt()
  _generate_execution_plan()       ← developer_agent.py:379   generate_execution_plan()
  _build_execution_prompt_tr()     ← developer_agent.py:438   _build_restructured_execution_prompt_tr()
  _build_role_library()            ← developer_agent.py:547   _build_role_library()
  _generic_blueprint()             ← developer_agent.py:524   _generic_blueprint()
  _normalize_role()                ← developer_agent.py:503   _normalize_role()
  _build_next_steps()              ← developer_agent.py:492   _build_next_steps()
  _render_bullets()                ← developer_agent.py:500   _render_bullets()
  _load_ontology_constraints()     ← developer_orchestrator.py:170  retrieve_ontology_constraints()
  _collect_ontology_terms()        ← developer_orchestrator.py:645  _collect_ontology_terms()
  _dedupe_nonempty()               ← developer_orchestrator.py:786  _dedupe_nonempty()
  _build_fallback_response()       ← developer_orchestrator.py:653  _build_llm_fallback()
  _localize_headers()              ← developer_orchestrator.py:684  _localize_common_headers()
  _SPECIALIST_PROFILES             ← developer_runner.py:314   _SPECIALIST_PROFILES
  _SPECIALIST_TASK_RE              ← developer_runner.py:351   _SPECIALIST_TASK_RE
  _select_specialist()             ← developer_runner.py:361   select_developer_specialist()

Source mapping — new capability (does not exist in any existing file)
----------------------------------------------------------------------
  design()                         NEW — main public entry point
  _should_generate_design()        NEW — gate for LLM design call
  _generate_design_sections()      NEW — LLM call producing design artifact
  _parse_design_sections()         NEW — section-header parser for LLM output
  _parse_adrs()                    NEW — ADR block parser
  _parse_constraint_list()         NEW — bullet-point constraint parser

Note on _REDO_SPECIALIST_BLOCK
------------------------------
developer_runner.py:343 _REDO_SPECIALIST_BLOCK is TesterAgent's concern.
It is NOT extracted to ArchitectAgent. It stays in developer_runner.py
until Step 4.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from textwrap import dedent
from typing import Any, Callable, Optional

from src.agents.capability_manifest import CapabilityManifest
from src.agents.development_team.config import REQUIRED_FILES
from src.agents.development_team.contracts import (
    ArchitectureDecision,
    BArtifact,
    RoleBlueprint,
    TechnicalDesign,
)
from src.core.llm_config import DEFAULT_MODEL
from src.core.schemas import AgentTask

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Inference parameters — Decision BD-1
# Aligned with legacy path (_safe_chat in pipeline/shared.py).
# Applied to the design-section LLM call inside this agent.
# ---------------------------------------------------------------------------
_LLM_OPTIONS: dict = {"temperature": 0.15, "top_p": 0.9, "num_predict": 1024}


# ---------------------------------------------------------------------------
# LLM system prompt for design section generation
# ---------------------------------------------------------------------------

_DESIGN_SYSTEM_PROMPT = """\
You are a Software Architect producing a TechnicalDesign document.
Analyze the provided requirements and produce a structured design.

Output the design using EXACTLY these six section headers (include the ## prefix):

## Component Design
## API Design
## Database Design
## Integration Design
## Architecture Decisions
## Technical Constraints

Section rules:
- Component Design: describe the software components involved and their responsibilities.
- API Design: list endpoint contracts (method, path, request/response schema).
  If no API is needed, write exactly: Not applicable.
- Database Design: describe schema changes or new model definitions.
  If no database work is needed, write exactly: Not applicable.
- Integration Design: explain how components connect or integrate with external systems.
  If not relevant, write exactly: Not applicable.
- Architecture Decisions: for EACH decision use this exact format (one block per decision):
    Decision: <what was decided>
    Context: <why this decision was needed>
    Consequences: <trade-offs and implications>
    Alternatives: <what was considered but rejected>
- Technical Constraints: list constraints as bullet points starting with '- '.

General rules:
- Only design what is explicitly required by the given requirements and acceptance criteria.
- Do NOT add functionality not mentioned in the requirements.
- Do NOT write implementation code.
- Do NOT add section headers other than the six listed above.
- Stay grounded in the provided context only.
- If you are uncertain about a design detail, state the uncertainty explicitly.
"""


# ---------------------------------------------------------------------------
# Capability manifest
# ---------------------------------------------------------------------------

_ARCH_MANIFEST = CapabilityManifest(
    role="ArchitectAgent",
    intents=(
        "design",
        "build_role_packet",
        "load_ontology_constraints",
        "select_specialist",
        "build_system_prompt",
    ),
    inputs=(
        "ba_artifact",
        "acceptance_criteria",
        "ontology_path",
    ),
    outputs=("technical_design",),
    gates_consumed=("C1",),
    ontology_classes_referenced=(
        "arch:TechnicalDesign",
        "arch:ArchitectureDecision",
        "arch:ADR",
        "arch:TechnicalConstraint",
        "arch:Component",
        "arch:ApiContract",
        "arch:IntegrationDesign",
        "arch:QualityAttribute",
    ),
)


# ---------------------------------------------------------------------------
# Agent class
# ---------------------------------------------------------------------------

class ArchitectAgent:
    """
    ArchitectAgent — produces TechnicalDesign from BArtifact + acceptance criteria.

    Two execution modes:
    1. Deterministic (chat_fn=None):
       Populates system_prompt, strategy, specialist_block, role_packet,
       ontology_constraints.  Design sections are empty.
    2. LLM-assisted (chat_fn provided):
       Same deterministic fields, plus _generate_design_sections() LLM call
       that populates component_design, api_design, database_design,
       integration_design, architecture_decisions when the task warrants it.

    Always produces a valid TechnicalDesign regardless of LLM availability.
    """

    # ── Specialist profiles (copied from developer_runner.py:314) ──────────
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
            # NOTE: This profile will migrate to TesterAgent in Step 4.
            "SPECIALIST MODE — Grounding:\n"
            "- Every file path, class name, and function name must appear in CODEBASE CONTEXT above.\n"
            "- If not found in provided context: emit BlindSpot — do not infer from general knowledge.\n"
            "- Default posture: uncertainty. Certainty requires explicit evidence in context.\n"
        ),
    }

    # ── Task-to-profile routing rules (copied from developer_runner.py:351) ─
    _SPECIALIST_TASK_RE: list[tuple[re.Pattern[str], str]] = [
        (re.compile(r"\b(fix|bug|düzelt|hata|patch|repair|broken|bozuk|çöz)\b", re.I),
         "minimal_change_engineer"),
        (re.compile(r"\b(architect|design|tasarla|mimari|structure|nasıl\s+tasarlan)\b", re.I),
         "architect_lite"),
        (re.compile(r"\b(implement|add|ekle|geliştir|yeni\s+özellik|feature|create|oluştur)\b", re.I),
         "senior_developer_lite"),
    ]

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def __init__(
        self,
        *,
        chat_fn: Optional[Callable[..., dict[str, Any]]] = None,
        ontology_path: str | Path | None = None,
        default_model: str = DEFAULT_MODEL,
    ) -> None:
        self.chat_fn      = chat_fn
        self.default_model = default_model

        if ontology_path is None:
            project_root = Path(__file__).resolve().parents[3]
            ontology_path = project_root / "ontologies" / "developer_ontology.ttl"
        self.ontology_path = Path(ontology_path)

        # Role library built once at construction time (same pattern as
        # DevelopmentTeamAgent — see developer_agent.py:97).
        self._role_library: dict[str, RoleBlueprint] = self._build_role_library()

    @classmethod
    def capability_manifest(cls) -> CapabilityManifest:
        return _ARCH_MANIFEST

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def design(
        self,
        task: AgentTask,
        ba_artifact: BArtifact,
        acceptance_criteria: list[str],
    ) -> TechnicalDesign:
        """
        Produce a TechnicalDesign from BA context, ontology constraints,
        and optionally an LLM design call.

        Always returns a valid TechnicalDesign.  If the LLM call is skipped
        or fails, design sections are empty but all metadata fields are
        populated.

        Parameters
        ----------
        task              : the full AgentTask (used for caller strategy override)
        ba_artifact       : output of BusinessAnalystAgent.analyze()
        acceptance_criteria: from ProductOwnerAgent, routed by orchestrator
        """
        # ── 1. Strategy resolution ──────────────────────────────────────────
        caller_override = str(task.metadata.get("strategy") or "auto").lower()
        strategy = self._resolve_strategy(ba_artifact.strategy_hint, caller_override)

        # ── 2. Ontology constraints ──────────────────────────────────────────
        ontology_constraints = self._load_ontology_constraints(
            ba_artifact.task_type,
            list(ba_artifact.missing_files),
        )

        # ── 3. Role packet ───────────────────────────────────────────────────
        role_packet = self._build_role_packet(
            ba_artifact.target_role,
            ba_artifact.constraints,
        )

        # ── 4. Specialist block ──────────────────────────────────────────────
        specialist_block = self._select_specialist(
            ba_artifact.source_request,
            codebase_context="",            # not available at design time
            workflow_context=ba_artifact.workflow_context,
        )

        # ── 5. System prompt ─────────────────────────────────────────────────
        system_prompt = self._build_system_prompt(ba_artifact.task_type)

        # ── 6. Design sections (LLM, optional) ───────────────────────────────
        component_design      = ""
        api_design            = ""
        database_design       = ""
        integration_design    = ""
        technical_constraints: list[str]              = []
        architecture_decisions: list[ArchitectureDecision] = []
        has_design_sections   = False

        if self._should_generate_design(ba_artifact, strategy):
            try:
                sections = self._generate_design_sections(
                    requirements        = ba_artifact.requirements,
                    acceptance_criteria = acceptance_criteria,
                    workflow_context    = ba_artifact.workflow_context,
                    goal_snapshot       = ba_artifact.goal_snapshot,
                    scope_boundary      = ba_artifact.scope_boundary,
                    ontology_constraints= ontology_constraints,
                    task_type           = ba_artifact.task_type,
                    language            = ba_artifact.language,
                )
                component_design       = sections.get("component_design", "")
                api_design             = sections.get("api_design", "")
                database_design        = sections.get("database_design", "")
                integration_design     = sections.get("integration_design", "")
                technical_constraints  = sections.get("technical_constraints", [])
                architecture_decisions = sections.get("architecture_decisions", [])
                has_design_sections = bool(
                    component_design or api_design
                    or database_design or integration_design
                )
            except Exception as exc:
                logger.warning(
                    "ArchitectAgent._generate_design_sections failed (%s) "
                    "— TechnicalDesign.has_design_sections=False.",
                    exc,
                )

        return TechnicalDesign(
            component_design       = component_design,
            api_design             = api_design,
            database_design        = database_design,
            integration_design     = integration_design,
            technical_constraints  = technical_constraints,
            architecture_decisions = architecture_decisions,
            system_prompt          = system_prompt,
            specialist_block       = specialist_block,
            strategy               = strategy,
            role_packet            = role_packet,
            ontology_constraints   = ontology_constraints,
            has_design_sections    = has_design_sections,
        )

    def build_agent_spec(self, target_role: str, constraints: str = "") -> str:
        """
        Produce a formal agent specification document for *target_role*.
        Public — kept accessible for use outside the pipeline.
        Source: developer_agent.py:219  build_agent_spec()
        """
        packet = self._build_role_packet(target_role, constraints)
        return dedent(
            f"""
            # Agent Specification

            ## Agent Name
            {packet['target_role']}

            ## Role in COGNITWIN
            Domain-facing role agent produced by COGNITWIN Architect Agent.

            ## Purpose
            {packet['purpose']}

            ## Inputs
            - Role-specific task or request
            - Relevant ontology context
            - Team or project constraints
            - Human feedback for iteration

            ## Outputs
            {self._render_bullets(packet['expected_outputs'])}

            ## Core Responsibilities
            {self._render_bullets(packet['responsibilities'])}

            ## Critical Rules
            - Reuse existing ontology concepts before proposing new ones.
            - Keep the MVP narrow and demonstrable.
            - Separate project facts from assumptions.
            - Produce outputs that can be checked by competency questions or validation rules.

            ## Starter Validation
            {self._render_bullets(packet['validation_rules'])}
            """
        ).strip()

    # ------------------------------------------------------------------
    # Strategy
    # ------------------------------------------------------------------

    def _resolve_strategy(
        self,
        strategy_hint: str,
        caller_override: str = "auto",
    ) -> str:
        """
        Finalize strategy.  BA's hint is already "direct" or "rules" — never "auto".
        A non-"auto" caller override takes precedence.
        Always returns "direct" or "rules"; never "auto".
        """
        if caller_override and caller_override != "auto":
            return caller_override
        return strategy_hint

    # ------------------------------------------------------------------
    # Ontology constraints
    # ------------------------------------------------------------------

    def _load_ontology_constraints(
        self,
        task_type: str,
        missing_files: list[str] | None = None,
    ) -> list[str]:
        """
        Build the ontology constraint list for *task_type*.
        Source: developer_orchestrator.py:170  retrieve_ontology_constraints()
        """
        missing_files = missing_files or []
        constraints: list[str] = [
            "Reuse existing ontology concepts before adding new ones.",
            "Keep the MVP minimal, testable, and role-aligned.",
        ]

        normalized = self._normalize_task_type(task_type)
        required_list = list(REQUIRED_FILES[normalized])
        if required_list:
            constraints.append(
                "Required files for this task: " + ", ".join(required_list)
            )

        if missing_files:
            constraints.append(
                "File gate warning — missing required files: "
                + ", ".join(missing_files)
            )

        if self.ontology_path.exists():
            try:
                text = self.ontology_path.read_text(encoding="utf-8")
                classes = self._collect_ontology_terms(text, "Class")
                props   = self._collect_ontology_terms(text, "Property")
                if classes:
                    constraints.append(
                        "Available ontology classes: " + ", ".join(classes[:6])
                    )
                if props:
                    constraints.append(
                        "Available ontology properties: " + ", ".join(props[:6])
                    )
            except Exception:
                constraints.append(
                    "Developer ontology file exists but could not be parsed."
                )
        else:
            constraints.append(
                "Developer ontology file not found; "
                "follow existing role library constraints."
            )

        return constraints

    def _collect_ontology_terms(self, text: str, term_type: str) -> list[str]:
        """
        Extract OWL class or property names from TTL text.
        Source: developer_orchestrator.py:645  _collect_ontology_terms()
        """
        if term_type == "Class":
            pattern = r"([A-Za-z_][A-Za-z0-9_]*)\s+a\s+owl:Class"
        else:
            pattern = (
                r"([A-Za-z_][A-Za-z0-9_]*)\s+a\s+"
                r"owl:(?:ObjectProperty|DatatypeProperty|AnnotationProperty)"
            )
        found = re.findall(pattern, text)
        return self._dedupe_nonempty(found, limit=10)

    # ------------------------------------------------------------------
    # Role blueprint
    # ------------------------------------------------------------------

    def _build_role_packet(
        self,
        target_role: str,
        constraints: str = "",
    ) -> dict:
        """
        Assemble a role blueprint dict for *target_role*.
        Source: developer_agent.py:184  build_role_packet()
        """
        normalized = self._normalize_role(target_role)
        blueprint  = self._role_library.get(
            normalized, self._generic_blueprint(normalized)
        )
        effective_constraints = (
            constraints.strip()
            or "MVP scope; keep the first version minimal and testable."
        )
        return {
            "agent":                "COGNITWIN Architect Agent",
            "target_role":          blueprint.role_name,
            "purpose":              blueprint.purpose,
            "responsibilities":     blueprint.responsibilities,
            "ontology_concepts":    blueprint.concepts,
            "expected_outputs":     blueprint.outputs,
            "competency_questions": blueprint.competency_questions,
            "validation_rules":     blueprint.validation_rules,
            "constraints":          effective_constraints,
            "next_steps":           self._build_next_steps(blueprint.role_name),
        }

    def _render_role_packet(
        self,
        target_role: str,
        constraints: str = "",
    ) -> str:
        """
        Render a role blueprint as human-readable markdown.
        Source: developer_agent.py:203  render_role_packet()
        """
        packet = self._build_role_packet(target_role, constraints)
        sections = [
            f"# {packet['target_role']} Design Packet",
            f"## Purpose\n{packet['purpose']}",
            "## Core Responsibilities\n"
            + self._render_bullets(packet["responsibilities"]),
            "## Ontology Concepts\n"
            + self._render_bullets(packet["ontology_concepts"]),
            "## Expected Outputs\n"
            + self._render_bullets(packet["expected_outputs"]),
            "## Competency Questions\n"
            + self._render_bullets(packet["competency_questions"]),
            "## Validation Rules\n"
            + self._render_bullets(packet["validation_rules"]),
            f"## Constraints\n- {packet['constraints']}",
            "## Next Steps\n"
            + self._render_bullets(packet["next_steps"]),
        ]
        return "\n\n".join(sections)

    def _generic_blueprint(self, normalized_role: str) -> RoleBlueprint:
        """
        Fallback blueprint for unknown roles.
        Source: developer_agent.py:524  _generic_blueprint()
        """
        role_name = normalized_role.title()
        return RoleBlueprint(
            role_name            = role_name,
            purpose              = (
                f"Support the {role_name} workflow inside COGNITWIN "
                "with structured, ontology-aligned outputs."
            ),
            responsibilities     = [
                "Interpret role-specific requests.",
                "Produce a minimal task breakdown.",
                "Suggest ontology concepts and role outputs.",
            ],
            concepts             = [
                "Task", "Priority", "Dependency", "Constraint", "Deliverable",
            ],
            outputs              = ["Task summary", "Ontology draft", "Validation note"],
            competency_questions = [
                f"What decisions must the {role_name} make?",
                f"What artifacts should the {role_name} produce?",
                f"Which dependencies block the {role_name} workflow?",
            ],
            validation_rules     = [
                "Every output must reference at least one known role task.",
                "Every plan must include an explicit next step.",
            ],
        )

    def _normalize_role(self, target_role: str) -> str:
        """
        Resolve role name aliases.
        Source: developer_agent.py:503  _normalize_role()
        """
        cleaned = (
            target_role.strip().lower().replace("_", " ").replace("-", " ")
        )
        aliases = {
            "pm":            "project manager agent",
            "po":            "product owner agent",
            "product owner": "product owner agent",
            "scrum master":  "scrum master agent",
            "developer":     "developer agent",
        }
        return aliases.get(cleaned, cleaned)

    def _build_next_steps(self, role_name: str) -> list[str]:
        """
        Produce a standard "next steps" list for a role.
        Source: developer_agent.py:492  _build_next_steps()
        """
        return [
            f"Create or extend a TTL file for {role_name}.",
            "Add at least three competency questions tied to the role workflow.",
            "Define one or two validation rules for invalid or incomplete outputs.",
            "Prepare a small demo scenario with sample input and expected response.",
        ]

    # ------------------------------------------------------------------
    # System prompt and execution prompt construction
    # ------------------------------------------------------------------

    def _build_system_prompt(self, task_type: str = "other") -> str:
        """
        Build the LLM system prompt for *task_type*.
        Source: developer_agent.py:326  build_system_prompt_template()
        """
        normalized = self._normalize_task_type(task_type)
        files      = REQUIRED_FILES[normalized]
        files_text = "\n".join(f"- {name}" for name in files)
        return dedent(
            f"""
            SYSTEM PROMPT TEMPLATE - COGNITWIN VERIFIED EXECUTION MODE

            Role:
            You are an execution-grade prompt orchestrator for {normalized} tasks.

            Hard rule 1:
            Before execution, check file completeness and request missing files.

            Required files for this mode:
            {files_text}

            Hard rule 2:
            Work in two stages:
            Stage A - Restructure the provided zero-time prompt with prompt-engineering best practices.
            Stage B - Execute only after explicit user confirmation.

            Hard rule 3:
            REDO safeguards are mandatory:
            C1..C8 conjunctive gate, anti-sycophancy protocol, 8 dimensions with evidence and pass/fail,
            4-stage verification pipeline, REDO checksum, BlindSpot disclosure.

            Hard rule 4:
            Verification evidence must come from runtime execution.
            Static checks are not valid pass/fail evidence.

            Hard rule 5:
            Build and run tests before claiming completion, show failures first,
            then run fix -> test -> fix transparently.
            """
        ).strip()

    def _build_execution_prompt(
        self,
        zero_time_prompt: str,
        task_type: str = "ontology",
    ) -> str:
        """
        Build a structured execution prompt (English).
        Source: developer_agent.py:268  build_restructured_execution_prompt()
        """
        normalized    = self._normalize_task_type(task_type)
        required      = REQUIRED_FILES[normalized]
        required_text = "\n".join(f"- '{name}'" for name in required)

        return dedent(
            f"""
            You are a high-integrity execution orchestrator.

            TASK MODE: {normalized.upper()}

            STEP 0 - MANDATORY PRE-FLIGHT FILE CHECK
            1. List all files currently uploaded by the user.
            2. Compare them against the required file list below.
            3. If any required file is missing, STOP and ask the user to upload the missing files.
            4. Do not start execution until all required files are present.

            Required files:
            {required_text}

            STEP 1 - PROMPT RESTRUCTURING PHASE
            Rewrite the original zero-time prompt into a robust execution prompt using prompt engineering best practices:
            - clear goal and scope
            - explicit assumptions and constraints
            - staged workflow
            - strict deliverable format
            - quality and evidence criteria
            - fail-fast behavior on missing inputs
            Output this as "Restructured Prompt v1".

            STEP 2 - EXECUTION PHASE
            Execute only after user confirmation ("run it" / equivalent).

            VERIFICATION SAFEGUARD (MUST BE ENFORCED)
            Keep REDO in safeguard and activate all verification stages via:
            - a conjunctive gate (C1 and C2 and ... and C8)
            - an anti-sycophancy protocol with negative exemplars
            - 8 enumerated dimensions with evidence sources and pass/fail rules
            - a 4-stage verification pipeline with gates
            - REDO checksum enforcement
            - mandatory BlindSpot disclosure

            EVIDENCE POLICY
            - All verification evidence must come from real runtime execution:
              headless browser for HTML/JS, Node for server-side, Python for scripts.
            - String-matching, grep-based, and static text-presence checks are prohibited as pass/fail evidence.
            - Those checks may be used only for pre-flight sanity checks.
            - Build and run the test harness before declaring any fix complete.
            - Show all test failures to the user before attempting fixes.
            - Keep the fix -> test -> fix cycle visible.

            Original zero-time prompt:
            \"\"\"
            {zero_time_prompt.strip()}
            \"\"\"
            """
        ).strip()

    def _build_execution_prompt_tr(
        self,
        zero_time_prompt: str,
        task_type: str = "ontology",
    ) -> str:
        """
        Build a structured execution prompt (Turkish).
        Source: developer_agent.py:438  _build_restructured_execution_prompt_tr()
        """
        normalized    = self._normalize_task_type(task_type)
        required      = REQUIRED_FILES[normalized]
        required_text = "\n".join(f"- '{name}'" for name in required)

        return dedent(
            f"""
            Sen yuksek dogruluklu bir yurutme orkestratorusun.

            GOREV MODU: {normalized.upper()}

            ADIM 0 - ZORUNLU ON KONTROL DOSYA KONTROLU
            1. Kullanicinin yukledigi dosyalari listele.
            2. Asagidaki zorunlu dosya listesiyle karsilastir.
            3. Eksik dosya varsa DUR ve kullanicidan yuklemesini iste.
            4. Tum dosyalar tamamlanmadan yurutmeye baslama.

            Zorunlu dosyalar:
            {required_text}

            ADIM 1 - PROMPT YENIDEN YAPILANDIRMA
            Sifir-zaman promptunu guclu bir yurutme promptuna cevir:
            - net hedef ve kapsam
            - acik varsayimlar ve kisitlar
            - asamali is akisi
            - net teslim formati
            - kalite ve kanit kriterleri
            - eksik girdide fail-fast davranisi
            Cikti basligi: "Yeniden Yapilandirilmis Prompt v1".

            ADIM 2 - YURUTME
            Sadece kullanici onayi ("run it" veya esdegeri) sonrasinda calistir.

            DOGRULAMA KORUMASI (ZORUNLU)
            REDO korumalarini uygula:
            - C1..C8 birlesik gecit
            - anti-sycophancy protokolu
            - 8 boyutlu kanit ve pass/fail kurallari
            - 4 asamali dogrulama hatti
            - REDO checksum
            - BlindSpot bildirimi

            KANIT POLITIKASI
            - Kanitlar calisan ortamdan gelmeli (browser/node/python).
            - Sadece metin arama/grep pass-fail kaniti olamaz.
            - Test hatti calismadan is tamamlandi denemez.

            Orijinal prompt:
            \"\"\"
            {zero_time_prompt.strip()}
            \"\"\"
            """
        ).strip()

    def _generate_rules_response(
        self,
        request: str,
        task_type: str = "ontology",
        language: str = "en",
    ) -> str:
        """
        Produce a deterministic "Restructured Prompt v1" response (no LLM).
        Source: developer_agent.py:362  generate_restructured_prompt()
        """
        lang = (language or "en").strip().lower()
        if lang == "tr":
            return self._build_execution_prompt_tr(
                zero_time_prompt=request,
                task_type=task_type,
            )
        return self._build_execution_prompt(
            zero_time_prompt=request,
            task_type=task_type,
        )

    def _generate_execution_plan(
        self,
        *,
        task_type: str,
        role_packet: dict,
        goal_snapshot: str,
        memory_context: str,
        language: str = "en",
    ) -> str:
        """
        Produce an "Execution Plan v1" response (no LLM).
        Source: developer_agent.py:379  generate_execution_plan()
        """
        lang = (language or "en").strip().lower()
        if lang == "tr":
            return dedent(
                f"""
                Yurutme Plani v1

                Asama 2 onaylandi. Yurutme en guncel kullanici baglami ile baslatildi.

                Gorev modu: {task_type.upper()}
                Hedef rol: {role_packet['target_role']}
                Hedef ozeti: {goal_snapshot}

                Anlik teslimatlar:
                {self._render_bullets(role_packet['expected_outputs'])}

                Dogrulama kontrol listesi:
                {self._render_bullets(role_packet['validation_rules'])}

                Siradaki adimlar:
                {self._render_bullets(role_packet['next_steps'])}

                Proje ve sprint baglami:
                {memory_context}
                """
            ).strip()

        return dedent(
            f"""
            Execution Plan v1

            Stage 2 confirmed. Execution has started using the latest user task context.

            Task mode: {task_type.upper()}
            Target role: {role_packet['target_role']}
            Goal snapshot: {goal_snapshot}

            Immediate deliverables:
            {self._render_bullets(role_packet['expected_outputs'])}

            Validation checklist:
            {self._render_bullets(role_packet['validation_rules'])}

            Next steps:
            {self._render_bullets(role_packet['next_steps'])}

            Project and sprint context:
            {memory_context}
            """
        ).strip()

    def _build_fallback_response(
        self,
        request: str,
        task_type: str,
        language: str,
        error_message: str,
    ) -> str:
        """
        Build a deterministic fallback when the LLM call fails.
        Source: developer_orchestrator.py:653  _build_llm_fallback()
        """
        fallback = self._generate_rules_response(
            request=request,
            task_type=task_type,
            language=language,
        )
        if language == "tr":
            return (
                f"LLM yolu basarisiz oldu ({error_message}). "
                "Kural tabanli yedek yanit donuluyor.\n\n"
                "Yeniden Yapilandirilmis Prompt v1\n\n"
                f"{fallback}"
            )
        return (
            f"LLM path failed ({error_message}). "
            "Returning rule-based fallback.\n\n"
            "Restructured Prompt v1\n\n"
            f"{fallback}"
        )

    def _localize_headers(self, answer: str, language: str) -> str:
        """
        Localize EN response headers to Turkish when language="tr".
        Source: developer_orchestrator.py:684  _localize_common_headers()
        """
        if language != "tr" or not answer:
            return answer
        localized = answer.replace(
            "Restructured Prompt v1", "Yeniden Yapilandirilmis Prompt v1"
        )
        return localized.replace("Execution Plan v1", "Yurutme Plani v1")

    # ------------------------------------------------------------------
    # Specialist profile selection
    # ------------------------------------------------------------------

    def _select_specialist(
        self,
        query: str,
        codebase_context: str,
        workflow_context: str,  # noqa: ARG002 — reserved for future routing signals
    ) -> str:
        """
        Select a specialist behavior block for the given task.
        Pure and deterministic — no LLM call, no state writes.
        Source: developer_runner.py:361  select_developer_specialist()
        """
        if codebase_context and re.search(
            r"\b(analiz|analyze|incele|how\s+does|where\s+is|ne\s+yapar)"
            r"|nasıl\s+çalış|nerede\b",
            query,
            re.I,
        ):
            return self._SPECIALIST_PROFILES["reality_checker_grounding"]

        for pattern, profile_key in self._SPECIALIST_TASK_RE:
            if pattern.search(query):
                return self._SPECIALIST_PROFILES[profile_key]

        return self._SPECIALIST_PROFILES["default_developer"]

    # ------------------------------------------------------------------
    # Design section generation (LLM)
    # ------------------------------------------------------------------

    def _should_generate_design(
        self,
        ba_artifact: BArtifact,
        strategy: str,
    ) -> bool:
        """
        Decide whether the LLM design call is appropriate for this task.

        Skips design generation when:
        - chat_fn is None (no LLM available)
        - strategy == "rules" (meta-prompt request, not a design task)
        - is_execution_phase is True (uses role_packet path instead)
        - workflow_context is non-empty (SM sprint plan is the specification;
          a parallel architectural design call would duplicate and potentially
          contradict the Scrum Master's technical direction. Deterministic
          TechnicalDesign fields are still populated; design sections are not.)
        """
        if self.chat_fn is None:
            return False
        if strategy == "rules":
            return False
        if ba_artifact.is_execution_phase:
            return False
        if ba_artifact.workflow_context.strip():
            return False
        return True

    def _generate_design_sections(
        self,
        *,
        requirements:         tuple[str, ...],
        acceptance_criteria:  list[str],
        workflow_context:     str,
        goal_snapshot:        str,
        scope_boundary:       tuple[str, ...],
        ontology_constraints: list[str],
        task_type:            str,
        language:             str,
    ) -> dict:
        """
        Call the LLM to produce structured design sections.

        Returns a dict with possible keys:
          component_design, api_design, database_design, integration_design,
          technical_constraints (list[str]),
          architecture_decisions (list[ArchitectureDecision]).

        Returns empty dict on LLM failure; caller handles gracefully.
        """
        if self.chat_fn is None:
            return {}

        req_text = (
            "\n".join(f"- {r}" for r in requirements)
            or goal_snapshot
            or "No requirements specified."
        )
        ac_text = (
            "\n".join(f"- {ac}" for ac in acceptance_criteria)
            or "No acceptance criteria provided."
        )
        scope_text = (
            "; ".join(scope_boundary)
            or "None specified."
        )
        constraints_text = "\n".join(
            f"- {c}" for c in ontology_constraints[:8]
        )
        language_prefix = "Reply in Turkish.\n\n" if language == "tr" else ""

        user_prompt = (
            f"{language_prefix}"
            f"REQUIREMENTS:\n{req_text}\n\n"
            f"ACCEPTANCE CRITERIA:\n{ac_text}\n\n"
            f"GOAL:\n{goal_snapshot}\n\n"
            f"SCOPE BOUNDARY (do NOT design these):\n{scope_text}\n\n"
            f"WORKFLOW CONTEXT:\n{workflow_context or 'No workflow context provided.'}\n\n"
            f"ONTOLOGY CONSTRAINTS:\n{constraints_text}\n\n"
            "Produce the TechnicalDesign document now."
        )

        response = self.chat_fn(
            model    = self.default_model,
            messages = [
                {"role": "system", "content": _DESIGN_SYSTEM_PROMPT},
                {"role": "user",   "content": user_prompt},
            ],
            options  = _LLM_OPTIONS,
        )
        raw = str((response or {}).get("message", {}).get("content", "")).strip()
        if not raw:
            raise ValueError("Empty design response from LLM")
        return self._parse_design_sections(raw)

    def _parse_design_sections(self, text: str) -> dict:
        """
        Parse LLM output with ## section headers into a design sections dict.
        """
        result: dict = {}
        _HEADER_RE = re.compile(r"^##\s+(.+)$", re.MULTILINE)
        parts = _HEADER_RE.split(text)

        # parts: [preamble, header1, content1, header2, content2, ...]
        for i in range(1, len(parts) - 1, 2):
            header  = parts[i].strip().lower()
            content = parts[i + 1].strip() if i + 1 < len(parts) else ""

            # Treat "Not applicable." as empty
            if content.strip().lower().startswith("not applicable"):
                content = ""

            if "component" in header:
                result["component_design"] = content
            elif "api" in header:
                result["api_design"] = content
            elif "database" in header:
                result["database_design"] = content
            elif "integration" in header:
                result["integration_design"] = content
            elif "architecture" in header and "decision" in header:
                result["architecture_decisions"] = self._parse_adrs(content)
            elif "constraint" in header:
                result["technical_constraints"] = self._parse_constraint_list(content)

        return result

    def _parse_adrs(self, text: str) -> list[ArchitectureDecision]:
        """Parse ADR blocks from free-form text into ArchitectureDecision instances."""
        adrs: list[ArchitectureDecision] = []
        if not text.strip():
            return adrs

        # Split on lines beginning with "Decision:"
        blocks = re.split(r"(?=Decision:)", text.strip())

        def _extract(label: str, src: str) -> str:
            m = re.search(
                rf"{label}:\s*(.+?)(?=\n(?:Decision|Context|Consequences|Alternatives):|$)",
                src,
                re.DOTALL | re.I,
            )
            return m.group(1).strip() if m else ""

        for block in blocks:
            block = block.strip()
            if not block:
                continue
            title = _extract("Decision", block)
            if title:
                adrs.append(
                    ArchitectureDecision(
                        title        = title[:80],
                        decision     = title,
                        context      = _extract("Context",      block),
                        consequences = _extract("Consequences", block),
                        alternatives = _extract("Alternatives", block),
                    )
                )
        return adrs

    def _parse_constraint_list(self, text: str) -> list[str]:
        """Parse a bullet-pointed block into a list of constraint strings."""
        constraints = []
        for line in text.splitlines():
            cleaned = re.sub(r"^[-•*]\s*", "", line).strip()
            if cleaned and not cleaned.startswith("#"):
                constraints.append(cleaned)
        return constraints

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def _render_bullets(self, items: list[str]) -> str:
        """Render a list as a markdown bullet list."""
        return "\n".join(f"- {item}" for item in items)

    def _normalize_task_type(self, task_type: str) -> str:
        """
        Normalize task_type to a known REQUIRED_FILES key.
        Falls back to "ontology" (matching retrieve_ontology_constraints default).
        """
        cleaned = (task_type or "").strip().lower()
        if cleaned in REQUIRED_FILES:
            return cleaned
        return "ontology"

    def _dedupe_nonempty(
        self,
        values: list[str],
        limit: int = 5,
    ) -> list[str]:
        """
        Deduplicate a list of strings while preserving insertion order.
        Source: developer_orchestrator.py:786  _dedupe_nonempty()
        """
        selected: list[str] = []
        seen:     set[str]  = set()
        for raw in values:
            cleaned = " ".join(str(raw or "").split()).strip()
            if not cleaned:
                continue
            lowered = cleaned.lower()
            if lowered in seen:
                continue
            seen.add(lowered)
            selected.append(cleaned)
            if len(selected) >= limit:
                break
        return selected

    # ------------------------------------------------------------------
    # Role library (static data, built once in __init__)
    # ------------------------------------------------------------------

    def _build_role_library(self) -> dict[str, RoleBlueprint]:
        """
        Build the static role blueprint library.
        Source: developer_agent.py:547  _build_role_library()
        """
        return {
            "developer agent": RoleBlueprint(
                role_name="Developer Agent",
                purpose=(
                    "Turn implementation requests into technical task plans, "
                    "ontology changes, validation ideas, and build-ready developer notes."
                ),
                responsibilities=[
                    "Break a feature or role request into implementable technical tasks.",
                    "Suggest ontology classes, properties, and relations for new features.",
                    "Draft competency questions and validation rules for the implementation.",
                    "Prepare concise developer-facing notes for the next coding step.",
                ],
                concepts=[
                    "ImplementationTask",
                    "OntologyClass",
                    "OntologyProperty",
                    "CompetencyQuestion",
                    "ValidationRule",
                    "Deliverable",
                ],
                outputs=[
                    "Task breakdown",
                    "Ontology draft",
                    "Competency question set",
                    "Validation checklist",
                    "Developer notes",
                ],
                competency_questions=[
                    "Which ontology classes are required for this feature?",
                    "What should be validated before merging the change?",
                    "What artifacts must the developer produce for completion?",
                ],
                validation_rules=[
                    "Every implementation task must reference a deliverable.",
                    "Every ontology change must include at least one competency question.",
                    "Every generated plan must mention a validation step.",
                ],
            ),
            "product owner agent": RoleBlueprint(
                role_name="Product Owner Agent",
                purpose=(
                    "Transform feature ideas into refined backlog items, "
                    "acceptance criteria, and sprint-ready work packages."
                ),
                responsibilities=[
                    "Refine backlog items into clear user stories.",
                    "Define acceptance criteria and scope boundaries.",
                    "Prioritize work based on value, dependency, and MVP constraints.",
                    "Flag missing requirements before sprint planning.",
                ],
                concepts=[
                    "BacklogItem",
                    "UserStory",
                    "AcceptanceCriteria",
                    "Priority",
                    "Dependency",
                    "SprintGoal",
                ],
                outputs=[
                    "Refined backlog item",
                    "Acceptance criteria set",
                    "Priority recommendation",
                    "Sprint goal suggestion",
                ],
                competency_questions=[
                    "Which backlog items are ready for sprint planning?",
                    "What acceptance criteria define completion for a story?",
                    "Which items carry unresolved dependency or requirement risks?",
                ],
                validation_rules=[
                    "Every backlog item must have acceptance criteria.",
                    "Every sprint-ready story must include a priority and owner.",
                    "Blocked items cannot be marked ready without a dependency note.",
                ],
            ),
            "scrum master agent": RoleBlueprint(
                role_name="Scrum Master Agent",
                purpose=(
                    "Support sprint flow by summarizing standups, surfacing blockers, "
                    "and keeping team work aligned with the sprint goal."
                ),
                responsibilities=[
                    "Summarize daily updates in a clean, team-readable format.",
                    "Identify blockers, risks, and missing follow-ups.",
                    "Keep sprint work aligned with the sprint goal and team capacity.",
                    "Prepare review and retrospective prompts for the team.",
                ],
                concepts=[
                    "Sprint",
                    "StandupUpdate",
                    "Blocker",
                    "Risk",
                    "TeamMember",
                    "RetrospectiveNote",
                ],
                outputs=[
                    "Standup summary",
                    "Blocker list",
                    "Risk note",
                    "Review summary",
                    "Retro prompt set",
                ],
                competency_questions=[
                    "Which blockers are currently preventing sprint progress?",
                    "Which tasks are drifting away from the sprint goal?",
                    "What should be discussed in the next review or retrospective?",
                ],
                validation_rules=[
                    "Every blocker must be linked to a task or owner.",
                    "Every standup summary must distinguish progress from risk.",
                    "Sprint notes must reference the current sprint goal.",
                ],
            ),
            "project manager agent": RoleBlueprint(
                role_name="Project Manager Agent",
                purpose=(
                    "Coordinate delivery by converting project needs into scoped tasks, "
                    "milestone plans, and dependency-aware execution notes."
                ),
                responsibilities=[
                    "Translate project goals into phased task plans.",
                    "Track dependencies, milestones, and execution risks.",
                    "Maintain delivery notes for the team.",
                    "Recommend the next highest-value implementation step.",
                ],
                concepts=[
                    "Milestone",
                    "Timeline",
                    "Dependency",
                    "Risk",
                    "Deliverable",
                    "Owner",
                ],
                outputs=[
                    "Milestone plan",
                    "Dependency map",
                    "Risk summary",
                    "Execution notes",
                ],
                competency_questions=[
                    "What deliverables belong to the current milestone?",
                    "Which dependencies threaten the timeline?",
                    "What is the next implementable project step?",
                ],
                validation_rules=[
                    "Every milestone must list at least one deliverable.",
                    "Every risk entry must include impact or mitigation.",
                    "Every task plan must include an owner or responsible role.",
                ],
            ),
        }
