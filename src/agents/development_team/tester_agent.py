"""
src/agents/development_team/tester_agent.py
============================================
TesterAgent — owns validation, gate evaluation, REDO loop orchestration,
repository grounding validation, and ValidationReport production.

Step 4 status: DORMANT.
  Not imported by any production code path.
  Wired into DevelopmentTeamAgent.orchestrate() in Step 5.

Responsibilities
----------------
  - Repository grounding validation of debug JSON output (file + function checks)
  - Repository grounding validation of prose output (file path annotation)
  - Debug result formatting (renders _validation metadata as readable text)
  - Content grounding assessment (word overlap, file path grounding, confidence)
  - Gate array orchestration (calling evaluate_all_gates, owning gate_kwargs)
  - REDO loop orchestration (calling run_redo_loop with developer-specific params)
  - TestCase production from SourceCode + validation context
  - TestResult production — typed result of one validation pass
  - ValidationReport production — final aggregate artifact

MUST NOT
--------
  - Build codebase context (infrastructure — developer_runner.py)
  - Modify gate functions (C1–C8, A1) — src/gates/
  - Modify run_redo_loop() — pipeline/redo.py
  - Access sprint state
  - Call SoftwareDeveloperAgent.implement() during REDO
    (REDO revises draft directly via chat_fn — no new implement() call)
  - Produce AcceptanceCriteria
  - Import from product_owner module

Source mapping — functions copied from existing files
------------------------------------------------------
Every private helper documents its origin file and line number so the
originals can be cleanly removed from the source files in Step 5.

  _REDO_SPECIALIST_BLOCK       ← developer_runner.py:343  _REDO_SPECIALIST_BLOCK
  _REDO_RULES                  ← developer_runner.py:958  redo_rules kwarg value
  _REDO_LIMIT_MESSAGE_TEMPLATE ← developer_runner.py:963  limit_message_template kwarg value
  _validate_debug_artifact()   ← developer_runner.py:630  _validate_debug_result()
  _validate_prose_artifact()   ← developer_runner.py:682  _validate_prose_result()
  _format_debug_artifact()     ← developer_runner.py:762  _format_debug_result()
  _validate_content_grounding()← developer_orchestrator.py:477  validate()

Source mapping — shared infrastructure called (NOT owned) by TesterAgent
-------------------------------------------------------------------------
  evaluate_all_gates()         — gates/evaluator.py (called; not owned)
  run_redo_loop()              — pipeline/redo.py   (called; not owned)

Source mapping — new capability (does not exist in any existing file)
----------------------------------------------------------------------
  test()                       NEW — main public entry point
  _prepare_test_draft()        NEW — grounding annotation dispatch
  _run_content_validation()    NEW — combines grounding + gate evaluation → TestResult
  _make_test_result()          NEW — assembles TestResult from grounding + gate report
  _build_validation_report()   NEW — assembles ValidationReport

Structural changes from source
-------------------------------
  _validate_debug_artifact() vs _validate_debug_result():
    - project_root parameter removed — reads from self.project_root
    - Return type: same dict structure

  _validate_prose_artifact() vs _validate_prose_result():
    - project_root parameter removed — reads from self.project_root
    - Return type: same str structure

  _format_debug_artifact() vs _format_debug_result():
    - No structural change

  _validate_content_grounding() vs validate():
    - request parameter removed (was unused — del request at line 485)
    - solution replaced by draft: str
    - context dict replaced by typed parameters from TestCase
    - MEMORY_NOT_FOUND_TEXT sentinel check removed;
      codebase availability from bool(test_case.codebase_context.strip())
    - Returns same dict: {"checks": …, "issues": …, "confidence": …}

Injectables (constructor)
-------------------------
  chat_fn      — LLM callable (None for deterministic tests)
  project_root — Path to project root (auto-detected from parents[3] if None)
  gate_fn      — gate evaluation callable (defaults to evaluate_all_gates)
                 injected for testability
  blindspot_fn — BlindSpot block builder (injected; avoids pipeline dependency)
  post_process — draft post-processor for REDO loop (injected; defaults to strip)
  default_model

Note on double gate evaluation
-------------------------------
test() calls _run_content_validation() for the initial TestResult, then calls
run_redo_loop() which evaluates gates internally for its loop logic, then calls
_run_content_validation() again for the final TestResult.  Gate evaluation runs
once at each boundary to produce typed TestResult objects, and run_redo_loop()
runs it independently for its internal REDO iteration.  The double evaluation
at boundaries is intentional — TesterAgent needs typed TestResult objects while
run_redo_loop() manages its own internal state.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Callable, Optional

from src.agents.capability_manifest import CapabilityManifest
from src.agents.development_team.contracts import (
    BArtifact,
    SourceCode,
    TechnicalDesign,
    TestCase,
    TestResult,
    ValidationReport,
)
from src.core.llm_config import DEFAULT_MODEL
from src.gates.evaluator import evaluate_all_gates as _default_evaluate_all_gates
from src.pipeline.redo import run_redo_loop
from src.ontology.loader import build_tester_ontology_context

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# REDO constants
# Source: developer_runner.py:343,958,963
# ---------------------------------------------------------------------------

_REDO_SPECIALIST_BLOCK = (
    "Focus revision on the failing gate only:\n"
    "🔴 C4/C2_DEV: Remove any file path, function name, or claim not found in provided context.\n"
    "🔴 C1: Remove all unmasked PII.\n"
    "🟡 C3/C5: Remove out-of-scope or out-of-role content.\n"
    "Do not rewrite sections that passed gates.\n"
)

# Source: developer_runner.py:958-961  redo_rules kwarg value
_REDO_RULES = (
    "Answer ONLY from verified developer context. "
    "If not found: \"Bunu hafizamda bulamadim.\"\n"
    + _REDO_SPECIALIST_BLOCK
)

# Source: developer_runner.py:963-966  limit_message_template kwarg value
_REDO_LIMIT_MESSAGE_TEMPLATE = (
    "Dogrulama basarisiz (Gate {gate}). "
    "Yanit guvenli bicimde teslim edilemiyor.\n"
    "Bunu hafizamda bulamadim."
)

# Fallback system prompt when TestCase.system_prompt is empty.
# Used only for REDO base_messages construction; does not override normal generation.
_TESTER_REDO_FALLBACK_PROMPT = (
    "You are the CogniTwin Developer Agent. Revise your previous response.\n"
    "Answer ONLY from the provided context. Do not speculate or invent.\n"
    "If a file path, class name, or function is not in the provided context, "
    "do not mention it."
)


# ---------------------------------------------------------------------------
# Capability manifest
# ---------------------------------------------------------------------------

_TESTER_MANIFEST = CapabilityManifest(
    role="TesterAgent",
    intents=(
        "test",
        "validate_debug_artifact",
        "validate_prose_artifact",
        "validate_content_grounding",
        "run_redo",
    ),
    inputs=(
        "test_case",
        "ba_artifact",
        "technical_design",
    ),
    outputs=("validation_report",),
    gates_consumed=(
        "C1", "C2_DEV", "C3", "C4", "C5", "C8", "A1",
    ),
    ontology_classes_referenced=(
        "qa:TestCase",
        "qa:TestResult",
        "qa:ValidationReport",
        "qa:GateEvaluation",
        "qa:RedoCycle",
        "qa:AcceptanceCriteriaCheck",
    ),
)


# ---------------------------------------------------------------------------
# Agent class
# ---------------------------------------------------------------------------

class TesterAgent:
    """
    TesterAgent — validates SourceCode artifacts against gates, acceptance
    criteria, and repository grounding constraints.

    Execution flow
    --------------
    1. _prepare_test_draft()  — annotate draft with [NOT FOUND IN REPO] tags
    2. _run_content_validation() — grounding assessment + gate evaluation → TestResult
    3. If passed: build ValidationReport immediately
    4. If failed: run_redo_loop() with REDO-specific params → revised draft
    5. _run_content_validation() on revised draft → final TestResult
    6. _build_validation_report() → ValidationReport

    Always produces a valid ValidationReport regardless of LLM availability.
    When chat_fn is None, REDO is skipped and the initial TestResult is used
    as both initial and final result.
    """

    def __init__(
        self,
        *,
        chat_fn: Optional[Callable[..., Any]] = None,
        project_root: str | Path | None = None,
        default_model: str = DEFAULT_MODEL,
        gate_fn: Optional[Callable] = None,
        blindspot_fn: Optional[Callable] = None,
        post_process: Optional[Callable[[str], str]] = None,
    ) -> None:
        self.chat_fn       = chat_fn
        self.default_model = default_model

        # Gate evaluation callable — injected for testability.
        # Defaults to evaluate_all_gates from gates/evaluator.py.
        self._gate_fn = gate_fn if gate_fn is not None else _default_evaluate_all_gates

        # BlindSpot block builder — injected to avoid pipeline dependency.
        # Defaults to a minimal no-op when not provided.
        self._blindspot_fn = blindspot_fn if blindspot_fn is not None else (
            lambda q, s="": ""
        )

        # Draft post-processor for REDO loop — injected to avoid pipeline dep.
        # Defaults to strip() identity.
        self._post_process = post_process if post_process is not None else (
            lambda s: s.strip() if s else ""
        )

        if project_root is None:
            project_root = Path(__file__).resolve().parents[3]
        self.project_root = Path(project_root)

    @classmethod
    def capability_manifest(cls) -> CapabilityManifest:
        return _TESTER_MANIFEST

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def test(
        self,
        test_case: TestCase,
        *,
        ba_artifact: Optional[BArtifact] = None,
        technical_design: Optional[TechnicalDesign] = None,
    ) -> ValidationReport:
        """
        Validate a SourceCode artifact against gates, acceptance criteria,
        and repository grounding constraints.

        Parameters
        ----------
        test_case       : the test specification (SourceCode + context)
        ba_artifact     : optional; used for is_execution_phase routing in
                          _validate_content_grounding expected-header check
        technical_design: optional; used for strategy routing in expected-header
                          check

        Always returns a valid ValidationReport.  When chat_fn is None, REDO
        is skipped and the initial result is used as both initial and final.
        """
        # Guard: has_fallback — no implementation to validate
        if test_case.source_code.has_fallback:
            fallback_result = TestResult(
                passed           = False,
                gate_results     = {},
                active_gates     = (),
                grounding_checks = {"non_empty_solution": False},
                grounding_issues = (
                    "SourceCode.has_fallback=True — LLM generation failed; "
                    "no implementation to validate.",
                ),
                confidence       = 0.0,
                validated_draft  = "",
                redo_attempt     = 0,
                ac_passed        = False,
                ac_evidence      = "No implementation to validate.",
            )
            return ValidationReport(
                final_draft     = "",
                status          = "failed",
                redo_limit_hit  = False,
                initial_result  = fallback_result,
                final_result    = fallback_result,
                redo_log        = (),
                confidence      = 0.0,
                ac_validated    = False,
            )

        redo_log: list[dict] = []

        # Fetch tester ontology context BEFORE validation — makes TesterAgent ontology-driven.
        # build_tester_ontology_context() queries tester.ttl via rdflib/SPARQL for:
        # TestType individuals, TestCase BDD format, ValidationReport/DefectReport vocabulary.
        # Result is injected into REDO base_messages so LLM revisions are ontology-informed.
        # Silent on failure — returns "[TEST-ONTOLOGY: unavailable]" which is filtered below.
        _tester_onto_raw = build_tester_ontology_context()
        _tester_onto_ctx = (
            "" if _tester_onto_raw.startswith("[TEST-ONTOLOGY:") else _tester_onto_raw
        )

        # Step 1 — Prepare annotated draft
        annotated_draft = self._prepare_test_draft(test_case)

        # Step 2 — Initial content validation → TestResult (attempt 0)
        initial_result = self._run_content_validation(
            annotated_draft, test_case, redo_log, redo_attempt=0,
            ba_artifact=ba_artifact, technical_design=technical_design,
        )

        # Step 3 — If all gates pass on first attempt
        if initial_result.passed:
            return self._build_validation_report(
                test_case, initial_result, initial_result,
                redo_log, False, annotated_draft,
            )

        # Step 4 — REDO loop (skip if no LLM available)
        if self.chat_fn is None:
            return self._build_validation_report(
                test_case, initial_result, initial_result,
                redo_log, False, annotated_draft,
            )

        # Build base_messages from TestCase.system_prompt (TA-D1: Option A).
        # Append tester ontology context so LLM REDO revisions are grounded in
        # tester.ttl vocabulary (TestType, BDD format, DefectReport severity).
        _system_content = test_case.system_prompt or _TESTER_REDO_FALLBACK_PROMPT
        if _tester_onto_ctx:
            _system_content = _system_content + "\n\n" + _tester_onto_ctx
        base_messages = [
            {
                "role":    "system",
                "content": _system_content,
            },
            {
                "role":    "user",
                "content": test_case.query,
            },
        ]

        revised_draft, limit_hit = run_redo_loop(
            annotated_draft,
            base_messages,
            test_case.vector_context,
            test_case.is_vector_empty,
            redo_log,
            agent_role             = test_case.agent_role,
            query                  = test_case.query,
            redo_rules             = _REDO_RULES,
            limit_message_template = _REDO_LIMIT_MESSAGE_TEMPLATE,
            post_process           = self._post_process,
            gate_fn                = self._gate_fn,
            chat_fn                = self.chat_fn,
            blindspot_fn           = self._blindspot_fn,
            session_id             = test_case.session_id,
            gate_kwargs            = {
                "codebase_context":    test_case.codebase_context,
                "acceptance_criteria": list(test_case.acceptance_criteria),
            },
        )

        # Step 5 — REDO limit: return without re-validating the limit message
        if limit_hit:
            return self._build_validation_report(
                test_case, initial_result, initial_result,
                redo_log, True, revised_draft,
            )

        # Step 6 — Final content validation on revised draft
        redo_count = len([r for r in redo_log if r.get("revision_action")])
        final_result = self._run_content_validation(
            revised_draft, test_case, redo_log,
            redo_attempt=max(1, redo_count),
            ba_artifact=ba_artifact, technical_design=technical_design,
        )

        return self._build_validation_report(
            test_case, initial_result, final_result,
            redo_log, False, revised_draft,
        )

    # ------------------------------------------------------------------
    # Draft preparation
    # ------------------------------------------------------------------

    def _prepare_test_draft(self, test_case: TestCase) -> str:
        """
        Annotate the SourceCode.implementation with repository grounding tags.

        Dispatch rules
        --------------
        workflow_mode=True  → return implementation as-is.
            New-project paths do not exist in repo yet — tagging them with
            [NOT FOUND IN REPO] would corrupt the output.  Gate evaluation
            still runs on the unannotated draft.

        is_debug_analysis=True → JSON debug path:
            _validate_debug_artifact() → _format_debug_artifact()

        else → prose path:
            _validate_prose_artifact()
        """
        source = test_case.source_code

        # Workflow mode: skip repository grounding annotation
        if source.workflow_mode:
            return source.implementation

        # Debug JSON path
        if source.is_debug_analysis:
            try:
                parsed = json.loads(source.implementation)
                if isinstance(parsed, dict) and "files_used" in parsed:
                    validated = self._validate_debug_artifact(parsed)
                    return self._format_debug_artifact(validated)
            except (json.JSONDecodeError, ValueError):
                pass
            # Not valid JSON or missing required key — fall through to prose path

        # Prose path (also used when debug JSON is malformed)
        return self._validate_prose_artifact(source.implementation)

    # ------------------------------------------------------------------
    # Content validation
    # ------------------------------------------------------------------

    def _run_content_validation(
        self,
        draft:            str,
        test_case:        TestCase,
        redo_log:         list[dict],
        redo_attempt:     int = 0,
        *,
        ba_artifact:      Optional[BArtifact]      = None,
        technical_design: Optional[TechnicalDesign] = None,
    ) -> TestResult:
        """
        Combine content grounding assessment and gate evaluation into TestResult.

        Called at the initial pass and after REDO (if REDO ran and did not
        hit the limit).  The redo_log accumulates across calls and is used
        by A1 (REDO cycle audit) gate.
        """
        grounding = self._validate_content_grounding(
            draft, test_case, ba_artifact, technical_design
        )
        gate_report = self._gate_fn(
            draft,
            test_case.vector_context,
            test_case.is_vector_empty,
            test_case.agent_role,
            redo_log,
            codebase_context    = test_case.codebase_context,
            acceptance_criteria = list(test_case.acceptance_criteria),
        )
        return self._make_test_result(draft, grounding, gate_report, redo_attempt)

    def _validate_content_grounding(
        self,
        draft:            str,
        test_case:        TestCase,
        ba_artifact:      Optional[BArtifact]       = None,
        technical_design: Optional[TechnicalDesign] = None,
    ) -> dict[str, Any]:
        """
        Assess content grounding quality — word overlap, file path grounding,
        confidence scoring.

        Returns {"checks": dict, "issues": list, "confidence": float}.

        Source: developer_orchestrator.py:477  validate()

        Structural changes
        ------------------
        - request parameter removed (was unused; del request at line 485)
        - solution/context/memory_context replaced by typed TestCase fields
        - MEMORY_NOT_FOUND_TEXT sentinel check removed; codebase availability
          determined by bool(test_case.codebase_context.strip())
        - ontology_constraints from test_case.ontology_constraints
        - language from test_case.source_code.language
        - is_execution_phase from ba_artifact.is_execution_phase (if provided)
        - strategy from technical_design.strategy (if provided)
        """
        solution              = draft or ""
        language              = test_case.source_code.language or "en"
        is_execution_phase    = bool(ba_artifact.is_execution_phase) if ba_artifact else False
        strategy              = str(
            technical_design.strategy if technical_design else "direct"
        ).lower()
        missing_files         = list(test_case.missing_files)
        ontology_constraints  = list(test_case.ontology_constraints)
        codebase_context      = test_case.codebase_context or ""

        expected_header = ""
        if strategy != "direct":
            expected_header = (
                "Yurutme Plani v1"
                if language == "tr" and is_execution_phase
                else (
                    "Execution Plan v1"
                    if is_execution_phase
                    else (
                        "Yeniden Yapilandirilmis Prompt v1"
                        if language == "tr"
                        else "Restructured Prompt v1"
                    )
                )
            )

        # Codebase context availability
        # (no MEMORY_NOT_FOUND_TEXT sentinel needed — TestCase carries raw context)
        has_codebase_context = (
            bool(codebase_context.strip())
            and "CODEBASE CONTEXT" in codebase_context
        )
        has_sprint_context = (
            "SPRINT CONTEXT" in codebase_context if codebase_context else False
        )

        # Word overlap — count meaningful tokens shared between draft and context
        _stop = {
            "the", "a", "an", "is", "are", "was", "were", "in", "on", "at",
            "to", "for", "of", "and", "or", "but", "not", "with", "this",
            "that", "it", "be", "as", "by", "from", "has", "have", "had",
            "will", "would", "could", "should", "can", "may", "must",
            "been", "being", "about", "into", "over", "than", "then",
            "when", "where", "which", "while", "return", "self", "none",
            "true", "false", "import", "class", "print",
            "ve", "bir", "bu", "da", "de", "ile", "için", "olan", "var",
            "yok", "ise",
        }
        solution_words = {
            w.lower()
            for w in re.findall(r"\b\w+\b", solution)
            if len(w) >= 4 and w.lower() not in _stop
        }
        context_words = (
            {
                w.lower()
                for w in re.findall(r"\b\w+\b", codebase_context)
                if len(w) >= 4 and w.lower() not in _stop
            }
            if codebase_context
            else set()
        )
        overlap = solution_words & context_words
        grounding_overlap = len(overlap) >= 5

        # File path grounding
        _file_pat = re.compile(
            r"(?:src|tests|scripts|ontologies|data|infra)"
            r"/[\w/]+\.(?:py|ttl|json|yaml|yml)"
        )
        cited_in_solution = set(_file_pat.findall(solution))
        cited_in_context  = (
            set(_file_pat.findall(codebase_context)) if codebase_context else set()
        )
        files_grounded = (
            cited_in_solution.issubset(cited_in_context)
            if cited_in_solution
            else True
        )

        checks: dict[str, bool] = {
            "non_empty_solution":            bool(solution and solution.strip()),
            "expected_header_present":       (
                True
                if not expected_header
                else expected_header in solution
            ),
            "file_gate_passed":              len(missing_files) == 0,
            "ontology_constraints_available": len(ontology_constraints) > 0,
            "codebase_context_available":    has_codebase_context,
            "sprint_context_available":      has_sprint_context,
            "grounding_overlap":             grounding_overlap,
            "files_grounded":                files_grounded,
        }

        issues: list[str] = []
        if not checks["non_empty_solution"]:
            issues.append("Generated solution is empty.")
        if expected_header and not checks["expected_header_present"]:
            issues.append(f"Expected section header missing: {expected_header}")
        if not checks["file_gate_passed"]:
            issues.append("File gate is not satisfied (missing required files).")
        if not checks["codebase_context_available"] and not checks["sprint_context_available"]:
            issues.append(
                "No codebase or sprint context was available — "
                "response may be ungrounded."
            )
        if not checks["files_grounded"]:
            invented = cited_in_solution - cited_in_context
            issues.append(
                f"File paths cited but not in context: {', '.join(sorted(invented))}"
            )
        if not checks["grounding_overlap"] and checks["non_empty_solution"]:
            issues.append(
                "Low word overlap between solution and context — weak grounding."
            )

        # Confidence scoring (Tier 1–4)
        # Baseline 0.0 — confidence must be earned through grounding evidence.
        score = 0.0

        # Tier 1: Context availability (max 0.35)
        if has_codebase_context:
            score += 0.20
        if has_sprint_context:
            score += 0.10
        if checks["ontology_constraints_available"]:
            score += 0.05

        # Tier 2: Content grounding (max 0.40)
        if checks["files_grounded"] and cited_in_solution:
            score += 0.20
        if grounding_overlap:
            score += 0.20

        # Tier 3: Structural quality (max 0.15)
        if checks["non_empty_solution"]:
            score += 0.05
        if checks["expected_header_present"]:
            score += 0.05
        if not issues:
            score += 0.05

        # Tier 4: Penalties
        if (
            not has_codebase_context
            and not has_sprint_context
            and checks["non_empty_solution"]
        ):
            score -= 0.30
        if not checks["files_grounded"]:
            score -= 0.20
        solution_len = len(solution.split())
        if solution_len > 200 and not has_codebase_context:
            score -= 0.15

        confidence = max(0.0, min(0.99, round(score, 2)))

        return {
            "checks":     checks,
            "issues":     issues,
            "confidence": confidence,
        }

    # ------------------------------------------------------------------
    # Repository grounding validation
    # ------------------------------------------------------------------

    def _validate_debug_artifact(self, parsed: dict) -> dict:
        """
        Machine-verify the files and functions reported in a structured
        debug JSON dict.

        For every path in files_used: check the file exists under project_root.
        For every name in functions_used: check it appears as an identifier
        in the source of the cited files (simple text search — not AST).

        Returns a COPY of parsed extended with a '_validation' key.
        The original dict is NOT mutated.
        If any files were invented, sets speculative=True.

        Source: developer_runner.py:630  _validate_debug_result()
        Structural change: project_root parameter removed; reads from self.project_root.
        """
        files_used     = [str(f) for f in (parsed.get("files_used")     or []) if f]
        functions_used = [str(f) for f in (parsed.get("functions_used") or []) if f]

        invalid_files:    list[str] = []
        unverified_funcs: list[str] = []

        for rel_path in files_used:
            if not (self.project_root / rel_path).exists():
                invalid_files.append(rel_path)

        valid_files = [f for f in files_used if (self.project_root / f).exists()]
        for func_name in functions_used:
            found_in_any = False
            pattern = re.compile(rf"\b{re.escape(func_name)}\b")
            for rel_path in valid_files:
                try:
                    content = (self.project_root / rel_path).read_text(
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

    def _validate_prose_artifact(self, draft: str) -> str:
        """
        Validate file paths and function names mentioned in prose responses.

        Extracts file-path-like patterns and backtick-fenced identifiers,
        checks them against the actual repository, and appends
        [NOT FOUND IN REPO] tags to any invented references.

        Returns the draft with validation tags injected.

        Source: developer_runner.py:682  _validate_prose_result()
        Structural change: project_root parameter removed; reads from self.project_root.
        """
        file_pattern = re.compile(
            r"(?:src|tests|scripts|ontologies|data|infra)"
            r"/[\w/]+\.(?:py|ttl|json|yaml|yml|toml|md)"
        )
        cited_files = file_pattern.findall(draft)

        ident_pattern = re.compile(
            r"(?:`(\w{3,})`)"                    # backtick-fenced identifiers
            r"|(?:(?:def|class)\s+(\w{3,}))"      # def/class declarations
        )
        cited_idents = [
            m.group(1) or m.group(2)
            for m in ident_pattern.finditer(draft)
            if m.group(1) or m.group(2)
        ]

        invalid_files: list[str] = []
        for rel_path in set(cited_files):
            if not (self.project_root / rel_path).exists():
                invalid_files.append(rel_path)

        valid_files = [f for f in set(cited_files) if (self.project_root / f).exists()]
        unverified_idents: list[str] = []
        for ident in set(cited_idents):
            if ident in {
                "self", "None", "True", "False", "str", "int", "dict", "list",
                "set", "tuple", "bool", "float", "print", "return", "import",
                "from", "class", "def", "async", "await", "for", "while", "if",
            }:
                continue
            found = False
            for rel_path in valid_files:
                try:
                    content = (self.project_root / rel_path).read_text(
                        encoding="utf-8", errors="replace"
                    )
                    if re.search(rf"\b{re.escape(ident)}\b", content):
                        found = True
                        break
                except Exception:
                    pass
            if not found and valid_files:
                unverified_idents.append(ident)

        result = draft
        for inv_file in invalid_files:
            result = result.replace(inv_file, f"{inv_file} [NOT FOUND IN REPO]")

        if invalid_files or unverified_idents:
            warnings: list[str] = []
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

    # ------------------------------------------------------------------
    # Debug result formatting
    # ------------------------------------------------------------------

    def _format_debug_artifact(self, v: dict) -> str:
        """
        Render a validated structured debug dict as clean, readable text.
        Marks invented/unverified items so the user sees them.

        Source: developer_runner.py:762  _format_debug_result()
        No structural change.
        """
        val   = v.get("_validation", {})
        lines: list[str] = []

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

        conf     = float(v.get("confidence") or 0.0)
        spec     = bool(v.get("speculative", False))
        spec_tag = " (SPECULATIVE)" if spec else ""
        lines.append(f"\nConfidence: {conf:.2f}{spec_tag}")

        if not val.get("all_verified", True):
            lines.append(
                "\n[Validation] Some reported files or functions could not be "
                "verified in the repository. Treat this analysis with caution."
            )
        else:
            lines.append(
                "\n[Validation] All reported files and functions verified in repository."
            )

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _make_test_result(
        self,
        draft:       str,
        grounding:   dict[str, Any],
        gate_report: dict[str, Any],
        redo_attempt: int,
    ) -> TestResult:
        """
        Assemble a TestResult from content grounding output and gate report.

        C8 is extracted from gate_results separately because it does NOT
        block the conjunction (evaluator.py:408).
        """
        ac_gate = gate_report.get("gates", {}).get("C8", {})
        return TestResult(
            passed           = bool(gate_report.get("conjunction", False)),
            gate_results     = {
                k: {"pass": bool(v.get("pass")), "evidence": str(v.get("evidence", ""))}
                for k, v in gate_report.get("gates", {}).items()
            },
            active_gates     = tuple(gate_report.get("active_gates", [])),
            grounding_checks = dict(grounding.get("checks", {})),
            grounding_issues = tuple(grounding.get("issues", [])),
            confidence       = float(grounding.get("confidence", 0.0)),
            validated_draft  = draft,
            redo_attempt     = redo_attempt,
            ac_passed        = bool(ac_gate.get("pass", True)),
            ac_evidence      = str(ac_gate.get("evidence", "")),
        )

    def _build_validation_report(
        self,
        test_case:      TestCase,
        initial_result: TestResult,
        final_result:   TestResult,
        redo_log:       list[dict],
        limit_hit:      bool,
        final_draft:    str,
    ) -> ValidationReport:
        """Assemble the final ValidationReport from all validation artifacts."""
        if limit_hit:
            status = "redo_limit_hit"
        elif final_result.passed:
            status = "passed"
        else:
            status = "failed"

        return ValidationReport(
            final_draft    = final_draft,
            status         = status,
            redo_limit_hit = limit_hit,
            initial_result = initial_result,
            final_result   = final_result,
            redo_log       = tuple(redo_log),
            confidence     = float(final_result.confidence),
            ac_validated   = final_result.ac_passed,
        )
