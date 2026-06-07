"""
src/agents/development_team/business_analyst_agent.py
=======================================================
BusinessAnalystAgent — deterministic, LLM-free intent analysis and
BArtifact production.

Step 1 status: DORMANT.
  Not imported by any production code path.
  Wired into DevelopmentTeamAgent.orchestrate() in Step 5.

Responsibilities
----------------
  - intent classification and task type detection
  - language and strategy hint extraction
  - out-of-scope item extraction from SM/PO outputs
  - workflow context assembly from PO stories + SM sprint plan
  - file completeness checking
  - BArtifact production

MUST NOT
--------
  - call an LLM
  - write to sprint state
  - produce AcceptanceCriteria
  - modify po_output or sm_output content
  - import from product_owner module

Source mapping
--------------
Every private helper documents its origin file and line number so the
functions can be cleanly removed from the source files in Step 5.

  _describe_intent()           ← developer_orchestrator.py:630  _understand_request()
  analyze() / retrieve_context ← developer_orchestrator.py:127  retrieve_context()
  _extract_strategy_hint()     ← developer_orchestrator.py:690  _infer_strategy()
  _classify_task_type()        ← developer_orchestrator.py:737  _infer_task_type()
  _classify_target_role()      ← developer_orchestrator.py:757  _infer_target_role()
  _extract_constraints()       ← developer_orchestrator.py:769  _extract_constraints()
  _extract_goal_snapshot()     ← developer_orchestrator.py:775  _extract_goal_snapshot()
  _build_scope_boundary()      ← developer_runner.py:422        _extract_out_of_scope()
  _assemble_workflow_context() ← developer_runner.py:482        _build_workflow_context()
  _check_missing_files()       ← developer_agent.py:262         check_uploaded_files()
  _normalize_task_type()       ← developer_agent.py:518         _normalize_task_type()
  _normalize_filename()        ← developer_agent.py:514         _normalize_filename()

Return-type change
------------------
_build_scope_boundary() returns list[str] (un-joined).
_extract_out_of_scope() in developer_runner.py returns str (semicolon-joined).
The join step is deferred to the caller that builds the Developer user prompt.
"""

from __future__ import annotations

import re
from typing import Iterable

from src.agents.capability_manifest import CapabilityManifest
from src.agents.development_team.config import REQUIRED_FILES
from src.agents.development_team.contracts import BArtifact
from src.core.schemas import AgentTask


# ---------------------------------------------------------------------------
# Capability manifest
# ---------------------------------------------------------------------------

_BA_MANIFEST = CapabilityManifest(
    role="BusinessAnalystAgent",
    intents=(
        "analyze",
        "classify_intent",
        "extract_scope",
        "assemble_workflow_context",
        "check_file_gate",
    ),
    inputs=(
        "masked_input",
        "sm_output",
        "po_output",
        "uploaded_files",
        "metadata",
    ),
    outputs=("ba_artifact",),
    gates_consumed=("C1",),
    ontology_classes_referenced=(
        "ba:Need",
        "ba:BusinessNeed",
        "ba:Requirement",
    ),
)


# ---------------------------------------------------------------------------
# Agent class
# ---------------------------------------------------------------------------

class BusinessAnalystAgent:
    """
    Deterministic, LLM-free agent that consumes an AgentTask and produces
    a BArtifact capturing intent, scope, context, and file-gate state.

    Instantiation requires no arguments — no chat_fn, no ontology path,
    no sprint state reader.
    """

    @classmethod
    def capability_manifest(cls) -> CapabilityManifest:
        return _BA_MANIFEST

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def analyze(
        self,
        task: AgentTask,
        ba_ontology_vocab: "list[str] | None" = None,
    ) -> BArtifact:
        """
        Consume an AgentTask and produce a BArtifact.

        Pure and deterministic — no LLM call, no side effects, no sprint
        state writes.  Always returns a BArtifact; never raises for missing
        or empty fields.

        Parameters
        ----------
        task              : the full AgentTask to analyze
        ba_ontology_vocab : optional list of requirement type strings from
                            get_ba_requirement_types() in src.ontology.loader.
                            When provided, the requirements tuple is annotated
                            with an ontology-validated requirement type prefix
                            (e.g. "[FUNCTIONAL] goal snapshot text") — resolving
                            TD-BA-001 placeholder with ontology-derived typing.
                            Defaults to None for backward compatibility.
        """
        source_request  = task.masked_input or ""
        task_ctx        = task.context  or {}
        metadata        = task.metadata or {}

        sm_output       = str(task_ctx.get("sm_output")       or "")
        po_output       = str(task_ctx.get("po_output")       or "")
        uploaded_files  = list(task_ctx.get("uploaded_files") or [])
        is_exec_phase   = bool(task_ctx.get("is_execution_phase", False))

        task_type       = self._classify_task_type(source_request)
        language        = str(metadata.get("language") or "en").lower()
        strategy_hint   = self._extract_strategy_hint(source_request)
        target_role     = self._classify_target_role(source_request)
        goal_snapshot   = self._extract_goal_snapshot(source_request)
        constraints     = self._extract_constraints(source_request)

        business_need   = self._describe_intent(
            source_request, task_type, target_role, is_exec_phase
        )
        scope_boundary  = self._build_scope_boundary(sm_output, po_output)
        workflow_ctx    = self._assemble_workflow_context(task_ctx)
        missing_files   = self._check_missing_files(uploaded_files, task_type)

        # TD-BA-001: resolved with ontology-derived requirement type classification.
        # When ba_ontology_vocab is provided (from get_ba_requirement_types() via
        # the loader's SPARQL query on business_analyst.ttl), the requirement type
        # is matched from the ontology vocabulary and prefixed to the goal snapshot.
        # Falls back to plain goal snapshot when vocab is unavailable (backward compat).
        if goal_snapshot and goal_snapshot != "No explicit goal provided.":
            req_type = self._classify_to_requirement_type(
                source_request, ba_ontology_vocab or []
            )
            req_label = f"[{req_type.upper()}] {goal_snapshot}"
            requirements = (req_label,)
        else:
            requirements = ()

        return BArtifact(
            source_request     = source_request,
            business_need      = business_need,
            requirements       = requirements,    # TD-BA-001
            scope_boundary     = tuple(scope_boundary),
            workflow_context   = workflow_ctx,
            task_type          = task_type,
            language           = language,
            strategy_hint      = strategy_hint,
            is_execution_phase = is_exec_phase,
            goal_snapshot      = goal_snapshot,
            constraints        = constraints,
            missing_files      = tuple(missing_files),
            target_role        = target_role,
        )

    # ------------------------------------------------------------------
    # Private helpers — all deterministic, no LLM
    # ------------------------------------------------------------------

    def _classify_to_requirement_type(
        self,
        source_request: str,
        vocab: "list[str]",
    ) -> str:
        """Map request text to the nearest ba:requirementType vocabulary value.

        Uses keyword signals to select from the ontology-validated vocabulary
        list (e.g. ["functional", "non-functional", "constraint", "business_rule"]).
        Falls back to "functional" when vocab is empty or no signal matches.

        This replaces the TD-BA-001 plain goal_snapshot with an ontology-annotated
        requirement type derived from business_analyst.ttl via SPARQL.
        """
        text = (source_request or "").lower()

        _NFR_HINTS = (
            "performance", "security", "scalability", "reliability",
            "availability", "maintainability", "usability", "portability",
            # Response time / latency patterns
            "response time", "latency", "throughput", "under load", "respond within",
            "ms", "millisecond", "requests per second", "concurrent",
            # Turkish equivalents
            "güvenlik", "performans", "ölçeklenebilirlik", "güvenilirlik",
            "yanıt süresi", "gecikme", "yük altında",
        )
        _RULE_HINTS = (
            "rule", "policy", "regulation", "compliance", "constraint", "standard",
            "kural", "politika", "düzenleme", "uyumluluk",
        )

        if any(h in text for h in _NFR_HINTS):
            target = "non-functional"
        elif any(h in text for h in _RULE_HINTS):
            target = "business_rule"
        else:
            target = "functional"

        # Validate against ontology vocab (case-insensitive match)
        if vocab:
            vocab_lower = [v.lower() for v in vocab]
            if target in vocab_lower:
                return target
            # Partial match fallback
            for v in vocab_lower:
                if target in v or v in target:
                    return v
            # Default to first vocab entry
            return vocab[0].lower() if vocab else "functional"

        return target


    def _describe_intent(
        self,
        masked_input: str,
        task_type: str,
        target_role: str,
        is_execution_phase: bool,
    ) -> str:
        """
        Produce a natural-language task understanding string.
        Source: developer_orchestrator.py:630  _understand_request()
        """
        text = (masked_input or "").strip()
        if not text:
            return "No request provided."

        if is_execution_phase:
            return (
                f"Execute stage for {target_role} in {task_type.upper()} mode "
                "using the latest approved prompt context."
            )
        return (
            f"Prepare a role-aligned {task_type.upper()} developer response "
            f"for {target_role}."
        )

    def _classify_task_type(self, user_text: str) -> str:
        """
        Classify the task domain from keywords.
        Source: developer_orchestrator.py:737  _infer_task_type()
        """
        text = (user_text or "").lower()
        _debug_hints = (
            "debug", "bug", "fix", "hata", "pipeline.py",
            "repository", "stack trace", "traceback", "exception", "log",
        )
        if any(hint in text for hint in _debug_hints):
            return "other"
        if "ontology" in text or ".ttl" in text or "rdf" in text or "owl" in text:
            return "ontology"
        return "other"

    def _extract_strategy_hint(self, request: str) -> str:
        """
        Detect whether the request asks for meta-prompt restructuring ("rules")
        or a direct technical answer ("direct").  Returns "direct" by default.
        ArchitectAgent performs final strategy resolution in Step 2.
        Source: developer_orchestrator.py:690  _infer_strategy()
        """
        text = (request or "").lower()

        _restructure_hints = (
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
        if any(hint in text for hint in _restructure_hints):
            return "rules"

        _direct_hints = (
            "analyze", "analyse", "explain", "debug", "compare",
            "describe", "what is", "what are", "what does", "what's",
            "how does", "how do", "how is", "how to",
            "why does", "why is", "why",
            "show me", "list", "summarize", "review", "check",
            "diagnose", "trace", "find", "locate", "identify",
            "difference", "vs",
            # Turkish
            "analiz", "acikla", "incele", "karsilastir",
            "nedir", "nasil", "neden", "goster", "bul", "kontrol",
        )
        if any(hint in text for hint in _direct_hints):
            return "direct"

        return "direct"   # default — avoids the meta-prompt trap on ambiguous input

    def _classify_target_role(self, source_prompt: str) -> str:
        """
        Identify the target Scrum role from the request text.
        Source: developer_orchestrator.py:757  _infer_target_role()
        """
        text = (source_prompt or "").lower()
        if "product owner" in text or re.search(r"\bpo\b", text):
            return "Product Owner Agent"
        if "scrum master" in text:
            return "Scrum Master Agent"
        if "project manager" in text or re.search(r"\bpm\b", text):
            return "Project Manager Agent"
        if "developer" in text:
            return "Developer Agent"
        return "Developer Agent"

    def _extract_goal_snapshot(self, source_prompt: str) -> str:
        """
        Extract a short goal statement.
        Falls back to the first non-empty line (max 180 chars).
        Source: developer_orchestrator.py:775  _extract_goal_snapshot()
        """
        text = source_prompt or ""
        goal_match = re.search(r"goal\s*:\s*(.+)", text, flags=re.I)
        if goal_match:
            return goal_match.group(1).strip()

        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if lines:
            return lines[0][:180]
        return "No explicit goal provided."

    def _extract_constraints(self, source_prompt: str) -> str:
        """
        Extract an explicit constraints declaration.
        Source: developer_orchestrator.py:769  _extract_constraints()
        """
        match = re.search(
            r"constraints?\s*:\s*(.+)", source_prompt or "", flags=re.I
        )
        if match:
            return match.group(1).strip()
        return ""

    def _build_scope_boundary(
        self, sm_output: str, po_output: str
    ) -> list[str]:
        """
        Scan SM and PO outputs for explicitly deferred / out-of-scope features.

        Returns list[str] (un-joined, max 8 items).
        Caller joins the list when building LLM user prompts (Step 5).

        Return type differs from source:
          developer_runner.py:422 _extract_out_of_scope() returns str ("; ".join).
          This method returns list[str].

        Source: developer_runner.py:422  _extract_out_of_scope()
        """
        out_items: list[str] = []

        _OUT_SECTION = re.compile(
            r"(?:Sprint\s+Scope\s+Dışı|Kapsam\s+Dışı|Sonraki\s+Sprint"
            r"|Out\s+of\s+Scope)"
            r"[^\n]*\n((?:[ \t]*[-•*]\s*.+\n?)*)",
            re.I,
        )
        for text in (sm_output, po_output):
            for m in _OUT_SECTION.finditer(text or ""):
                for line in m.group(1).strip().splitlines():
                    item = re.sub(r"^\s*[-•*]\s*", "", line).strip()
                    item = re.sub(r"\s*\(.*?\)", "", item).strip()
                    if item and len(item) > 3:
                        out_items.append(item)

        combined = (sm_output or "") + (po_output or "")
        _FALLBACK: list[tuple[re.Pattern[str], str]] = [
            (re.compile(r"ödeme|payment|billing|fatural", re.I), "Ödeme / payment sistemi"),
            (re.compile(r"abonelik|subscription",          re.I), "Abonelik yönetimi"),
            (re.compile(r"admin\s*panel",                  re.I), "Admin paneli"),
            (re.compile(r"kargo|shipping",                 re.I), "Kargo / shipping"),
            (re.compile(r"analitik|analytics",             re.I), "Analitik modülü"),
        ]
        for pat, label in _FALLBACK:
            if pat.search(combined):
                already = any(pat.search(x) for x in out_items)
                if not already:
                    out_items.append(label)

        seen:   set[str]  = set()
        unique: list[str] = []
        for item in out_items:
            key = item.lower()
            if key not in seen:
                seen.add(key)
                unique.append(item)

        return unique[:8]

    def _assemble_workflow_context(self, task_ctx: dict) -> str:
        """
        Build a labeled context block from SM/PO outputs.
        Returns empty string when neither output is long enough.
        PO and SM content is preserved verbatim — BA does not interpret it.
        Source: developer_runner.py:482  _build_workflow_context()
        """
        parts: list[str] = []
        po_output = (task_ctx.get("po_output") or "").strip()
        sm_output = (task_ctx.get("sm_output") or "").strip()
        if po_output and len(po_output) >= 15:
            parts.append(
                "=== ÜRÜN SAHİBİ HİKAYELERİ ===\n"
                f"{po_output}\n"
                "=== END PO HİKAYELERİ ==="
            )
        if sm_output and len(sm_output) >= 15:
            parts.append(
                "=== SCRUM MASTER SPRINT PLANI ===\n"
                f"{sm_output}\n"
                "=== END SPRINT PLANI ==="
            )
        return "\n\n".join(parts)

    def _normalize_task_type(self, task_type: str) -> str:
        """
        Normalize task_type to a known REQUIRED_FILES key.
        Source: developer_agent.py:518  _normalize_task_type()
        """
        cleaned = (task_type or "").strip().lower()
        if cleaned in REQUIRED_FILES:
            return cleaned
        return "other"

    def _normalize_filename(self, file_name: str) -> str:
        """
        Normalize a filename for case-insensitive, cross-platform comparison.
        Source: developer_agent.py:514  _normalize_filename()
        """
        normalized = (file_name or "").strip().lower().replace("\\", "/")
        return normalized.split("/")[-1]

    def _get_required_files(self, task_type: str) -> list[str]:
        """Return the required file list for a given task type."""
        normalized = self._normalize_task_type(task_type)
        return list(REQUIRED_FILES[normalized])

    def _check_missing_files(
        self,
        uploaded_files: Iterable[str],
        task_type: str,
    ) -> list[str]:
        """
        Return files required for task_type that are absent from uploaded_files.
        Source: developer_agent.py:262  check_uploaded_files()
        """
        normalized    = self._normalize_task_type(task_type)
        uploaded_set  = {self._normalize_filename(name) for name in uploaded_files}
        required      = REQUIRED_FILES[normalized]
        return [
            name for name in required
            if self._normalize_filename(name) not in uploaded_set
        ]
