"""
test_architect_agent.py
Unit tests for ArchitectAgent and the Step 2 contracts.py additions.

All tests are deterministic — no real LLM, no file system writes (TTL
tests use tmp_path), no sprint state.

Step 2 status: ArchitectAgent is dormant — not wired to any production
call path.

Test groups
-----------
  TestContractsAdditions          — RoleBlueprint, ArchitectureDecision.title,
                                    TechnicalDesign.has_design_sections (contracts.py)
  TestStrategyResolution          — _resolve_strategy()
  TestOntologyConstraints         — _load_ontology_constraints()
  TestRolePacketBuilding          — _build_role_packet()
  TestSpecialistSelection         — _select_specialist()
  TestSystemPromptBuilding        — _build_system_prompt()
  TestExecutionPromptBuilding     — _build_execution_prompt() / _tr variant
  TestRulesResponse               — _generate_rules_response()
  TestExecutionPlanGeneration     — _generate_execution_plan()
  TestShouldGenerateDesign        — _should_generate_design()
  TestDesignSectionParsing        — _parse_design_sections(), _parse_adrs(),
                                    _parse_constraint_list()
  TestDesignSections              — _generate_design_sections() with LLM stub
  TestDesignIntegration           — design() end-to-end
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

sys.modules.setdefault("ollama",   MagicMock())
sys.modules.setdefault("chromadb", MagicMock())

from src.agents.development_team.architect_agent import ArchitectAgent       # noqa: E402
from src.agents.development_team.contracts import (                           # noqa: E402
    ArchitectureDecision, BArtifact, RoleBlueprint, TechnicalDesign,
)
from src.agents.development_team.config import REQUIRED_FILES                # noqa: E402
from src.core.schemas import AgentTask, AgentRole                             # noqa: E402


# ---------------------------------------------------------------------------
# Shared fixtures and helpers
# ---------------------------------------------------------------------------

_STUB_DESIGN_RESPONSE = """\
## Component Design
AuthService handles authentication and token issuance.
UserRepository manages user data persistence.

## API Design
POST /api/auth/login — body: {email, password} → {token, user_id}
GET /api/users/{id} — returns user profile

## Database Design
users: id, email, password_hash, created_at
sessions: id, user_id, token, expires_at

## Integration Design
Not applicable.

## Architecture Decisions
Decision: Use JWT for session tokens
Context: Stateless auth required for horizontal scaling
Consequences: Token invalidation requires a blacklist table
Alternatives: Server-side sessions (require shared session store)

## Technical Constraints
- Python 3.11
- FastAPI framework
- PostgreSQL for persistence
"""


def _fake_design_chat(model, messages, **kwargs):
    return {"message": {"content": _STUB_DESIGN_RESPONSE}}


def _fake_generic_chat(model, messages, **kwargs):
    return {"message": {"content": "Generic LLM response."}}


def _fake_empty_chat(model, messages, **kwargs):
    return {"message": {"content": ""}}


def _fake_error_chat(model, messages, **kwargs):
    raise ConnectionError("LLM unavailable")


def _make_ba(
    source_request:     str   = "build user login feature",
    task_type:          str   = "other",
    language:           str   = "en",
    strategy_hint:      str   = "direct",
    target_role:        str   = "Developer Agent",
    goal_snapshot:      str   = "build user login feature",
    constraints:        str   = "",
    workflow_context:   str   = "",
    scope_boundary:     tuple = (),
    missing_files:      tuple = (),
    requirements:       tuple = ("build user login feature",),
    is_execution_phase: bool  = False,
    business_need:      str   = "Users need to authenticate",
) -> BArtifact:
    return BArtifact(
        source_request     = source_request,
        business_need      = business_need,
        requirements       = requirements,
        scope_boundary     = scope_boundary,
        workflow_context   = workflow_context,
        task_type          = task_type,
        language           = language,
        strategy_hint      = strategy_hint,
        is_execution_phase = is_execution_phase,
        goal_snapshot      = goal_snapshot,
        constraints        = constraints,
        missing_files      = missing_files,
        target_role        = target_role,
    )


def _make_task(metadata: dict | None = None) -> AgentTask:
    return AgentTask(
        role         = AgentRole.DEVELOPMENT_TEAM,
        masked_input = "build user login feature",
        metadata     = metadata or {},
    )


@pytest.fixture
def arch_no_llm() -> ArchitectAgent:
    return ArchitectAgent(chat_fn=None)


@pytest.fixture
def arch_with_llm() -> ArchitectAgent:
    return ArchitectAgent(chat_fn=_fake_design_chat)


# ---------------------------------------------------------------------------
# TestContractsAdditions
# ---------------------------------------------------------------------------

class TestContractsAdditions:

    def test_role_blueprint_importable_from_contracts(self):
        assert RoleBlueprint is not None

    def test_role_blueprint_is_frozen_dataclass(self):
        bp = RoleBlueprint(
            role_name="Test", purpose="p", responsibilities=[],
            concepts=[], outputs=[], competency_questions=[], validation_rules=[],
        )
        with pytest.raises(AttributeError):
            bp.role_name = "mutated"  # type: ignore[misc]

    def test_role_blueprint_has_expected_fields(self):
        bp = RoleBlueprint(
            role_name="X", purpose="Y", responsibilities=["r"],
            concepts=["c"], outputs=["o"],
            competency_questions=["q"], validation_rules=["v"],
        )
        assert bp.role_name == "X"
        assert bp.responsibilities == ["r"]

    def test_architecture_decision_has_title_field(self):
        adr = ArchitectureDecision()
        assert hasattr(adr, "title")
        assert adr.title == ""

    def test_architecture_decision_title_settable(self):
        adr = ArchitectureDecision(title="Use JWT", decision="JWT chosen")
        assert adr.title == "Use JWT"
        assert adr.decision == "JWT chosen"

    def test_technical_design_has_has_design_sections_field(self):
        td = TechnicalDesign()
        assert hasattr(td, "has_design_sections")
        assert td.has_design_sections is False

    def test_technical_design_has_design_sections_settable(self):
        td = TechnicalDesign(has_design_sections=True)
        assert td.has_design_sections is True

    def test_technical_design_defaults_all_empty(self):
        td = TechnicalDesign()
        assert td.component_design   == ""
        assert td.api_design         == ""
        assert td.database_design    == ""
        assert td.integration_design == ""
        assert td.system_prompt      == ""
        assert td.strategy           == "direct"
        assert td.technical_constraints == []
        assert td.architecture_decisions == []

    def test_role_blueprint_fields_match_developer_agent_definition(self):
        # Verify the contracts.py RoleBlueprint has the same fields as
        # the local definition in developer_agent.py:48.
        import dataclasses
        field_names = {f.name for f in dataclasses.fields(RoleBlueprint)}
        expected = {
            "role_name", "purpose", "responsibilities", "concepts",
            "outputs", "competency_questions", "validation_rules",
        }
        assert field_names == expected


# ---------------------------------------------------------------------------
# TestStrategyResolution
# ---------------------------------------------------------------------------

class TestStrategyResolution:

    def test_rules_hint_preserved(self, arch_no_llm):
        assert arch_no_llm._resolve_strategy("rules") == "rules"

    def test_direct_hint_preserved(self, arch_no_llm):
        assert arch_no_llm._resolve_strategy("direct") == "direct"

    def test_caller_override_direct_respected(self, arch_no_llm):
        assert arch_no_llm._resolve_strategy("rules", "direct") == "direct"

    def test_caller_override_rules_respected(self, arch_no_llm):
        assert arch_no_llm._resolve_strategy("direct", "rules") == "rules"

    def test_auto_override_ignored(self, arch_no_llm):
        # "auto" caller override defers to BA hint
        assert arch_no_llm._resolve_strategy("direct", "auto") == "direct"

    def test_empty_override_ignored(self, arch_no_llm):
        assert arch_no_llm._resolve_strategy("rules", "") == "rules"

    def test_strategy_never_returns_auto(self, arch_no_llm):
        for hint in ("direct", "rules", "direct"):
            result = arch_no_llm._resolve_strategy(hint, "auto")
            assert result != "auto"


# ---------------------------------------------------------------------------
# TestOntologyConstraints
# ---------------------------------------------------------------------------

class TestOntologyConstraints:

    def test_base_constraints_always_present(self, arch_no_llm):
        constraints = arch_no_llm._load_ontology_constraints("other")
        assert any("Reuse existing" in c for c in constraints)
        assert any("MVP" in c for c in constraints)

    def test_required_files_appear_in_constraints(self, arch_no_llm):
        constraints = arch_no_llm._load_ontology_constraints("other")
        combined = " ".join(constraints)
        assert "redo_v2_4_6.ttl" in combined

    def test_missing_files_warning_included(self, arch_no_llm):
        constraints = arch_no_llm._load_ontology_constraints("other", ["missing_file.ttl"])
        assert any("missing_file.ttl" in c for c in constraints)

    def test_no_missing_files_no_warning(self, arch_no_llm):
        constraints = arch_no_llm._load_ontology_constraints("other", [])
        assert not any("File gate warning" in c for c in constraints)

    def test_missing_ontology_file_adds_fallback(self, arch_no_llm):
        arch = ArchitectAgent(
            chat_fn=None,
            ontology_path="/nonexistent/path/ontology.ttl",
        )
        constraints = arch._load_ontology_constraints("other")
        assert any("not found" in c.lower() for c in constraints)

    def test_ontology_file_classes_extracted(self, arch_no_llm, tmp_path):
        ttl = tmp_path / "test.ttl"
        ttl.write_text(
            "UserClass a owl:Class .\nProductClass a owl:Class .\n",
            encoding="utf-8",
        )
        arch = ArchitectAgent(chat_fn=None, ontology_path=ttl)
        constraints = arch._load_ontology_constraints("other")
        combined = " ".join(constraints)
        assert "UserClass" in combined or "ProductClass" in combined

    def test_ontology_file_properties_extracted(self, arch_no_llm, tmp_path):
        ttl = tmp_path / "test.ttl"
        ttl.write_text(
            "hasUser a owl:ObjectProperty .\nhasProduct a owl:ObjectProperty .\n",
            encoding="utf-8",
        )
        arch = ArchitectAgent(chat_fn=None, ontology_path=ttl)
        constraints = arch._load_ontology_constraints("other")
        combined = " ".join(constraints)
        assert "hasUser" in combined or "hasProduct" in combined

    def test_malformed_ttl_adds_parse_error_message(self, arch_no_llm, tmp_path):
        ttl = tmp_path / "bad.ttl"
        ttl.write_bytes(b"\xff\xfe invalid utf-8 \x00\x01")  # binary garbage
        arch = ArchitectAgent(chat_fn=None, ontology_path=ttl)
        # Should not raise; adds a parse error or fallback constraint
        constraints = arch._load_ontology_constraints("other")
        assert len(constraints) >= 2   # at least the base two


# ---------------------------------------------------------------------------
# TestRolePacketBuilding
# ---------------------------------------------------------------------------

class TestRolePacketBuilding:

    def test_developer_blueprint_has_all_keys(self, arch_no_llm):
        packet = arch_no_llm._build_role_packet("developer agent")
        required_keys = {
            "agent", "target_role", "purpose", "responsibilities",
            "ontology_concepts", "expected_outputs", "competency_questions",
            "validation_rules", "constraints", "next_steps",
        }
        assert required_keys.issubset(packet.keys())

    def test_product_owner_blueprint_built(self, arch_no_llm):
        packet = arch_no_llm._build_role_packet("product owner agent")
        assert packet["target_role"] == "Product Owner Agent"

    def test_scrum_master_blueprint_built(self, arch_no_llm):
        packet = arch_no_llm._build_role_packet("scrum master agent")
        assert packet["target_role"] == "Scrum Master Agent"

    def test_project_manager_blueprint_built(self, arch_no_llm):
        packet = arch_no_llm._build_role_packet("project manager agent")
        assert packet["target_role"] == "Project Manager Agent"

    def test_unknown_role_uses_generic_blueprint(self, arch_no_llm):
        packet = arch_no_llm._build_role_packet("unicorn role agent")
        assert packet["target_role"] != ""
        assert len(packet["responsibilities"]) >= 1

    def test_po_alias_resolves(self, arch_no_llm):
        packet = arch_no_llm._build_role_packet("po")
        assert packet["target_role"] == "Product Owner Agent"

    def test_constraints_default_when_empty(self, arch_no_llm):
        packet = arch_no_llm._build_role_packet("developer agent", constraints="")
        assert "MVP" in packet["constraints"]

    def test_explicit_constraints_used(self, arch_no_llm):
        packet = arch_no_llm._build_role_packet("developer agent", constraints="No payment features")
        assert "No payment features" in packet["constraints"]

    def test_next_steps_list_nonempty(self, arch_no_llm):
        packet = arch_no_llm._build_role_packet("developer agent")
        assert len(packet["next_steps"]) >= 1

    def test_agent_key_identifies_architect(self, arch_no_llm):
        packet = arch_no_llm._build_role_packet("developer agent")
        assert "Architect" in packet["agent"]


# ---------------------------------------------------------------------------
# TestSpecialistSelection
# ---------------------------------------------------------------------------

class TestSpecialistSelection:

    def test_architect_keyword_returns_architect_lite(self, arch_no_llm):
        result = arch_no_llm._select_specialist("architect the new service", "", "")
        assert "Architecture" in result

    def test_design_keyword_returns_architect_lite(self, arch_no_llm):
        result = arch_no_llm._select_specialist("design the user module", "", "")
        assert "Architecture" in result

    def test_fix_keyword_returns_minimal_change(self, arch_no_llm):
        result = arch_no_llm._select_specialist("fix the login bug", "", "")
        assert "Minimal Change" in result

    def test_implement_keyword_returns_senior_dev_lite(self, arch_no_llm):
        result = arch_no_llm._select_specialist("implement the auth feature", "", "")
        assert "Implementation" in result

    def test_analyze_with_codebase_returns_grounding(self, arch_no_llm):
        result = arch_no_llm._select_specialist(
            "analyze the pipeline", codebase_context="CODEBASE CONTEXT...", workflow_context=""
        )
        assert "Grounding" in result

    def test_analyze_without_codebase_returns_default(self, arch_no_llm):
        result = arch_no_llm._select_specialist(
            "analyze the pipeline", codebase_context="", workflow_context=""
        )
        # Without codebase context, keyword matching runs; "analyze" doesn't
        # match any _SPECIALIST_TASK_RE pattern → default (empty string)
        assert result == ""

    def test_empty_request_returns_default(self, arch_no_llm):
        result = arch_no_llm._select_specialist("", "", "")
        assert result == ""


# ---------------------------------------------------------------------------
# TestSystemPromptBuilding
# ---------------------------------------------------------------------------

class TestSystemPromptBuilding:

    def test_system_prompt_is_nonempty(self, arch_no_llm):
        assert arch_no_llm._build_system_prompt("other") != ""

    def test_system_prompt_mentions_redo(self, arch_no_llm):
        prompt = arch_no_llm._build_system_prompt("other")
        assert "REDO" in prompt

    def test_system_prompt_mentions_file_check(self, arch_no_llm):
        prompt = arch_no_llm._build_system_prompt("other")
        assert "file" in prompt.lower()

    def test_system_prompt_ontology_vs_other_differ(self, arch_no_llm):
        # ontology mode includes .ttl files, other mode includes redo files only
        p_ontology = arch_no_llm._build_system_prompt("ontology")
        p_other    = arch_no_llm._build_system_prompt("other")
        assert p_ontology != p_other


# ---------------------------------------------------------------------------
# TestExecutionPromptBuilding
# ---------------------------------------------------------------------------

class TestExecutionPromptBuilding:

    def test_en_prompt_has_step_structure(self, arch_no_llm):
        prompt = arch_no_llm._build_execution_prompt("build login", "other")
        assert "STEP 0" in prompt
        assert "STEP 1" in prompt
        assert "STEP 2" in prompt

    def test_en_prompt_embeds_zero_time_prompt(self, arch_no_llm):
        prompt = arch_no_llm._build_execution_prompt("my original request", "other")
        assert "my original request" in prompt

    def test_tr_prompt_has_adim_structure(self, arch_no_llm):
        prompt = arch_no_llm._build_execution_prompt_tr("talep", "other")
        assert "ADIM 0" in prompt
        assert "ADIM 1" in prompt
        assert "ADIM 2" in prompt

    def test_tr_prompt_embeds_zero_time_prompt(self, arch_no_llm):
        prompt = arch_no_llm._build_execution_prompt_tr("orijinal talep", "other")
        assert "orijinal talep" in prompt

    def test_required_files_in_en_prompt(self, arch_no_llm):
        prompt = arch_no_llm._build_execution_prompt("x", "other")
        assert "redo_v2_4_6.ttl" in prompt

    def test_required_files_in_tr_prompt(self, arch_no_llm):
        prompt = arch_no_llm._build_execution_prompt_tr("x", "other")
        assert "redo_v2_4_6.ttl" in prompt


# ---------------------------------------------------------------------------
# TestRulesResponse
# ---------------------------------------------------------------------------

class TestRulesResponse:

    def test_en_rules_response_contains_restructured_header(self, arch_no_llm):
        result = arch_no_llm._generate_rules_response("build auth", "other", "en")
        assert "Restructured Prompt v1" in result or "STEP 0" in result

    def test_tr_rules_response_dispatches_to_turkish_prompt(self, arch_no_llm):
        result = arch_no_llm._generate_rules_response("auth yap", "other", "tr")
        assert "ADIM 0" in result

    def test_rules_response_embeds_request(self, arch_no_llm):
        result = arch_no_llm._generate_rules_response("specific_request_xyz", "other", "en")
        assert "specific_request_xyz" in result


# ---------------------------------------------------------------------------
# TestExecutionPlanGeneration
# ---------------------------------------------------------------------------

class TestExecutionPlanGeneration:

    def _packet(self, arch: ArchitectAgent) -> dict:
        return arch._build_role_packet("developer agent")

    def test_en_plan_has_execution_plan_v1_header(self, arch_no_llm):
        packet = self._packet(arch_no_llm)
        plan = arch_no_llm._generate_execution_plan(
            task_type="other",
            role_packet=packet,
            goal_snapshot="build auth",
            memory_context="no context",
            language="en",
        )
        assert "Execution Plan v1" in plan

    def test_tr_plan_has_yurutme_plani_header(self, arch_no_llm):
        packet = self._packet(arch_no_llm)
        plan = arch_no_llm._generate_execution_plan(
            task_type="other",
            role_packet=packet,
            goal_snapshot="auth yap",
            memory_context="",
            language="tr",
        )
        assert "Yurutme Plani v1" in plan

    def test_plan_includes_goal_snapshot(self, arch_no_llm):
        packet = self._packet(arch_no_llm)
        plan = arch_no_llm._generate_execution_plan(
            task_type="other",
            role_packet=packet,
            goal_snapshot="specific_goal_xyz",
            memory_context="",
            language="en",
        )
        assert "specific_goal_xyz" in plan

    def test_plan_includes_deliverables(self, arch_no_llm):
        packet = self._packet(arch_no_llm)
        plan = arch_no_llm._generate_execution_plan(
            task_type="other",
            role_packet=packet,
            goal_snapshot="goal",
            memory_context="",
            language="en",
        )
        # expected_outputs from developer role are rendered as bullets
        assert "Task breakdown" in plan or "Developer notes" in plan

    def test_plan_includes_validation_checklist(self, arch_no_llm):
        packet = self._packet(arch_no_llm)
        plan = arch_no_llm._generate_execution_plan(
            task_type="other",
            role_packet=packet,
            goal_snapshot="goal",
            memory_context="",
            language="en",
        )
        assert "Validation checklist" in plan


# ---------------------------------------------------------------------------
# TestShouldGenerateDesign
# ---------------------------------------------------------------------------

class TestShouldGenerateDesign:

    def test_no_chat_fn_skips_design(self, arch_no_llm):
        ba = _make_ba(is_execution_phase=False)
        assert arch_no_llm._should_generate_design(ba, "direct") is False

    def test_rules_strategy_skips_design(self, arch_with_llm):
        ba = _make_ba(is_execution_phase=False)
        assert arch_with_llm._should_generate_design(ba, "rules") is False

    def test_execution_phase_skips_design(self, arch_with_llm):
        ba = _make_ba(is_execution_phase=True)
        assert arch_with_llm._should_generate_design(ba, "direct") is False

    def test_direct_strategy_with_chat_fn_triggers_design(self, arch_with_llm):
        ba = _make_ba(is_execution_phase=False)
        assert arch_with_llm._should_generate_design(ba, "direct") is True

    def test_execution_phase_with_rules_also_skips(self, arch_with_llm):
        ba = _make_ba(is_execution_phase=True)
        assert arch_with_llm._should_generate_design(ba, "rules") is False

    # ── Option B — workflow_context skips design LLM call ────────────────────

    def test_workflow_context_skips_design(self, arch_with_llm):
        """Non-empty workflow_context means SM plan is the specification — skip design."""
        ba = _make_ba(workflow_context="=== SCRUM MASTER SPRINT PLANI ===\nSprint tasks.")
        assert arch_with_llm._should_generate_design(ba, "direct") is False

    def test_empty_workflow_context_allows_design(self, arch_with_llm):
        """Empty workflow_context (non-workflow request) → design call allowed."""
        ba = _make_ba(workflow_context="")
        assert arch_with_llm._should_generate_design(ba, "direct") is True

    def test_whitespace_workflow_context_allows_design(self, arch_with_llm):
        """Whitespace-only workflow_context strips to empty → design call allowed."""
        ba = _make_ba(workflow_context="   ")
        assert arch_with_llm._should_generate_design(ba, "direct") is True

    def test_workflow_context_skips_even_with_direct_strategy(self, arch_with_llm):
        """Workflow context skip takes priority over strategy=direct."""
        ba = _make_ba(
            workflow_context="=== SM SPRINT PLANI ===\nTask list.",
            strategy_hint="direct",
        )
        assert arch_with_llm._should_generate_design(ba, "direct") is False

    def test_workflow_context_skip_independent_of_execution_phase(self, arch_with_llm):
        """Both workflow_context and execution_phase skip, independently."""
        ba_wf = _make_ba(workflow_context="SM plan here.", is_execution_phase=False)
        ba_ep = _make_ba(workflow_context="", is_execution_phase=True)
        assert arch_with_llm._should_generate_design(ba_wf, "direct") is False
        assert arch_with_llm._should_generate_design(ba_ep, "direct") is False


class TestDesignSkippedForWorkflow:
    """
    Integration-level tests: confirm that when workflow_context is non-empty,
    ArchitectAgent.design() produces a valid TechnicalDesign with all
    deterministic fields populated but design sections empty.
    """

    _WF_CONTEXT = (
        "=== ÜRÜN SAHİBİ HİKAYELERİ ===\n"
        "S-001: User login feature.\n"
        "=== END PO HİKAYELERİ ===\n\n"
        "=== SCRUM MASTER SPRINT PLANI ===\n"
        "Sprint-1: Implement S-001.\n"
        "=== END SPRINT PLANI ==="
    )

    def test_no_llm_call_when_workflow_context_present(self, arch_with_llm):
        """LLM must NOT be called when workflow_context is non-empty."""
        called = []

        def recording_chat_fn(model, messages, **kwargs):
            called.append(messages)
            return {"message": {"content": _STUB_DESIGN_RESPONSE}}

        arch = ArchitectAgent(chat_fn=recording_chat_fn)
        ba = _make_ba(workflow_context=self._WF_CONTEXT)
        arch.design(_make_task(), ba, [])
        assert len(called) == 0, (
            f"LLM was called {len(called)} times — must be 0 for workflow requests"
        )

    def test_has_design_sections_false_for_workflow(self, arch_with_llm):
        """has_design_sections must be False when design call is skipped."""
        arch = ArchitectAgent(chat_fn=_fake_design_chat)
        ba = _make_ba(workflow_context=self._WF_CONTEXT)
        result = arch.design(_make_task(), ba, [])
        assert result.has_design_sections is False

    def test_component_design_empty_for_workflow(self, arch_with_llm):
        arch = ArchitectAgent(chat_fn=_fake_design_chat)
        ba = _make_ba(workflow_context=self._WF_CONTEXT)
        result = arch.design(_make_task(), ba, [])
        assert result.component_design == ""

    def test_api_design_empty_for_workflow(self, arch_with_llm):
        arch = ArchitectAgent(chat_fn=_fake_design_chat)
        ba = _make_ba(workflow_context=self._WF_CONTEXT)
        result = arch.design(_make_task(), ba, [])
        assert result.api_design == ""

    def test_database_design_empty_for_workflow(self, arch_with_llm):
        arch = ArchitectAgent(chat_fn=_fake_design_chat)
        ba = _make_ba(workflow_context=self._WF_CONTEXT)
        result = arch.design(_make_task(), ba, [])
        assert result.database_design == ""

    def test_integration_design_empty_for_workflow(self, arch_with_llm):
        arch = ArchitectAgent(chat_fn=_fake_design_chat)
        ba = _make_ba(workflow_context=self._WF_CONTEXT)
        result = arch.design(_make_task(), ba, [])
        assert result.integration_design == ""

    # ── Deterministic fields still populated ────────────────────────────────

    def test_system_prompt_still_populated_for_workflow(self):
        """system_prompt is deterministic — must be populated even in workflow mode."""
        arch = ArchitectAgent(chat_fn=_fake_design_chat)
        ba = _make_ba(workflow_context=self._WF_CONTEXT)
        result = arch.design(_make_task(), ba, [])
        assert result.system_prompt != ""

    def test_specialist_block_still_populated_for_workflow(self):
        """specialist_block is deterministic — must be populated for SDA to read."""
        arch = ArchitectAgent(chat_fn=_fake_design_chat)
        ba = _make_ba(
            source_request="implement user authentication",
            workflow_context=self._WF_CONTEXT,
        )
        result = arch.design(_make_task(), ba, [])
        # "implement" matches senior_developer_lite profile
        assert isinstance(result.specialist_block, str)

    def test_strategy_still_populated_for_workflow(self):
        """strategy must be resolved — SDA guard reads it."""
        arch = ArchitectAgent(chat_fn=_fake_design_chat)
        ba = _make_ba(workflow_context=self._WF_CONTEXT, strategy_hint="direct")
        result = arch.design(_make_task(), ba, [])
        assert result.strategy == "direct"

    def test_ontology_constraints_still_populated_for_workflow(self):
        """ontology_constraints are loaded from TTL — must still be present."""
        arch = ArchitectAgent(chat_fn=_fake_design_chat)
        ba = _make_ba(workflow_context=self._WF_CONTEXT)
        result = arch.design(_make_task(), ba, [])
        assert isinstance(result.ontology_constraints, list)
        assert len(result.ontology_constraints) > 0

    def test_role_packet_still_populated_for_workflow(self):
        """role_packet is built deterministically — must still be present."""
        arch = ArchitectAgent(chat_fn=_fake_design_chat)
        ba = _make_ba(workflow_context=self._WF_CONTEXT)
        result = arch.design(_make_task(), ba, [])
        assert isinstance(result.role_packet, dict)
        assert len(result.role_packet) > 0

    def test_technical_design_returned_is_valid_instance(self):
        """TechnicalDesign must still be produced — traceability chain intact."""
        from src.agents.development_team.contracts import TechnicalDesign
        arch = ArchitectAgent(chat_fn=_fake_design_chat)
        ba = _make_ba(workflow_context=self._WF_CONTEXT)
        result = arch.design(_make_task(), ba, [])
        assert isinstance(result, TechnicalDesign)


class TestDesignStillGeneratedForDirectRequests:
    """
    Regression tests: non-workflow direct requests must still trigger
    the design LLM call when chat_fn is available.
    """

    def test_llm_called_for_direct_request_without_workflow_context(self):
        """When workflow_context is empty, design LLM call must fire."""
        called = []

        def recording_chat_fn(model, messages, **kwargs):
            called.append(messages)
            return {"message": {"content": _STUB_DESIGN_RESPONSE}}

        arch = ArchitectAgent(chat_fn=recording_chat_fn)
        ba = _make_ba(workflow_context="")   # no workflow context
        arch.design(_make_task(), ba, [])
        assert len(called) == 1, (
            f"LLM was called {len(called)} times — must be 1 for direct requests"
        )

    def test_has_design_sections_true_for_direct_request(self):
        result = ArchitectAgent(chat_fn=_fake_design_chat).design(
            _make_task(), _make_ba(workflow_context=""), []
        )
        assert result.has_design_sections is True

    def test_component_design_populated_for_direct_request(self):
        result = ArchitectAgent(chat_fn=_fake_design_chat).design(
            _make_task(), _make_ba(workflow_context=""), []
        )
        assert result.component_design != ""

    def test_no_chat_fn_still_skips_for_direct_request(self):
        """No LLM + no workflow_context → design skipped (no LLM available)."""
        result = ArchitectAgent(chat_fn=None).design(
            _make_task(), _make_ba(workflow_context=""), []
        )
        assert result.has_design_sections is False


# ---------------------------------------------------------------------------
# TestDesignSectionParsing
# ---------------------------------------------------------------------------

class TestDesignSectionParsing:

    def test_all_six_sections_parsed(self, arch_no_llm):
        sections = arch_no_llm._parse_design_sections(_STUB_DESIGN_RESPONSE)
        assert "component_design"      in sections
        assert "api_design"            in sections
        assert "database_design"       in sections
        assert "architecture_decisions" in sections
        assert "technical_constraints" in sections
        # integration_design is "Not applicable." → empty string
        assert sections.get("integration_design", "") == ""

    def test_not_applicable_yields_empty_string(self, arch_no_llm):
        text = "## Integration Design\nNot applicable."
        sections = arch_no_llm._parse_design_sections(text)
        assert sections.get("integration_design", "sentinel") == ""

    def test_component_design_content_captured(self, arch_no_llm):
        sections = arch_no_llm._parse_design_sections(_STUB_DESIGN_RESPONSE)
        assert "AuthService" in sections["component_design"]

    def test_api_design_content_captured(self, arch_no_llm):
        sections = arch_no_llm._parse_design_sections(_STUB_DESIGN_RESPONSE)
        assert "/api/auth/login" in sections["api_design"]

    def test_architecture_decisions_is_list(self, arch_no_llm):
        sections = arch_no_llm._parse_design_sections(_STUB_DESIGN_RESPONSE)
        assert isinstance(sections["architecture_decisions"], list)

    def test_single_adr_parsed(self, arch_no_llm):
        sections = arch_no_llm._parse_design_sections(_STUB_DESIGN_RESPONSE)
        adrs = sections["architecture_decisions"]
        assert len(adrs) >= 1

    def test_adr_has_title(self, arch_no_llm):
        sections = arch_no_llm._parse_design_sections(_STUB_DESIGN_RESPONSE)
        adr = sections["architecture_decisions"][0]
        assert adr.title != ""
        assert "JWT" in adr.title

    def test_adr_has_context(self, arch_no_llm):
        sections = arch_no_llm._parse_design_sections(_STUB_DESIGN_RESPONSE)
        adr = sections["architecture_decisions"][0]
        assert "scaling" in adr.context.lower() or "stateless" in adr.context.lower()

    def test_adr_has_alternatives(self, arch_no_llm):
        sections = arch_no_llm._parse_design_sections(_STUB_DESIGN_RESPONSE)
        adr = sections["architecture_decisions"][0]
        assert adr.alternatives != ""

    def test_technical_constraints_is_list(self, arch_no_llm):
        sections = arch_no_llm._parse_design_sections(_STUB_DESIGN_RESPONSE)
        assert isinstance(sections["technical_constraints"], list)

    def test_technical_constraints_nonempty(self, arch_no_llm):
        sections = arch_no_llm._parse_design_sections(_STUB_DESIGN_RESPONSE)
        assert len(sections["technical_constraints"]) >= 1

    def test_empty_text_returns_empty_dict(self, arch_no_llm):
        assert arch_no_llm._parse_design_sections("") == {}

    def test_no_headers_returns_empty_dict(self, arch_no_llm):
        result = arch_no_llm._parse_design_sections("This has no ## headers at all.")
        assert result == {}

    def test_multiple_adrs_parsed(self, arch_no_llm):
        text = (
            "## Architecture Decisions\n"
            "Decision: Use JWT\nContext: stateless\n"
            "Consequences: blacklist needed\nAlternatives: sessions\n"
            "Decision: Use PostgreSQL\nContext: relational data\n"
            "Consequences: migration needed\nAlternatives: MongoDB\n"
        )
        sections = arch_no_llm._parse_design_sections(text)
        assert len(sections.get("architecture_decisions", [])) >= 2

    def test_parse_constraint_list_strips_bullets(self, arch_no_llm):
        text = "- Python 3.11\n- FastAPI\n- PostgreSQL"
        constraints = arch_no_llm._parse_constraint_list(text)
        assert "Python 3.11" in constraints
        assert all(not c.startswith("-") for c in constraints)


# ---------------------------------------------------------------------------
# TestDesignSections — LLM stub path
# ---------------------------------------------------------------------------

class TestDesignSections:

    def test_design_sections_populated_with_chat_fn(self, arch_with_llm):
        sections = arch_with_llm._generate_design_sections(
            requirements         = ("build user authentication",),
            acceptance_criteria  = ["User can login with email and password"],
            workflow_context     = "",
            goal_snapshot        = "build user auth",
            scope_boundary       = (),
            ontology_constraints = ["Reuse existing classes"],
            task_type            = "other",
            language             = "en",
        )
        assert "component_design" in sections
        assert sections["component_design"] != ""

    def test_api_design_in_sections(self, arch_with_llm):
        sections = arch_with_llm._generate_design_sections(
            requirements=("build login",), acceptance_criteria=[],
            workflow_context="", goal_snapshot="login", scope_boundary=(),
            ontology_constraints=[], task_type="other", language="en",
        )
        assert "api_design" in sections

    def test_architecture_decisions_in_sections(self, arch_with_llm):
        sections = arch_with_llm._generate_design_sections(
            requirements=("build auth",), acceptance_criteria=[],
            workflow_context="", goal_snapshot="auth", scope_boundary=(),
            ontology_constraints=[], task_type="other", language="en",
        )
        adrs = sections.get("architecture_decisions", [])
        assert isinstance(adrs, list)
        assert len(adrs) >= 1

    def test_no_chat_fn_returns_empty_dict(self, arch_no_llm):
        sections = arch_no_llm._generate_design_sections(
            requirements=("build auth",), acceptance_criteria=[],
            workflow_context="", goal_snapshot="auth", scope_boundary=(),
            ontology_constraints=[], task_type="other", language="en",
        )
        assert sections == {}

    def test_empty_llm_response_raises(self, arch_no_llm):
        arch = ArchitectAgent(chat_fn=_fake_empty_chat)
        with pytest.raises(ValueError, match="Empty design response"):
            arch._generate_design_sections(
                requirements=("x",), acceptance_criteria=[],
                workflow_context="", goal_snapshot="x", scope_boundary=(),
                ontology_constraints=[], task_type="other", language="en",
            )

    def test_llm_error_propagates(self, arch_no_llm):
        arch = ArchitectAgent(chat_fn=_fake_error_chat)
        with pytest.raises(ConnectionError):
            arch._generate_design_sections(
                requirements=("x",), acceptance_criteria=[],
                workflow_context="", goal_snapshot="x", scope_boundary=(),
                ontology_constraints=[], task_type="other", language="en",
            )


# ---------------------------------------------------------------------------
# TestDesignIntegration — design() full path
# ---------------------------------------------------------------------------

class TestDesignIntegration:

    def test_design_returns_technical_design_instance(self, arch_no_llm):
        result = arch_no_llm.design(_make_task(), _make_ba(), [])
        assert isinstance(result, TechnicalDesign)

    def test_strategy_never_auto_in_output(self, arch_no_llm):
        result = arch_no_llm.design(_make_task(), _make_ba(), [])
        assert result.strategy != "auto"
        assert result.strategy in ("direct", "rules")

    def test_ontology_constraints_nonempty(self, arch_no_llm):
        result = arch_no_llm.design(_make_task(), _make_ba(), [])
        assert len(result.ontology_constraints) >= 2

    def test_role_packet_nonempty(self, arch_no_llm):
        result = arch_no_llm.design(_make_task(), _make_ba(), [])
        assert result.role_packet != {}
        assert "target_role" in result.role_packet

    def test_system_prompt_nonempty(self, arch_no_llm):
        result = arch_no_llm.design(_make_task(), _make_ba(), [])
        assert result.system_prompt != ""

    def test_has_design_sections_false_without_llm(self, arch_no_llm):
        result = arch_no_llm.design(_make_task(), _make_ba(), [])
        assert result.has_design_sections is False

    def test_has_design_sections_true_with_llm(self, arch_with_llm):
        result = arch_with_llm.design(_make_task(), _make_ba(), [])
        assert result.has_design_sections is True

    def test_component_design_populated_with_llm(self, arch_with_llm):
        result = arch_with_llm.design(_make_task(), _make_ba(), [])
        assert result.component_design != ""
        assert "AuthService" in result.component_design

    def test_rules_strategy_skips_design_call(self):
        called = []
        def tracking_chat(model, messages, **kwargs):
            called.append(messages)
            return {"message": {"content": _STUB_DESIGN_RESPONSE}}
        arch = ArchitectAgent(chat_fn=tracking_chat)
        ba   = _make_ba(strategy_hint="rules")
        arch.design(_make_task(), ba, [])
        # design LLM call should NOT fire for rules strategy
        assert len(called) == 0

    def test_execution_phase_skips_design_call(self):
        called = []
        def tracking_chat(model, messages, **kwargs):
            called.append(messages)
            return {"message": {"content": _STUB_DESIGN_RESPONSE}}
        arch = ArchitectAgent(chat_fn=tracking_chat)
        ba   = _make_ba(is_execution_phase=True)
        arch.design(_make_task(), ba, [])
        assert len(called) == 0

    def test_caller_strategy_override_honoured(self, arch_no_llm):
        result = arch_no_llm.design(
            _make_task(metadata={"strategy": "rules"}),
            _make_ba(strategy_hint="direct"),
            [],
        )
        assert result.strategy == "rules"

    def test_fallback_on_llm_error_returns_valid_design(self):
        arch = ArchitectAgent(chat_fn=_fake_error_chat)
        result = arch.design(_make_task(), _make_ba(), [])
        # design() catches exception; metadata fields still populated
        assert isinstance(result, TechnicalDesign)
        assert result.has_design_sections is False
        assert result.system_prompt != ""
        assert result.role_packet   != {}

    def test_scope_boundary_in_design_prompt(self):
        prompted = []
        def capturing_chat(model, messages, **kwargs):
            prompted.extend(messages)
            return {"message": {"content": _STUB_DESIGN_RESPONSE}}
        arch = ArchitectAgent(chat_fn=capturing_chat)
        ba   = _make_ba(scope_boundary=("payment system", "admin panel"))
        arch.design(_make_task(), ba, [])
        user_content = " ".join(
            m["content"] for m in prompted if m["role"] == "user"
        )
        assert "payment system" in user_content

    def test_acceptance_criteria_in_design_prompt(self):
        prompted = []
        def capturing_chat(model, messages, **kwargs):
            prompted.extend(messages)
            return {"message": {"content": _STUB_DESIGN_RESPONSE}}
        arch = ArchitectAgent(chat_fn=capturing_chat)
        arch.design(_make_task(), _make_ba(), ["User must log in with email"])
        user_content = " ".join(
            m["content"] for m in prompted if m["role"] == "user"
        )
        assert "User must log in with email" in user_content

    def test_design_is_idempotent_without_llm(self, arch_no_llm):
        ba  = _make_ba()
        td1 = arch_no_llm.design(_make_task(), ba, [])
        td2 = arch_no_llm.design(_make_task(), ba, [])
        assert td1.strategy          == td2.strategy
        assert td1.system_prompt     == td2.system_prompt
        assert td1.role_packet       == td2.role_packet
        assert td1.has_design_sections == td2.has_design_sections

    def test_build_agent_spec_public_method(self, arch_no_llm):
        spec = arch_no_llm.build_agent_spec("developer agent")
        assert "Agent Specification" in spec
        assert "Developer Agent" in spec
        assert "Outputs" in spec
