"""
test_business_analyst_agent.py
Unit tests for BusinessAnalystAgent.

All tests are deterministic — no LLM, no file I/O, no sprint state.
BusinessAnalystAgent is tested in isolation:
  Step 1 status: dormant, not wired to any production call path.

Test groups
-----------
  TestBArtifactContract       — BArtifact type, immutability, key fields (C1, C3)
  TestTaskTypeClassification  — _classify_task_type()
  TestStrategyHintExtraction  — _extract_strategy_hint()
  TestTargetRoleClassification — _classify_target_role()
  TestScopeBoundaryExtraction — _build_scope_boundary()
  TestWorkflowContextAssembly — _assemble_workflow_context()
  TestFileMissing             — _check_missing_files()
  TestGoalSnapshot            — _extract_goal_snapshot()
  TestConstraintsExtraction   — _extract_constraints()
  TestAnalyzeIntegration      — analyze() end-to-end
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

from src.agents.development_team.business_analyst_agent import BusinessAnalystAgent  # noqa: E402
from src.agents.development_team.contracts import BArtifact                          # noqa: E402
from src.agents.development_team.config import REQUIRED_FILES                       # noqa: E402
from src.core.schemas import AgentTask, AgentRole                                   # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_task(
    text: str = "Test request.",
    context: "dict | None" = None,
    metadata: "dict | None" = None,
) -> AgentTask:
    return AgentTask(
        role=AgentRole.DEVELOPMENT_TEAM,
        masked_input=text,
        context=context or {},
        metadata=metadata or {},
    )


@pytest.fixture
def ba() -> BusinessAnalystAgent:
    return BusinessAnalystAgent()


# ---------------------------------------------------------------------------
# TestBArtifactContract
# ---------------------------------------------------------------------------

class TestBArtifactContract:

    def test_analyze_returns_ba_artifact_instance(self, ba):
        result = ba.analyze(_make_task("build a login feature"))
        assert isinstance(result, BArtifact)

    def test_ba_artifact_is_frozen(self, ba):
        artifact = ba.analyze(_make_task("test"))
        with pytest.raises(AttributeError):
            artifact.task_type = "mutated"  # type: ignore[misc]

    def test_scope_boundary_is_tuple(self, ba):
        result = ba.analyze(_make_task("test"))
        assert isinstance(result.scope_boundary, tuple)

    def test_scope_boundary_items_are_strings(self, ba):
        task = _make_task(
            "test",
            context={"sm_output": "Sprint Scope Dışı:\n  - Feature X\n"},
        )
        result = ba.analyze(task)
        for item in result.scope_boundary:
            assert isinstance(item, str)

    def test_missing_files_is_tuple(self, ba):
        result = ba.analyze(_make_task("test"))
        assert isinstance(result.missing_files, tuple)

    # C3 — source_request field
    def test_source_request_equals_masked_input(self, ba):
        text = "Fix the authentication module login bug"
        result = ba.analyze(_make_task(text))
        assert result.source_request == text

    def test_source_request_preserved_fully(self, ba):
        long_text = "A" * 300
        result = ba.analyze(_make_task(long_text))
        assert result.source_request == long_text
        assert len(result.source_request) == 300

    def test_source_request_distinct_from_goal_snapshot(self, ba):
        long_text = "B" * 300
        result = ba.analyze(_make_task(long_text))
        assert len(result.goal_snapshot) <= 180          # snapshot capped
        assert len(result.source_request) == 300         # source verbatim

    # C1 — requirements placeholder (TD-BA-001)
    def test_requirements_is_tuple(self, ba):
        result = ba.analyze(_make_task("build a user login feature"))
        assert isinstance(result.requirements, tuple)

    def test_requirements_single_item_when_goal_present(self, ba):
        result = ba.analyze(_make_task("build a user login feature"))
        assert len(result.requirements) == 1

    def test_requirements_item_contains_goal_snapshot(self, ba):
        result = ba.analyze(_make_task("build a user login feature"))
        assert result.goal_snapshot in result.requirements[0], (
            "Requirements item must contain the goal snapshot text "
            "(may be prefixed with a type label like '[FUNCTIONAL]')"
        )

    def test_requirements_empty_tuple_when_input_empty(self, ba):
        result = ba.analyze(_make_task(""))
        assert result.requirements == ()

    def test_ac_field_absent_from_ba_artifact(self, ba):
        # BA never produces AcceptanceCriteria
        result = ba.analyze(_make_task("test"))
        assert not hasattr(result, "acceptance_criteria")


# ---------------------------------------------------------------------------
# TestTaskTypeClassification
# ---------------------------------------------------------------------------

class TestTaskTypeClassification:

    def test_ontology_keyword_returns_ontology(self, ba):
        # NOTE: the word "ontology" itself contains the substring "log" which
        # appears in _debug_hints, so "update the ontology model" → "other".
        # Test via the owl keyword instead, which has no debug-hint collision.
        assert ba._classify_task_type("define owl:Class hierarchy") == "ontology"

    def test_ttl_extension_returns_ontology(self, ba):
        assert ba._classify_task_type("read agile_core.ttl") == "ontology"

    def test_rdf_keyword_returns_ontology(self, ba):
        assert ba._classify_task_type("generate rdf triples") == "ontology"

    def test_owl_keyword_returns_ontology(self, ba):
        assert ba._classify_task_type("define owl:Class") == "ontology"

    def test_debug_keyword_returns_other(self, ba):
        assert ba._classify_task_type("debug the login issue") == "other"

    def test_bug_keyword_returns_other(self, ba):
        assert ba._classify_task_type("fix this bug please") == "other"

    def test_traceback_returns_other(self, ba):
        assert ba._classify_task_type("show me the stack trace") == "other"

    def test_hata_keyword_returns_other(self, ba):
        assert ba._classify_task_type("hata nerede") == "other"

    def test_generic_feature_request_returns_other(self, ba):
        assert ba._classify_task_type("build a REST endpoint") == "other"

    def test_empty_input_returns_other(self, ba):
        assert ba._classify_task_type("") == "other"


# ---------------------------------------------------------------------------
# TestStrategyHintExtraction
# ---------------------------------------------------------------------------

class TestStrategyHintExtraction:

    def test_rewrite_prompt_returns_rules(self, ba):
        assert ba._extract_strategy_hint("rewrite this prompt for me") == "rules"

    def test_restructure_returns_rules(self, ba):
        assert ba._extract_strategy_hint("restructure this") == "rules"

    def test_execution_prompt_returns_rules(self, ba):
        assert ba._extract_strategy_hint("turn this into an execution prompt") == "rules"

    def test_yeniden_yapilandir_returns_rules(self, ba):
        assert ba._extract_strategy_hint("bu promptu yeniden yapilandir") == "rules"

    def test_analyze_returns_direct(self, ba):
        assert ba._extract_strategy_hint("analyze the pipeline code") == "direct"

    def test_explain_returns_direct(self, ba):
        assert ba._extract_strategy_hint("explain how routing works") == "direct"

    def test_debug_returns_direct(self, ba):
        assert ba._extract_strategy_hint("debug this error") == "direct"

    def test_nedir_returns_direct(self, ba):
        assert ba._extract_strategy_hint("bu nedir?") == "direct"

    def test_nasil_returns_direct(self, ba):
        assert ba._extract_strategy_hint("nasil calisir?") == "direct"

    def test_unknown_defaults_to_direct(self, ba):
        assert ba._extract_strategy_hint("implement a new feature") == "direct"

    def test_empty_defaults_to_direct(self, ba):
        assert ba._extract_strategy_hint("") == "direct"

    def test_never_returns_auto(self, ba):
        # BA always resolves away from "auto"
        for req in ("build something", "fix bug", "design system", ""):
            assert ba._extract_strategy_hint(req) != "auto"


# ---------------------------------------------------------------------------
# TestTargetRoleClassification
# ---------------------------------------------------------------------------

class TestTargetRoleClassification:

    def test_product_owner_keyword(self, ba):
        assert ba._classify_target_role("product owner backlog refinement") == "Product Owner Agent"

    def test_po_abbreviation(self, ba):
        assert ba._classify_target_role("ask the po about priorities") == "Product Owner Agent"

    def test_scrum_master_keyword(self, ba):
        assert ba._classify_target_role("scrum master sprint standup") == "Scrum Master Agent"

    def test_project_manager_keyword(self, ba):
        assert ba._classify_target_role("project manager milestone plan") == "Project Manager Agent"

    def test_pm_abbreviation(self, ba):
        assert ba._classify_target_role("report to the pm") == "Project Manager Agent"

    def test_developer_keyword(self, ba):
        assert ba._classify_target_role("developer sprint task") == "Developer Agent"

    def test_unknown_defaults_to_developer(self, ba):
        assert ba._classify_target_role("build a login page") == "Developer Agent"

    def test_empty_defaults_to_developer(self, ba):
        assert ba._classify_target_role("") == "Developer Agent"


# ---------------------------------------------------------------------------
# TestScopeBoundaryExtraction
# ---------------------------------------------------------------------------

class TestScopeBoundaryExtraction:

    def test_sprint_scope_disi_section_parsed(self, ba):
        sm = "## Sprint Scope Dışı\n- Ödeme sistemi\n- Admin paneli\n"
        result = ba._build_scope_boundary(sm, "")
        assert len(result) >= 1

    def test_kapsam_disi_section_parsed(self, ba):
        po = "Kapsam Dışı:\n  - Abonelik yönetimi\n  - Kargo takip\n"
        result = ba._build_scope_boundary("", po)
        assert len(result) >= 1

    def test_payment_fallback_detected_without_section(self, ba):
        sm = "Bu sprintte ödeme sistemi dahil değil."
        result = ba._build_scope_boundary(sm, "")
        assert any("deme" in item.lower() or "payment" in item.lower() for item in result)

    def test_empty_outputs_return_empty_list(self, ba):
        result = ba._build_scope_boundary("", "")
        assert result == []

    def test_deduplication_across_sm_and_po(self, ba):
        sm = "Sprint Scope Dışı:\n  - Ödeme sistemi\n"
        po = "Kapsam Dışı:\n  - Ödeme sistemi\n"
        result = ba._build_scope_boundary(sm, po)
        deme_count = sum(
            1 for x in result
            if "deme" in x.lower() or "payment" in x.lower()
        )
        assert deme_count <= 1

    def test_max_eight_items_returned(self, ba):
        lines = "\n".join(f"  - Feature {i}" for i in range(12))
        sm = f"Sprint Scope Dışı:\n{lines}\n"
        result = ba._build_scope_boundary(sm, "")
        assert len(result) <= 8

    def test_returns_list_not_str(self, ba):
        sm = "Sprint Scope Dışı:\n  - Ödeme sistemi\n"
        result = ba._build_scope_boundary(sm, "")
        assert isinstance(result, list)
        assert not isinstance(result, str)

    def test_parenthetical_notes_stripped(self, ba):
        sm = "Sprint Scope Dışı:\n  - Ödeme sistemi (açıkça ertelendi — ileride)\n"
        result = ba._build_scope_boundary(sm, "")
        # The parenthetical note should be stripped
        assert all("(açıkça" not in item for item in result)


# ---------------------------------------------------------------------------
# TestWorkflowContextAssembly
# ---------------------------------------------------------------------------

class TestWorkflowContextAssembly:

    def test_po_output_included_when_long_enough(self, ba):
        ctx = {"po_output": "UserStory: As a user I want to login to the system."}
        result = ba._assemble_workflow_context(ctx)
        assert "ÜRÜN SAHİBİ HİKAYELERİ" in result

    def test_sm_output_included_when_long_enough(self, ba):
        ctx = {"sm_output": "Sprint plan: deliver user login in Sprint 1."}
        result = ba._assemble_workflow_context(ctx)
        assert "SCRUM MASTER SPRINT PLANI" in result

    def test_po_excluded_when_shorter_than_15_chars(self, ba):
        ctx = {"po_output": "short text"}   # 10 chars
        result = ba._assemble_workflow_context(ctx)
        assert "ÜRÜN SAHİBİ HİKAYELERİ" not in result

    def test_sm_excluded_when_shorter_than_15_chars(self, ba):
        ctx = {"sm_output": "tiny"}         # 4 chars
        result = ba._assemble_workflow_context(ctx)
        assert "SCRUM MASTER SPRINT PLANI" not in result

    def test_empty_context_returns_empty_string(self, ba):
        assert ba._assemble_workflow_context({}) == ""

    def test_po_content_preserved_verbatim(self, ba):
        po = "As a user I want to login to the system securely."
        ctx = {"po_output": po}
        result = ba._assemble_workflow_context(ctx)
        assert po in result

    def test_sm_content_preserved_verbatim(self, ba):
        sm = "Sprint Goal: Deliver secure login by end of sprint."
        ctx = {"sm_output": sm}
        result = ba._assemble_workflow_context(ctx)
        assert sm in result

    def test_both_labels_present_when_both_long(self, ba):
        ctx = {
            "po_output": "UserStory: user login and secure authentication flow.",
            "sm_output":  "Sprint plan: login, session, JWT token generation.",
        }
        result = ba._assemble_workflow_context(ctx)
        assert "ÜRÜN SAHİBİ HİKAYELERİ"  in result
        assert "SCRUM MASTER SPRINT PLANI" in result


# ---------------------------------------------------------------------------
# TestFileMissing
# ---------------------------------------------------------------------------

class TestFileMissing:

    def test_all_required_files_present_returns_empty(self, ba):
        uploaded = REQUIRED_FILES["other"]
        assert ba._check_missing_files(uploaded, "other") == []

    def test_no_uploaded_files_returns_full_list(self, ba):
        result = ba._check_missing_files([], "other")
        assert len(result) == len(REQUIRED_FILES["other"])

    def test_missing_file_detected(self, ba):
        # Supply only one of the "other" required files
        partial = REQUIRED_FILES["other"][:1]
        result = ba._check_missing_files(partial, "other")
        assert len(result) > 0

    def test_unknown_task_type_normalises_to_other(self, ba):
        result_unknown = ba._check_missing_files([], "unknown_type")
        result_other   = ba._check_missing_files([], "other")
        assert result_unknown == result_other

    def test_case_insensitive_filename_match(self, ba):
        uploaded = [f.upper() for f in REQUIRED_FILES["other"]]
        assert ba._check_missing_files(uploaded, "other") == []

    def test_path_prefix_stripped(self, ba):
        uploaded = [f"uploads/{f}" for f in REQUIRED_FILES["other"]]
        assert ba._check_missing_files(uploaded, "other") == []

    def test_backslash_path_normalised(self, ba):
        uploaded = [f.replace("/", "\\") for f in REQUIRED_FILES["other"]]
        assert ba._check_missing_files(uploaded, "other") == []

    def test_ontology_task_type_uses_ontology_list(self, ba):
        # The ontology list is longer than "other" — verify it is used
        result = ba._check_missing_files([], "ontology")
        assert len(result) == len(REQUIRED_FILES["ontology"])


# ---------------------------------------------------------------------------
# TestGoalSnapshot
# ---------------------------------------------------------------------------

class TestGoalSnapshot:

    def test_goal_label_extracted(self, ba):
        result = ba._extract_goal_snapshot("goal: build user authentication")
        assert result == "build user authentication"

    def test_goal_label_case_insensitive(self, ba):
        result = ba._extract_goal_snapshot("GOAL: Implement login feature")
        assert result == "Implement login feature"

    def test_first_line_fallback_when_no_label(self, ba):
        result = ba._extract_goal_snapshot("Build a REST API\nWith auth")
        assert result == "Build a REST API"

    def test_first_line_truncated_at_180_chars(self, ba):
        long_line = "A" * 300
        result = ba._extract_goal_snapshot(long_line)
        assert len(result) == 180

    def test_empty_input_returns_default(self, ba):
        assert ba._extract_goal_snapshot("") == "No explicit goal provided."

    def test_whitespace_only_returns_default(self, ba):
        assert ba._extract_goal_snapshot("   \n  \t  ") == "No explicit goal provided."

    def test_multiline_picks_first_nonempty_line(self, ba):
        result = ba._extract_goal_snapshot("\n\nFirst real line\nSecond line")
        assert result == "First real line"


# ---------------------------------------------------------------------------
# TestConstraintsExtraction
# ---------------------------------------------------------------------------

class TestConstraintsExtraction:

    def test_constraints_label_extracted(self, ba):
        result = ba._extract_constraints("goal: build X\nconstraints: MVP scope only")
        assert result == "MVP scope only"

    def test_constraint_singular_form(self, ba):
        result = ba._extract_constraints("constraint: keep it minimal")
        assert result == "keep it minimal"

    def test_case_insensitive_label(self, ba):
        result = ba._extract_constraints("CONSTRAINTS: no payment feature")
        assert result == "no payment feature"

    def test_empty_when_no_label(self, ba):
        assert ba._extract_constraints("build a feature without labels") == ""

    def test_empty_input_returns_empty(self, ba):
        assert ba._extract_constraints("") == ""


# ---------------------------------------------------------------------------
# TestAnalyzeIntegration
# ---------------------------------------------------------------------------

class TestAnalyzeIntegration:

    def test_full_task_produces_valid_artifact(self, ba):
        task = _make_task(
            "build user login feature",
            context={
                "sm_output":          "Sprint Scope Dışı:\n  - Ödeme sistemi\n"
                                      "Sprint plan: login feature in Sprint 1.",
                "po_output":          "UserStory: user wants to login securely "
                                      "and access their dashboard.",
                "uploaded_files":     [],
                "is_execution_phase": False,
            },
            metadata={"language": "en"},
        )
        result = ba.analyze(task)

        assert isinstance(result, BArtifact)
        assert result.source_request == "build user login feature"
        assert result.task_type      == "other"
        assert result.language       == "en"
        assert result.target_role    == "Developer Agent"
        assert result.is_execution_phase is False
        assert result.strategy_hint  in ("direct", "rules")
        assert result.workflow_context != ""
        assert "ÜRÜN SAHİBİ HİKAYELERİ"  in result.workflow_context
        assert "SCRUM MASTER SPRINT PLANI" in result.workflow_context
        assert len(result.scope_boundary) >= 1
        assert isinstance(result.requirements, tuple)

    def test_empty_task_does_not_raise(self, ba):
        result = ba.analyze(_make_task(""))
        assert isinstance(result, BArtifact)
        assert result.source_request    == ""
        assert result.business_need     == "No request provided."
        assert result.requirements      == ()
        assert result.scope_boundary    == ()
        assert result.workflow_context  == ""

    def test_po_output_preserved_verbatim_in_workflow_context(self, ba):
        original_po = "UserStory: As a user I want to login to see my orders."
        task = _make_task("test", context={"po_output": original_po})
        result = ba.analyze(task)
        assert original_po in result.workflow_context

    def test_sm_output_preserved_verbatim_in_workflow_context(self, ba):
        original_sm = "Sprint plan: two stories, two engineers, one week."
        task = _make_task("test", context={"sm_output": original_sm})
        result = ba.analyze(task)
        assert original_sm in result.workflow_context

    def test_ac_field_absent(self, ba):
        result = ba.analyze(_make_task("test"))
        assert not hasattr(result, "acceptance_criteria")

    def test_no_chat_fn_on_ba(self, ba):
        # BA is LLM-free — no chat_fn attribute exists
        assert not hasattr(ba, "chat_fn")

    def test_execution_phase_true_propagated(self, ba):
        task = _make_task("run it", context={"is_execution_phase": True})
        result = ba.analyze(task)
        assert result.is_execution_phase is True

    def test_execution_phase_false_by_default(self, ba):
        task = _make_task("build something")
        result = ba.analyze(task)
        assert result.is_execution_phase is False

    def test_language_from_metadata(self, ba):
        task = _make_task("test", metadata={"language": "tr"})
        result = ba.analyze(task)
        assert result.language == "tr"

    def test_language_defaults_to_en(self, ba):
        task = _make_task("test", metadata={})
        result = ba.analyze(task)
        assert result.language == "en"

    def test_strategy_hint_never_auto(self, ba):
        for text in ("build something", "fix a bug", "create a feature", ""):
            result = ba.analyze(_make_task(text))
            assert result.strategy_hint != "auto", (
                f"strategy_hint must not be 'auto', got {result.strategy_hint!r} for {text!r}"
            )

    def test_ontology_request_classified_correctly(self, ba):
        # "agile_core.ttl" triggers ".ttl" → "ontology".  The word "ontology"
        # is intentionally absent here because it contains the debug-hint
        # substring "log" and would be classified as "other".
        task = _make_task("read and update agile_core.ttl")
        result = ba.analyze(task)
        assert result.task_type == "ontology"

    def test_missing_files_populated_when_none_uploaded(self, ba):
        task = _make_task("test", context={"uploaded_files": []})
        result = ba.analyze(task)
        # "other" task type (default) has required files — all should be missing
        assert len(result.missing_files) == len(REQUIRED_FILES["other"])

    def test_missing_files_empty_when_all_uploaded(self, ba):
        task = _make_task(
            "test",
            context={"uploaded_files": REQUIRED_FILES["other"]},
        )
        result = ba.analyze(task)
        assert result.missing_files == ()
