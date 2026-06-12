"""Tests for the Recruitment HR Ontology and scope guard integration.

Covers:
  - ontology file exists and parses without error
  - documentation file exists
  - ontology contains expected process stage individuals
  - ontology contains evaluation dimension individuals
  - ontology contains decision type individuals
  - ontology contains out-of-scope operation individuals
  - ontology contains automation action individuals
  - ontology contains risk signal individuals
  - recruitment_contract helpers return correct types
  - scope guard correctly rejects non-recruitment HR queries
  - scope guard does NOT block legitimate recruitment queries
"""
from __future__ import annotations

import pytest
from pathlib import Path


# ── Fixtures and helpers ──────────────────────────────────────────────────────

REPO_ROOT = Path(__file__).resolve().parents[1]
ONTOLOGY_FILE = REPO_ROOT / "ontologies" / "hr_ontology.ttl"
DOCS_FILE = REPO_ROOT / "docs" / "recruitment_hr_ontology.md"


@pytest.fixture(autouse=True)
def reset_hr_graph():
    """Reset the ontology graph cache between tests."""
    from src.ontology.recruitment_contract import _reset_cache_for_tests
    _reset_cache_for_tests()
    yield
    _reset_cache_for_tests()


# ── Task A: File existence ────────────────────────────────────────────────────

def test_ontology_file_exists():
    assert ONTOLOGY_FILE.exists(), f"hr_ontology.ttl not found at {ONTOLOGY_FILE}"


def test_ontology_documentation_exists():
    assert DOCS_FILE.exists(), f"recruitment_hr_ontology.md not found at {DOCS_FILE}"


def test_ontology_file_is_turtle():
    content = ONTOLOGY_FILE.read_text(encoding="utf-8")
    assert "@prefix hr:" in content
    assert "owl:Ontology" in content


# ── Task B: Ontology parseability ─────────────────────────────────────────────

def test_ontology_parseable_with_rdflib():
    pytest.importorskip("rdflib", reason="rdflib not installed")
    from rdflib import Graph
    g = Graph()
    g.parse(str(ONTOLOGY_FILE), format="turtle")
    assert len(g) > 0, "Graph is empty after parsing"


def test_ontology_graph_loads_via_contract():
    pytest.importorskip("rdflib", reason="rdflib not installed")
    from src.ontology.recruitment_contract import load_hr_graph
    g = load_hr_graph()
    assert g is not None, "load_hr_graph() returned None"


# ── Task C: Process stage vocabulary ─────────────────────────────────────────

def test_ontology_has_process_stages():
    pytest.importorskip("rdflib", reason="rdflib not installed")
    from src.ontology.recruitment_contract import valid_process_stages
    stages = valid_process_stages()
    assert len(stages) >= 6, f"Expected at least 6 process stages, got {len(stages)}: {stages}"


def test_process_stage_codes_present():
    pytest.importorskip("rdflib", reason="rdflib not installed")
    from src.ontology.recruitment_contract import valid_process_stages
    stages = valid_process_stages()
    required_codes = {"cv_analyze", "candidate_match", "shortlist", "interview_questions",
                      "schedule_interview", "outreach_draft"}
    missing = required_codes - set(stages.keys())
    assert not missing, f"Missing expected stage codes: {missing}"


def test_process_stages_have_turkish_labels():
    pytest.importorskip("rdflib", reason="rdflib not installed")
    from src.ontology.recruitment_contract import valid_process_stages
    stages = valid_process_stages()
    for code, label in stages.items():
        assert label, f"Stage '{code}' has empty Turkish label"


# ── Task D: Evaluation dimension vocabulary ───────────────────────────────────

def test_ontology_has_evaluation_dimensions():
    pytest.importorskip("rdflib", reason="rdflib not installed")
    from src.ontology.recruitment_contract import evaluation_dimensions
    dims = evaluation_dimensions()
    assert len(dims) >= 4, f"Expected at least 4 evaluation dimensions, got {len(dims)}"


def test_evaluation_dimension_codes_present():
    pytest.importorskip("rdflib", reason="rdflib not installed")
    from src.ontology.recruitment_contract import evaluation_dimensions
    dims = evaluation_dimensions()
    codes = {d["code"] for d in dims}
    required = {"skill_fit", "seniority_fit", "location_fit", "experience_fit"}
    missing = required - codes
    assert not missing, f"Missing evaluation dimension codes: {missing}"


# ── Task E: Decision type vocabulary ──────────────────────────────────────────

def test_ontology_has_decision_types():
    pytest.importorskip("rdflib", reason="rdflib not installed")
    from src.ontology.recruitment_contract import decision_types
    decisions = decision_types()
    assert len(decisions) >= 3, f"Expected at least 3 decision types, got {len(decisions)}"


def test_decision_types_include_hire_reject_conditional():
    pytest.importorskip("rdflib", reason="rdflib not installed")
    from src.ontology.recruitment_contract import decision_types
    codes = {d["code"] for d in decision_types()}
    assert "hire" in codes
    assert "reject" in codes
    assert "conditional" in codes


def test_hire_reject_require_evidence():
    pytest.importorskip("rdflib", reason="rdflib not installed")
    from src.ontology.recruitment_contract import decision_types
    for d in decision_types():
        if d["code"] in ("hire", "reject", "conditional"):
            assert d["requires_evidence"], \
                f"Decision '{d['code']}' should require evidence but requiresEvidence=False"


# ── Task F: Automation action vocabulary ──────────────────────────────────────

def test_ontology_has_automation_actions():
    pytest.importorskip("rdflib", reason="rdflib not installed")
    from src.ontology.recruitment_contract import valid_automation_actions
    actions = valid_automation_actions()
    assert len(actions) >= 4, f"Expected at least 4 automation actions, got {len(actions)}"


def test_automation_action_codes_present():
    pytest.importorskip("rdflib", reason="rdflib not installed")
    from src.ontology.recruitment_contract import valid_automation_actions
    actions = valid_automation_actions()
    required = {"shortlist_to_sheets", "notify_slack", "create_calendar_event", "log_to_ats"}
    missing = required - set(actions.keys())
    assert not missing, f"Missing automation action codes: {missing}"


def test_send_outreach_requires_human_approval():
    pytest.importorskip("rdflib", reason="rdflib not installed")
    from src.ontology.recruitment_contract import valid_automation_actions
    actions = valid_automation_actions()
    assert "send_outreach_email" in actions, "send_outreach_email action missing"
    assert actions["send_outreach_email"] is True, \
        "send_outreach_email should require human approval"


# ── Task G: Out-of-scope operations ───────────────────────────────────────────

def test_ontology_has_out_of_scope_operations():
    pytest.importorskip("rdflib", reason="rdflib not installed")
    from src.ontology.recruitment_contract import out_of_scope_keywords
    keywords = out_of_scope_keywords()
    assert len(keywords) >= 5, f"Expected at least 5 out-of-scope keywords, got {len(keywords)}"


def test_out_of_scope_includes_payroll_keyword():
    pytest.importorskip("rdflib", reason="rdflib not installed")
    from src.ontology.recruitment_contract import out_of_scope_keywords
    keywords = out_of_scope_keywords()
    assert "bordro" in keywords, f"'bordro' not in out-of-scope keywords: {keywords}"


# ── Task H: Risk signals ──────────────────────────────────────────────────────

def test_ontology_has_risk_signals():
    pytest.importorskip("rdflib", reason="rdflib not installed")
    from src.ontology.recruitment_contract import risk_signals
    risks = risk_signals()
    assert len(risks) >= 4, f"Expected at least 4 risk signals, got {len(risks)}"


def test_risk_signals_sorted_by_severity():
    pytest.importorskip("rdflib", reason="rdflib not installed")
    from src.ontology.recruitment_contract import risk_signals
    risks = risk_signals()
    severities = [r["severity"] for r in risks]
    assert severities == sorted(severities, reverse=True), \
        "Risk signals should be sorted by severity descending"


def test_hallucination_risk_is_critical():
    pytest.importorskip("rdflib", reason="rdflib not installed")
    from src.ontology.recruitment_contract import risk_signals
    risks = {r["code"]: r for r in risk_signals()}
    assert "hallucination" in risks, "hallucination risk signal missing"
    assert risks["hallucination"]["severity"] == 3, \
        "Hallucination risk should be severity 3 (Critical)"


def test_risk_signals_have_validator_check_names():
    pytest.importorskip("rdflib", reason="rdflib not installed")
    from src.ontology.recruitment_contract import risk_signals
    for risk in risk_signals():
        assert risk.get("validator_check"), \
            f"Risk '{risk['code']}' is missing validatorCheckName"


# ── Task I: Context builder ───────────────────────────────────────────────────

def test_build_recruitment_context_returns_string():
    pytest.importorskip("rdflib", reason="rdflib not installed")
    from src.ontology.recruitment_contract import build_recruitment_context
    ctx = build_recruitment_context()
    assert isinstance(ctx, str)
    assert len(ctx) > 50


def test_build_recruitment_context_contains_stage_codes():
    pytest.importorskip("rdflib", reason="rdflib not installed")
    from src.ontology.recruitment_contract import build_recruitment_context
    ctx = build_recruitment_context()
    assert "cv_analyze" in ctx
    assert "candidate_match" in ctx


def test_build_recruitment_context_contains_decision_labels():
    pytest.importorskip("rdflib", reason="rdflib not installed")
    from src.ontology.recruitment_contract import build_recruitment_context
    ctx = build_recruitment_context()
    # Turkish decision labels should appear
    assert "Önerilir" in ctx or "hire" in ctx


# ── Task J: Scope guard in hr_runner ─────────────────────────────────────────

def test_scope_guard_rejects_payroll():
    from src.pipeline.hr_runner import _is_out_of_scope
    assert _is_out_of_scope("Maaş bordrosunu göster")
    assert _is_out_of_scope("Bu ayin bordrosu hazır mı?")
    assert _is_out_of_scope("Bordro işlemi ne zaman yapılıyor?")


def test_scope_guard_rejects_leave_request():
    from src.pipeline.hr_runner import _is_out_of_scope
    assert _is_out_of_scope("Yıllık izin talebimi nasıl yapabilirim?")
    assert _is_out_of_scope("Hastalık izni almak istiyorum")
    assert _is_out_of_scope("İzin başvurusu nereden yapılır?")


def test_scope_guard_rejects_performance_review():
    from src.pipeline.hr_runner import _is_out_of_scope
    assert _is_out_of_scope("Performans değerlendirmem ne zaman?")
    assert _is_out_of_scope("Yetkinlik değerlendirme formu")


def test_scope_guard_rejects_severance():
    from src.pipeline.hr_runner import _is_out_of_scope
    assert _is_out_of_scope("Kıdem tazminatım ne kadar olur?")
    assert _is_out_of_scope("İhbar tazminatı hesaplama")


def test_scope_guard_rejects_sgk():
    from src.pipeline.hr_runner import _is_out_of_scope
    assert _is_out_of_scope("SGK prim bildirimi")
    assert _is_out_of_scope("Sosyal güvenlik prim ödemesi")


def test_scope_guard_rejects_salary_raise():
    from src.pipeline.hr_runner import _is_out_of_scope
    assert _is_out_of_scope("Maaş zammı talep etmek istiyorum")
    assert _is_out_of_scope("Ücret artışı ne zaman yapılacak?")


# ── Task K: Scope guard does NOT block legitimate recruitment queries ──────────

def test_scope_guard_allows_cv_analysis():
    from src.pipeline.hr_runner import _is_out_of_scope
    assert not _is_out_of_scope("Bu özgeçmişi analiz eder misin?")
    assert not _is_out_of_scope("CV değerlendirmesi yap")


def test_scope_guard_allows_candidate_match():
    from src.pipeline.hr_runner import _is_out_of_scope
    assert not _is_out_of_scope("Ahmet Yılmaz adayını Backend Developer pozisyonu için değerlendir")
    assert not _is_out_of_scope("Bu aday uygun mu?")


def test_scope_guard_allows_interview_scheduling():
    from src.pipeline.hr_runner import _is_out_of_scope
    assert not _is_out_of_scope("30 Nisan saat 14:00 için görüşme planla")
    assert not _is_out_of_scope("Mülakat randevusu oluştur")


def test_scope_guard_allows_shortlist():
    from src.pipeline.hr_runner import _is_out_of_scope
    assert not _is_out_of_scope("En iyi 5 adayı kısa listeye al")
    assert not _is_out_of_scope("Adayları sırala")


def test_scope_guard_allows_outreach():
    from src.pipeline.hr_runner import _is_out_of_scope
    assert not _is_out_of_scope("Bu aday için işe davet mesajı yaz")
    assert not _is_out_of_scope("E-posta taslağı hazırla")


def test_scope_guard_allows_budget_query():
    from src.pipeline.hr_runner import _is_out_of_scope
    assert not _is_out_of_scope("Bütçe durumum nedir?")
    assert not _is_out_of_scope("Kaç token kaldı?")


def test_scope_guard_allows_interview_questions():
    from src.pipeline.hr_runner import _is_out_of_scope
    assert not _is_out_of_scope("Bu aday için mülakat soruları hazırla")
    assert not _is_out_of_scope("5 teknik soru öner")
