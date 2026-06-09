"""tests/test_hr_phase_b23.py — Phase B.2.3: Expanded Footprint Analytics.

Tests verify:
  - Communication metrics (counts, rates, confidence)
  - Interview question classification (deterministic, keyword-based)
  - Evaluation category extraction (deterministic keyword mapping)
  - Pipeline metrics (transitions, timing)
  - Confidence model (per-section, independent)
  - No-data graceful handling
  - Protected-attribute safety (no demographic inference)
  - API schema backward compatibility (existing fields intact)
  - UI rendering compatibility (section ids present in HTML)
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest

from src.pipeline.hr import audit_logger
from src.pipeline.hr import footprint_engine
from src.pipeline.hr import recruiter_profile_store as profile_store
from src.pipeline.hr.footprint_engine import (
    _classify_question,
    _classify_eval_item,
    compute_communication_metrics,
    compute_interview_metrics,
    compute_evaluation_metrics,
    compute_pipeline_metrics,
    _section_confidence,
)

import scripts.seed_hr_footprint_demo as seed_script


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def isolated_stores(tmp_path, monkeypatch):
    monkeypatch.setattr(audit_logger, "_DATA_DIR", tmp_path / "hr_profiles")
    monkeypatch.setattr(profile_store, "_DATA_DIR", tmp_path / "hr_profiles")
    monkeypatch.setenv("HR_AUTH_ENABLED", "false")
    return tmp_path


@pytest.fixture
def seeded_persona_a(isolated_stores):
    """Seed demo-persona-a-technical into isolated store and return its footprint."""
    seed_script.seed_persona("demo-persona-a-technical", global_seed=42)
    return footprint_engine.compute_footprint_summary("demo-persona-a-technical")


@pytest.fixture
def seeded_all(isolated_stores):
    seed_script.seed_all(global_seed=42)


# ── Confidence model ──────────────────────────────────────────────────────────

def test_section_confidence_low_medium_high_thresholds():
    """Confidence transitions must match the spec: 0-4 low, 5-20 medium, 21+ high."""
    for n in range(5):
        assert _section_confidence(n) == "low", f"n={n} should be low"
    for n in range(5, 21):
        assert _section_confidence(n) == "medium", f"n={n} should be medium"
    for n in [21, 30, 100]:
        assert _section_confidence(n) == "high", f"n={n} should be high"


# ── Communication metrics ─────────────────────────────────────────────────────

def test_communication_metrics_empty_store_returns_zero_counts():
    m = compute_communication_metrics([])
    assert m["total_emails"] == 0
    assert m["average_email_length"] is None
    assert m["median_email_length"] is None
    assert m["contains_greeting_rate"] is None
    assert m["confidence"] == "low"
    assert m["data_confidence"] == "low"


def test_communication_metrics_counts_and_rates_are_correct():
    events = [
        {"email_length": 400, "contains_greeting": True,  "contains_next_steps": True,
         "contains_schedule": True,  "contains_feedback": False},
        {"email_length": 200, "contains_greeting": False, "contains_next_steps": True,
         "contains_schedule": False, "contains_feedback": True},
        {"email_length": 300, "contains_greeting": True,  "contains_next_steps": False,
         "contains_schedule": True,  "contains_feedback": False},
    ]
    m = compute_communication_metrics(events)
    assert m["total_emails"] == 3
    assert m["average_email_length"] == pytest.approx(300.0, abs=0.1)
    assert m["median_email_length"] == 300.0
    assert m["contains_greeting_rate"] == pytest.approx(2/3, abs=0.01)
    assert m["contains_next_steps_rate"] == pytest.approx(2/3, abs=0.01)
    assert m["contains_schedule_rate"] == pytest.approx(2/3, abs=0.01)
    assert m["contains_feedback_rate"] == pytest.approx(1/3, abs=0.01)
    assert m["confidence"] == "low"  # n=3 → low


def test_communication_metrics_confidence_scales_with_sample_size():
    base = {"email_length": 300, "contains_greeting": True,
            "contains_next_steps": False, "contains_schedule": False, "contains_feedback": False}
    assert compute_communication_metrics([base] * 3)["confidence"] == "low"
    assert compute_communication_metrics([base] * 10)["confidence"] == "medium"
    assert compute_communication_metrics([base] * 25)["confidence"] == "high"


def test_communication_metrics_no_tone_fields_in_output(isolated_stores, seeded_persona_a):
    """Communication metrics MUST NOT contain any inferred tone/style label."""
    m = seeded_persona_a.communication_metrics
    assert m is not None
    for forbidden in ("tone", "inferred_tone", "style", "personality",
                      "warm", "cold", "friendly", "aggressive"):
        assert forbidden not in m, f"forbidden interpretation field '{forbidden}' in communication_metrics"


# ── Interview question classification ─────────────────────────────────────────

def test_question_classification_technical():
    """Turkish technical questions must be classified correctly."""
    tech_qs = [
        "Kod tabanında performans sorunu tespit ettiğinizde izlediğiniz adımlar nelerdir?",
        "Az kaynakla yüksek trafiği karşılayan bir sistemi nasıl tasarlardınız?",
        "Bir API tasarımında geriye dönük uyumluluğu nasıl sağlarsınız?",
        "Üretim ortamında bir hata oluştuğunda izlediğiniz inceleme süreci nasıldır?",
        "Test kapsamını artırmak için hangi yöntemleri tercih edersiniz?",
        "Bu pozisyonun gerektirdiği teknoloji yığınında karşılaştığınız en zorlu teknik sorunu nasıl çözdünüz?",
    ]
    for q in tech_qs:
        label = _classify_question(q)
        assert label == "technical", f"Expected technical, got {label!r} for: {q[:60]}"


def test_question_classification_behavioral():
    beh_qs = [
        "Bir ekip içinde fikir ayrılığı yaşandığında ortak bir çözüme nasıl ulaştınız?",
        "Önceliklerin aniden değiştiği bir durumda iş planınızı nasıl yeniden düzenlediniz?",
        "Birlikte çalıştığınız bir ekip arkadaşına nasıl destek oldunuz?",
    ]
    for q in beh_qs:
        label = _classify_question(q)
        assert label == "behavioral", f"Expected behavioral, got {label!r} for: {q[:60]}"


def test_question_classification_project_based():
    proj_qs = [
        "Son bir yılda üzerinde çalıştığınız proje hakkında somut katkılarınızı anlatır mısınız?",
        "Bir projede teknik kapsamı değiştirmeniz gerektiğinde bunu ekibe nasıl ilettiniz?",
    ]
    for q in proj_qs:
        label = _classify_question(q)
        assert label == "project_based", f"Expected project_based, got {label!r} for: {q[:60]}"


def test_question_classification_gap_probe():
    gap_qs = [
        # "gereksinimleri" contains "gereksinim" ✓
        "İlan gereksinimleri ile mevcut deneyiminiz arasındaki farkı nasıl kapatmayı planlıyorsunuz?",
        # "eksiklik" (root form — avoids k→ğ mutation in "eksikliği")
        "Özgeçmişinizdeki teknik eksiklik alanlarını nasıl kapatmayı planlıyorsunuz?",
    ]
    for q in gap_qs:
        label = _classify_question(q)
        assert label == "gap_probe", f"Expected gap_probe, got {label!r} for: {q[:60]}"


def test_question_classification_is_deterministic():
    """Same input always produces same output — no randomness."""
    q = "Kod tabanında performans sorunu tespit ettiğinizde izlediğiniz adımlar nelerdir?"
    results = {_classify_question(q) for _ in range(10)}
    assert len(results) == 1, "Classification is not deterministic"


def test_question_classification_priority_gap_probe_over_technical():
    """gap_probe wins over technical when question contains both signals."""
    q = "Mevcut deneyiminizle kod tabanını kapatmak için hangi teknik adımları atacaksınız?"
    assert _classify_question(q) == "gap_probe"


def test_question_classification_empty_string():
    assert _classify_question("") == "general"
    assert _classify_question("   ") == "general"


def test_interview_metrics_ratios_sum_to_one(isolated_stores, seeded_persona_a):
    im = seeded_persona_a.interview_metrics
    assert im is not None
    ratio_keys = ["gap_probe_ratio", "project_based_ratio", "star_ratio",
                  "behavioral_ratio", "technical_ratio", "general_ratio"]
    total = sum(im[k] for k in ratio_keys if im[k] is not None)
    assert total == pytest.approx(1.0, abs=0.01), f"Ratios sum to {total}, expected 1.0"


def test_interview_metrics_persona_a_has_high_technical_ratio(isolated_stores, seeded_persona_a):
    """demo-persona-a-technical seeds 6/10 technical questions per interview."""
    im = seeded_persona_a.interview_metrics
    assert im is not None
    assert im["technical_ratio"] >= 0.50, (
        f"Persona A should have ≥50% technical questions, got {im['technical_ratio']}"
    )


def test_interview_metrics_no_ltr_computed_in_store(isolated_stores):
    """interview_events store must NOT contain technical_ratio or behavioral_ratio — those
    are computed here in footprint_engine. Verify the raw store is clean."""
    rid = "rec-iv-raw-check"
    audit_logger.log_interview_event(
        rid, candidate_id="c1", job_id="j1", job_title="Backend Developer",
        generated_questions=["Soru A?", "Soru B?"], candidate_score=70.0,
    )
    raw_events = audit_logger.read_interview_events(rid, n=5)
    for ev in raw_events:
        assert "technical_ratio" not in ev
        assert "behavioral_ratio" not in ev
        assert "star_ratio" not in ev


# ── Evaluation category extraction ───────────────────────────────────────────

def test_eval_item_classification_technical_depth():
    tech_items = [
        "teknik derinlik ve sistem tasarımı yaklaşımı net biçimde ifade edildi",
        "kod örnekleri test edilebilir ve okunabilir yapıda",
        "performans optimizasyonu konusunda somut örnekler sunuldu",
    ]
    for item in tech_items:
        cat = _classify_eval_item(item)
        assert cat == "technical_depth", f"Expected technical_depth, got {cat!r} for: {item[:50]}"


def test_eval_item_classification_teamwork():
    items = [
        "ekip içi iletişimi somut örneklerle açıkladı",
        "çapraz ekip koordinasyonunda aktif rol üstlendiğini belirtti",
    ]
    for item in items:
        cat = _classify_eval_item(item)
        assert cat == "teamwork", f"Expected teamwork, got {cat!r} for: {item[:50]}"


def test_eval_item_classification_communication():
    items = [
        "süreç içi paylaşım alışkanlıkları net biçimde tarif edildi",
        "geri bildirim alışverişine açık bir yaklaşım sergiledi",
    ]
    for item in items:
        cat = _classify_eval_item(item)
        assert cat == "communication", f"Expected communication, got {cat!r} for: {item[:50]}"


def test_eval_item_classification_empty():
    assert _classify_eval_item("") == "other"
    assert _classify_eval_item("   ") == "other"


def test_evaluation_metrics_empty_store():
    m = compute_evaluation_metrics([])
    assert m["sample_size"] == 0
    assert m["most_common_strength_category"] is None
    assert m["most_common_weakness_category"] is None
    assert m["most_common_recommendation"] is None
    assert m["confidence"] == "low"


def test_evaluation_metrics_recommendation_distribution(isolated_stores, seeded_persona_a):
    em = seeded_persona_a.evaluation_metrics
    assert em is not None
    recs = em["recommendation_distribution"]
    # All known recommendation labels must be present
    for key in ("proceed_to_next_round", "recruiter_review_required", "not_currently_recommended"):
        assert key in recs, f"Missing recommendation key: {key}"
    # Frequencies must sum to ~1.0
    total = sum(v for v in recs.values() if v is not None and v > 0)
    assert total == pytest.approx(1.0, abs=0.01)


def test_evaluation_metrics_no_forbidden_inferences(isolated_stores, seeded_all):
    """Evaluation metrics must never contain demographic inference or persona labels."""
    for rid in seed_script.PERSONA_IDS:
        s = footprint_engine.compute_footprint_summary(rid)
        em = s.evaluation_metrics
        assert em is not None
        for text_val in (
            str(em.get("most_common_strength_category", "")),
            str(em.get("most_common_weakness_category", "")),
            str(em.get("most_common_recommendation", "")),
        ):
            for forbidden in ("gender", "age", "nationality", "ethnicity", "religion",
                              "health", "family", "political", "persona"):
                assert forbidden not in text_val.lower()


# ── Pipeline metrics ──────────────────────────────────────────────────────────

def test_pipeline_metrics_empty_store():
    m = compute_pipeline_metrics([])
    assert m["total_transitions"] == 0
    assert m["most_common_transition"] is None
    assert m["average_time_to_screened_minutes"] == "insufficient_timing_data"
    assert m["confidence"] == "low"


def test_pipeline_metrics_counts_transitions_correctly():
    events = [
        {"candidate_id": "c1", "from_stage": "applied",   "to_stage": "screening",
         "timestamp": "2026-01-01T10:00:00+00:00"},
        {"candidate_id": "c1", "from_stage": "screening", "to_stage": "ai_screening",
         "timestamp": "2026-01-01T11:00:00+00:00"},
        {"candidate_id": "c2", "from_stage": "applied",   "to_stage": "screening",
         "timestamp": "2026-01-01T12:00:00+00:00"},
        {"candidate_id": "c2", "from_stage": "screening", "to_stage": "rejected",
         "timestamp": "2026-01-01T13:00:00+00:00"},
    ]
    m = compute_pipeline_metrics(events)
    assert m["total_transitions"] == 4
    assert m["transition_counts"]["applied→screening"] == 2
    assert m["transition_counts"]["screening→ai_screening"] == 1
    assert m["most_common_transition"] == "applied→screening"


def test_pipeline_metrics_timing_with_real_intervals():
    """When events are >60s apart, timing should be computed (not 'insufficient_timing_data')."""
    events = [
        {"candidate_id": "c1", "from_stage": "applied",   "to_stage": "screening",
         "timestamp": "2026-01-01T10:00:00+00:00"},
        {"candidate_id": "c1", "from_stage": "screening", "to_stage": "ai_screening",
         "timestamp": "2026-01-01T11:30:00+00:00"},  # 90 min later
    ]
    m = compute_pipeline_metrics(events)
    screened = m["average_time_to_screened_minutes"]
    assert screened != "insufficient_timing_data", "Should compute timing for 90-min intervals"
    assert isinstance(screened, (int, float))
    assert screened > 0


def test_pipeline_metrics_seed_data_returns_insufficient_timing(isolated_stores, seeded_persona_a):
    """Seed data is generated in milliseconds — timing must report insufficient."""
    pm = seeded_persona_a.pipeline_metrics
    assert pm is not None
    assert pm["total_transitions"] == seed_script.N_PIPELINE_EVENTS
    # Seed events are written within the same second → "insufficient_timing_data"
    assert pm["average_time_to_screened_minutes"] == "insufficient_timing_data"
    assert pm["average_time_to_shortlist_minutes"] == "insufficient_timing_data"
    assert pm["average_time_to_reject_minutes"] == "insufficient_timing_data"


# ── Full footprint summary integration ───────────────────────────────────────

def test_full_footprint_summary_includes_all_sections(isolated_stores, seeded_persona_a):
    """compute_footprint_summary must return all four expanded sections."""
    s = seeded_persona_a
    assert s.communication_metrics is not None
    assert s.interview_metrics is not None
    assert s.evaluation_metrics is not None
    assert s.pipeline_metrics is not None


def test_full_footprint_summary_to_dict_includes_new_keys(isolated_stores, seeded_persona_a):
    """to_dict() must include the expanded section keys for API serialisation."""
    d = seeded_persona_a.to_dict()
    for key in ("communication_metrics", "interview_metrics",
                "evaluation_metrics", "pipeline_metrics"):
        assert key in d, f"Missing key in to_dict(): {key}"
        assert d[key] is not None


# ── API backward compatibility ────────────────────────────────────────────────

def test_api_backward_compat_existing_fields_still_present(isolated_stores, seeded_persona_a):
    """All Phase B.1 fields must still be present in the returned dict."""
    d = seeded_persona_a.to_dict()
    for key in ("recruiter_id", "sample_size", "metrics", "confidence",
                "evidence_sources", "generated_at", "safe_explanation_tr"):
        assert key in d, f"Phase B.1 key missing from response: {key}"

    m = d["metrics"]
    for mkey in ("total_decisions", "accepted_count", "rejected_count",
                 "shortlist_rate", "rejection_rate",
                 "average_score_accepted", "average_score_rejected",
                 "estimated_shortlist_threshold", "estimated_reject_threshold",
                 "most_common_job_titles", "most_common_reasons", "data_confidence"):
        assert mkey in m, f"Phase B.1 metric key missing: {mkey}"


# ── Protected-attribute safety ────────────────────────────────────────────────

_PROTECTED_TERMS = [
    "kadın", "erkek", "cinsiyet", "gender",
    "yaş", r"\bage\b", "milliyet", "nationality",
    "din", r"\breligion\b", "engelli", "disab",
    "hamile", "pregnan", "siyasi", "political",
    "etnik", "ethnic", "ırk", r"\brace\b", "lgbt",
]

def test_expanded_footprint_contains_no_protected_attribute_language(isolated_stores, seeded_all):
    """None of the new footprint sections must reference protected attributes.

    Uses word-boundary matching to avoid false positives from substrings
    (e.g. "age" inside "average", "race" inside "average_score_accepted").
    """
    import json
    for rid in seed_script.PERSONA_IDS:
        s = footprint_engine.compute_footprint_summary(rid)
        payload = json.dumps(s.to_dict(), ensure_ascii=False).lower()
        for term in _PROTECTED_TERMS:
            # Some terms include \b anchors; others are exact Turkish words
            # (Turkish-aware regex with re.U)
            pattern = term if term.startswith(r"\b") else r"\b" + term + r"\b"
            hit = re.search(pattern, payload, re.U)
            assert not hit, (
                f"Protected-attribute term {term!r} found in footprint payload for {rid}: "
                f"{hit.group()!r}"
            )


# ── UI rendering compatibility ────────────────────────────────────────────────

def test_ui_html_contains_required_section_ids():
    """The hr_agent.html must contain all five expanded footprint sub-section ids."""
    html_path = ROOT / "infra" / "portal" / "hr_agent.html"
    html = html_path.read_text(encoding="utf-8")

    required_ids = [
        "fp-sub-decision",
        "fp-sub-comm",
        "fp-sub-iv",
        "fp-sub-eval",
        "fp-sub-pipe",
        "fp-comm-body",
        "fp-iv-body",
        "fp-eval-body",
        "fp-pipe-body",
    ]
    for eid in required_ids:
        assert f'id="{eid}"' in html, f"Missing element id in hr_agent.html: {eid}"


def test_ui_html_no_forbidden_labels_in_footprint_section():
    """The footprint UI must not hard-code any interpretive label like 'warm', 'aggressive'."""
    html_path = ROOT / "infra" / "portal" / "hr_agent.html"
    # Only check the JS section that renders the footprint panel
    html = html_path.read_text(encoding="utf-8")
    fp_js_start = html.find("_renderFootprint")
    fp_js_end   = html.find("/* ──", fp_js_start + 10) if fp_js_start != -1 else -1
    fp_section  = html[fp_js_start:fp_js_end] if fp_js_start != -1 and fp_js_end != -1 else html

    for forbidden in ("'warm'", '"warm"', "'cold'", '"cold"',
                      "'friendly'", '"aggressive"', "'persona'"):
        assert forbidden not in fp_section, (
            f"Forbidden interpretive label {forbidden!r} found in footprint JS renderer"
        )
