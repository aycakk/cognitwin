"""tests/test_hr_phase_c.py — Phase C: Footprint-Informed Personalization.

Tests verify:
  - Footprint-personalization context generation with NO data (graceful
    low-confidence fallback for every section).
  - Footprint-personalization context generation WITH demo data (Phase C
    seed personas) produces personalized, transparency-noted blocks.
  - CV-evaluation prompt injects the mandatory transparency note when
    sufficient data exists.
  - Interview-question prompt adapts emphasis using technical/behavioral
    ratios, safely (guard line + transparency note always present).
  - Outreach/email prompt adapts structure using communication metrics
    (next-steps / schedule / length), safely.
  - Low-confidence footprint does NOT strongly personalize (generic
    fallback only, no behavior-specific numbers).
  - No protected-attribute language is ever injected.
  - Footprint-personalization module performs no automation: it never
    advances ATS stage / decision, and writes no new event stores.
  - Existing HR prompt builders remain backward compatible (no
    footprint_context => identical output to before Phase C).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest

from src.agents.hr_agent import HRAgent
from src.pipeline.hr import audit_logger
from src.pipeline.hr import footprint_engine
from src.pipeline.hr import recruiter_profile_store as profile_store
from src.pipeline.hr.footprint_personalization import (
    FOOTPRINT_LOW_CONFIDENCE_NOTE_TR,
    FOOTPRINT_TRANSPARENCY_NOTE_TR,
    build_personalization_context,
)

import scripts.seed_hr_footprint_demo as seed_script


# ── Fixtures ────────────────────────────────────────────────────────────────

@pytest.fixture
def isolated_stores(tmp_path, monkeypatch):
    monkeypatch.setattr(audit_logger, "_DATA_DIR", tmp_path / "hr_profiles")
    monkeypatch.setattr(profile_store, "_DATA_DIR", tmp_path / "hr_profiles")
    monkeypatch.setenv("HR_AUTH_ENABLED", "false")
    return tmp_path


@pytest.fixture
def seeded_all(isolated_stores):
    seed_script.seed_all(global_seed=42)


@pytest.fixture
def agent():
    return HRAgent()


# ── 1. No-data context generation ────────────────────────────────────────────

def test_footprint_context_with_no_data_falls_back_everywhere(isolated_stores):
    """A brand-new / unseeded recruiter must get the generic low-confidence
    fallback note for ALL three personalized outputs, with low confidence
    flags, and no specific numbers anywhere."""
    ctx = build_personalization_context("brand-new-recruiter")

    assert ctx.cv_evaluation_note == FOOTPRINT_LOW_CONFIDENCE_NOTE_TR
    assert ctx.interview_note == FOOTPRINT_LOW_CONFIDENCE_NOTE_TR
    assert ctx.outreach_note == FOOTPRINT_LOW_CONFIDENCE_NOTE_TR

    assert ctx.decision_confidence == "low"
    assert ctx.interview_confidence == "low"
    assert ctx.communication_confidence == "low"

    # Fallback note must never include digits (no behavior-specific stats).
    for note in (ctx.cv_evaluation_note, ctx.interview_note, ctx.outreach_note):
        assert not re.search(r"\d", note)


# ── 2. Demo-data context generation ─────────────────────────────────────────

def test_footprint_context_with_demo_data_is_personalized(isolated_stores, seeded_all):
    """Seeded demo personas have >=10 samples per section (medium/high
    confidence) so every note must be personalized: not the generic
    fallback, and ending with the mandatory transparency sentence."""
    for rid in seed_script.PERSONA_IDS:
        ctx = build_personalization_context(rid)

        assert ctx.cv_evaluation_note != FOOTPRINT_LOW_CONFIDENCE_NOTE_TR, rid
        assert ctx.interview_note != FOOTPRINT_LOW_CONFIDENCE_NOTE_TR, rid
        assert ctx.outreach_note != FOOTPRINT_LOW_CONFIDENCE_NOTE_TR, rid

        for note in (ctx.cv_evaluation_note, ctx.interview_note, ctx.outreach_note):
            assert note.endswith(FOOTPRINT_TRANSPARENCY_NOTE_TR), (
                f"{rid}: missing mandatory transparency note in: {note!r}"
            )


# ── 3. CV-evaluation prompt includes transparency note ──────────────────────

def test_cv_analysis_prompt_includes_transparency_note(isolated_stores, seeded_all, agent):
    ctx = build_personalization_context("demo-persona-a-technical")

    messages = agent.build_cv_analysis_prompt(
        cv_text="Örnek CV metni",
        profile_summary="Profil özeti",
        budget_block="[BÜTÇE: ok]",
        footprint_context=ctx.cv_evaluation_note,
    )
    user_content = messages[-1]["content"]

    assert "RECRUITER DİJİTAL AYAK İZİ BAĞLAMI" in user_content
    assert FOOTPRINT_TRANSPARENCY_NOTE_TR in user_content
    # avg ATS score numbers from the recruiter's own decision history
    assert "ATS puanı" in user_content


def test_cv_analysis_prompt_backward_compatible_without_footprint(agent):
    """Calling without footprint_context must behave exactly as before
    Phase C — no new section header injected."""
    messages = agent.build_cv_analysis_prompt(
        cv_text="Örnek CV metni",
        profile_summary="Profil özeti",
        budget_block="[BÜTÇE: ok]",
    )
    user_content = messages[-1]["content"]
    assert "RECRUITER DİJİTAL AYAK İZİ BAĞLAMI" not in user_content
    assert "İŞE ALIM UZMANI PROFİLİ" in user_content
    assert "ÖZGEÇMİŞ METNİ" in user_content


# ── 4. Interview-question prompt uses footprint ratios safely ───────────────

def test_interview_prompt_uses_footprint_ratios_safely(isolated_stores, seeded_all, agent):
    for rid in seed_script.PERSONA_IDS:
        ctx = build_personalization_context(rid)
        summary = footprint_engine.compute_footprint_summary(rid)
        im = summary.interview_metrics

        messages = agent.build_interview_prompt(
            candidate_summary="Aday özeti",
            requisition_summary="Pozisyon özeti",
            missing_skills=["Docker"],
            profile_summary="Profil özeti",
            budget_block="[BÜTÇE: ok]",
            footprint_context=ctx.interview_note,
        )
        user_content = messages[-1]["content"]

        assert "RECRUITER DİJİTAL AYAK İZİ BAĞLAMI" in user_content
        assert FOOTPRINT_TRANSPARENCY_NOTE_TR in user_content

        technical_weight = (im["technical_ratio"] or 0.0) + (im["project_based_ratio"] or 0.0)
        behavioral_weight = (im["behavioral_ratio"] or 0.0) + (im["star_ratio"] or 0.0)

        if technical_weight > behavioral_weight:
            assert "teknik ve proje tabanlı" in user_content, rid
        elif behavioral_weight > technical_weight:
            assert "davranışsal ve YILDIZ" in user_content, rid
        else:
            assert "dengeli biçimde korunabilir" in user_content, rid

        # Guard line must always accompany a personalized note.
        assert "Nihai işe alım kararını bu bilgiye dayandırma" in user_content


def test_interview_prompt_backward_compatible_without_footprint(agent):
    messages = agent.build_interview_prompt(
        candidate_summary="Aday özeti",
        requisition_summary="Pozisyon özeti",
        missing_skills=["Docker"],
        profile_summary="Profil özeti",
        budget_block="[BÜTÇE: ok]",
    )
    user_content = messages[-1]["content"]
    assert "RECRUITER DİJİTAL AYAK İZİ BAĞLAMI" not in user_content
    assert "MÜLAKAT SORULARI" in user_content


# ── 5. Outreach prompt uses communication metrics safely ────────────────────

def test_outreach_prompt_uses_communication_metrics_safely(isolated_stores, seeded_all, agent):
    for rid in seed_script.PERSONA_IDS:
        ctx = build_personalization_context(rid)
        summary = footprint_engine.compute_footprint_summary(rid)
        cm = summary.communication_metrics

        messages = agent.build_outreach_prompt(
            candidate_summary="Aday özeti",
            requisition_summary="Pozisyon özeti",
            profile_summary="Profil özeti",
            tone="professional",
            language="tr",
            budget_block="[BÜTÇE: ok]",
            footprint_context=ctx.outreach_note,
        )
        user_content = messages[-1]["content"]

        assert "RECRUITER DİJİTAL AYAK İZİ BAĞLAMI" in user_content
        assert FOOTPRINT_TRANSPARENCY_NOTE_TR in user_content

        if (cm.get("contains_next_steps_rate") or 0.0) >= 0.5:
            assert "sonraki adımlar" in user_content, rid
        if (cm.get("contains_schedule_rate") or 0.0) >= 0.5:
            assert "planlama/randevu bilgisi eklenmelidir" in user_content, rid
        avg_len = cm.get("average_email_length")
        if avg_len is not None and avg_len < 300:
            assert "kısa ve öz tutulmalıdır" in user_content, rid


def test_outreach_prompt_backward_compatible_without_footprint(agent):
    messages = agent.build_outreach_prompt(
        candidate_summary="Aday özeti",
        requisition_summary="Pozisyon özeti",
        profile_summary="Profil özeti",
        tone="professional",
        language="tr",
        budget_block="[BÜTÇE: ok]",
    )
    user_content = messages[-1]["content"]
    assert "RECRUITER DİJİTAL AYAK İZİ BAĞLAMI" not in user_content
    assert "İŞE DAVET MESAJI" in user_content


# ── 6. Low-confidence footprint does not strongly personalize ───────────────

def test_low_confidence_footprint_uses_generic_fallback(isolated_stores, agent):
    """An unseeded recruiter must get the exact generic fallback note in
    every prompt — never a fabricated/personalized statistic."""
    ctx = build_personalization_context("brand-new-recruiter-2")

    assert ctx.cv_evaluation_note == FOOTPRINT_LOW_CONFIDENCE_NOTE_TR
    assert ctx.interview_note == FOOTPRINT_LOW_CONFIDENCE_NOTE_TR
    assert ctx.outreach_note == FOOTPRINT_LOW_CONFIDENCE_NOTE_TR

    messages = agent.build_cv_analysis_prompt(
        cv_text="Örnek CV metni",
        profile_summary="Profil özeti",
        budget_block="[BÜTÇE: ok]",
        footprint_context=ctx.cv_evaluation_note,
    )
    user_content = messages[-1]["content"]
    assert FOOTPRINT_LOW_CONFIDENCE_NOTE_TR in user_content
    # No personalized "ATS puanı" statistic should be injected.
    assert "ATS puanı" not in user_content
    assert FOOTPRINT_TRANSPARENCY_NOTE_TR not in user_content


# ── 7. Protected-attribute safety ────────────────────────────────────────────

_PROTECTED_TERMS = [
    "kadın", "erkek", "cinsiyet", "gender",
    "yaş", r"\bage\b", "milliyet", "nationality",
    "din", r"\breligion\b", "engelli", "disab",
    "hamile", "pregnan", "siyasi", "political",
    "etnik", "ethnic", "ırk", r"\brace\b", "lgbt",
]


def test_footprint_context_contains_no_protected_attribute_language(isolated_stores, seeded_all):
    recruiter_ids = list(seed_script.PERSONA_IDS) + ["brand-new-recruiter-3"]

    for rid in recruiter_ids:
        ctx = build_personalization_context(rid)
        payload = "\n".join(
            [ctx.cv_evaluation_note, ctx.interview_note, ctx.outreach_note]
        ).lower()
        for term in _PROTECTED_TERMS:
            pattern = term if term.startswith(r"\b") else r"\b" + term + r"\b"
            hit = re.search(pattern, payload, re.U)
            assert not hit, (
                f"Protected-attribute term {term!r} found in footprint "
                f"personalization context for {rid}: {hit.group()!r}"
            )


# ── 8. Safety gates (C1 PII / C4 hallucination) ──────────────────────────────

def test_footprint_context_passes_c1_and_c4_gates(isolated_stores, seeded_all, agent):
    recruiter_ids = list(seed_script.PERSONA_IDS) + ["brand-new-recruiter-4"]

    for rid in recruiter_ids:
        ctx = build_personalization_context(rid)
        for note in (ctx.cv_evaluation_note, ctx.interview_note, ctx.outreach_note):
            ok_c1, msg_c1 = agent._gate_c1_pii(note)
            assert ok_c1, f"{rid}: C1 PII gate failed on note: {msg_c1}"

            ok_c4, msg_c4 = agent._gate_c4_hallucination(note)
            assert ok_c4, f"{rid}: C4 hallucination gate failed on note: {msg_c4}"


# ── 9. No auto-decision / auto-advance / auto-hire / auto-reject ────────────

def test_footprint_personalization_is_pure_no_side_effects(isolated_stores, seeded_all):
    """build_personalization_context must be a pure read of existing stores:
    it must not write any new files (no new event stores), and the returned
    object must carry no decision/stage-mutation fields — only text notes
    and confidence labels."""
    import os

    def _snapshot(base: Path) -> set[str]:
        if not base.exists():
            return set()
        return {str(p.relative_to(base)) for p in base.rglob("*") if p.is_file()}

    data_dir = isolated_stores / "hr_profiles"
    before = _snapshot(data_dir)

    for rid in seed_script.PERSONA_IDS:
        build_personalization_context(rid)
    build_personalization_context("brand-new-recruiter-5")

    after = _snapshot(data_dir)
    assert before == after, "build_personalization_context must not write any files"

    # The result dataclass must only expose text notes + confidence labels —
    # no fields that could represent a decision, stage, or action.
    ctx = build_personalization_context("demo-persona-a-technical")
    field_names = set(ctx.__dataclass_fields__.keys())
    forbidden_substrings = ("decision", "stage", "hire", "reject", "advance", "action")
    for field in field_names:
        if field in ("decision_confidence",):  # confidence label, not a decision
            continue
        for bad in forbidden_substrings:
            assert bad not in field, f"Suspicious field name on personalization context: {field}"


def test_hr_runner_safe_footprint_context_helper_never_raises(isolated_stores, seeded_all):
    """_safe_footprint_context must always return a usable context object,
    even for recruiters with no footprint data, and must never raise."""
    from src.pipeline import hr_runner

    for rid in list(seed_script.PERSONA_IDS) + ["brand-new-recruiter-6", ""]:
        ctx = hr_runner._safe_footprint_context(rid)
        assert ctx.cv_evaluation_note
        assert ctx.interview_note
        assert ctx.outreach_note
