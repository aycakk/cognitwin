"""pipeline/hr/footprint_personalization.py — Phase C: Footprint-Informed Personalization.

Converts the deterministic Phase B.1 / B.2.3 footprint summary
(`compute_footprint_summary`) into short, factual, Turkish prompt-context
blocks that HR agent prompt builders may OPTIONALLY accept and inject.

Scope (binding — see Phase C task spec):
  - This module ONLY produces *text* that nudges wording/emphasis in LLM
    prompts. It NEVER decides, advances, hires, or rejects anything.
  - It NEVER reads or infers protected attributes (gender, age, nationality,
    religion, ethnicity, health, family status, political views).
  - It NEVER scrapes external/social data — it only restates numbers already
    computed by footprint_engine from the recruiter's own recorded actions.
  - Every personalized block ends with the mandatory transparency sentence
    (FOOTPRINT_TRANSPARENCY_NOTE_TR), verbatim.
  - When the underlying footprint section has "low" confidence (or
    sample_size < 5, or the section has never been populated), personalization
    is NOT applied — the generic FOOTPRINT_LOW_CONFIDENCE_NOTE_TR is returned
    instead, with no behavior-specific numbers.

This module performs no I/O of its own beyond calling
`compute_footprint_summary` (which itself only reads existing JSONL/JSON
stores — no new event store is created here).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from src.pipeline.hr.footprint_engine import compute_footprint_summary

# ── Mandatory strings (verbatim — see Phase C task spec) ─────────────────────

FOOTPRINT_TRANSPARENCY_NOTE_TR = (
    "Bu kişiselleştirme, recruiter'ın sistem içindeki geçmiş davranış "
    "metriklerine göre yapılmıştır."
)

FOOTPRINT_LOW_CONFIDENCE_NOTE_TR = (
    "Bu recruiter için yeterli geçmiş davranış verisi olmadığından çıktı "
    "genel işe alım ilkelerine göre hazırlanmıştır."
)

# Appended to every non-fallback context block — explicit guardrail repeated
# in-context so the LLM never treats these notes as a decision rule.
_GUARD_LINE_TR = (
    "Bu bilgiyi yalnızca ifade tarzını ve vurguyu uyarlamak için kullan. "
    "Nihai işe alım kararını bu bilgiye dayandırma; karar yine adayın "
    "kendi nitelikleri üzerinden verilmelidir."
)

_HEADER_TR = "Recruiter dijital ayak izi bağlamı (kayıtlı davranış istatistikleri):"

_MIN_SAMPLE = 5  # mirrors footprint_engine._section_confidence low/medium boundary


# ── Result container ─────────────────────────────────────────────────────────

@dataclass
class FootprintPersonalizationContext:
    """Three independent, ready-to-inject context blocks (one per output type).

    Each `*_note` field is always a non-empty string — either a personalized
    block ending with FOOTPRINT_TRANSPARENCY_NOTE_TR, or the verbatim
    FOOTPRINT_LOW_CONFIDENCE_NOTE_TR fallback.
    """
    cv_evaluation_note:        str
    interview_note:            str
    outreach_note:             str
    decision_confidence:       str
    interview_confidence:      str
    communication_confidence:  str


# ── Helpers ───────────────────────────────────────────────────────────────────

def _insufficient(confidence: Optional[str], sample_size: Optional[int]) -> bool:
    if confidence is None or confidence == "low":
        return True
    if sample_size is None or sample_size < _MIN_SAMPLE:
        return True
    return False


# ── A) CV evaluation context ─────────────────────────────────────────────────

def _build_cv_evaluation_note(metrics: dict[str, Any], confidence: str, sample_size: int) -> str:
    """Build the footprint context block for CV / candidate-match evaluation.

    Uses ONLY the Phase B.1 decision-footprint metrics (average ATS scores of
    accepted/rejected candidates, estimated shortlist threshold) — all plain
    arithmetic over the recruiter's own past decisions. No persona language.
    """
    if _insufficient(confidence, sample_size):
        return FOOTPRINT_LOW_CONFIDENCE_NOTE_TR

    lines: list[str] = [_HEADER_TR]

    avg_acc = metrics.get("average_score_accepted")
    avg_rej = metrics.get("average_score_rejected")
    threshold = metrics.get("estimated_shortlist_threshold")

    if avg_acc is not None:
        lines.append(
            f"- Kayıtlı kararlarda kabul edilen adayların ortalama ATS puanı {avg_acc} olmuştur."
        )
    if avg_rej is not None:
        lines.append(
            f"- Kayıtlı kararlarda reddedilen adayların ortalama ATS puanı {avg_rej} olmuştur."
        )
    if threshold is not None:
        lines.append(
            f"- Kayıtlara göre öngörülen kısa liste eşiği yaklaşık {threshold} puan civarındadır."
        )

    if len(lines) == 1:
        # Confidence wasn't "low" but no numeric fields were available
        # (e.g. no accepted/rejected scores recorded yet) — do not personalize.
        return FOOTPRINT_LOW_CONFIDENCE_NOTE_TR

    lines.append(
        "- Bu nedenle değerlendirmede teknik puan/uyum gerekçesi biraz daha "
        "ayrıntılı vurgulanabilir."
    )
    lines.append(_GUARD_LINE_TR)
    lines.append(FOOTPRINT_TRANSPARENCY_NOTE_TR)
    return "\n".join(lines)


# ── B) Interview-question context ────────────────────────────────────────────

def _build_interview_note(interview_metrics: Optional[dict[str, Any]]) -> str:
    """Build the footprint context block for interview-question generation.

    Uses ONLY the Phase B.2.3 interview-footprint question-type ratios
    (technical / behavioral / project-based / star / gap-probe / general),
    which are computed deterministically (rule-based, no LLM) from the
    recruiter's own previously generated question sets.
    """
    if not interview_metrics:
        return FOOTPRINT_LOW_CONFIDENCE_NOTE_TR

    confidence  = interview_metrics.get("confidence")
    sample_size = interview_metrics.get("sample_size")
    if _insufficient(confidence, sample_size):
        return FOOTPRINT_LOW_CONFIDENCE_NOTE_TR

    technical  = interview_metrics.get("technical_ratio") or 0.0
    behavioral = interview_metrics.get("behavioral_ratio") or 0.0
    project    = interview_metrics.get("project_based_ratio") or 0.0
    star       = interview_metrics.get("star_ratio") or 0.0

    lines: list[str] = [_HEADER_TR]
    lines.append(
        f"- Kayıtlı mülakat sorularının yaklaşık %{round(technical * 100)}'i teknik, "
        f"%{round(behavioral * 100)}'i davranışsal ağırlıklıdır."
    )

    technical_weight  = technical + project
    behavioral_weight = behavioral + star

    if technical_weight > behavioral_weight:
        lines.append(
            "- Bu nedenle bu pakette teknik ve proje tabanlı sorulara biraz "
            "daha fazla yer verilebilir."
        )
    elif behavioral_weight > technical_weight:
        lines.append(
            "- Bu nedenle bu pakette davranışsal ve YILDIZ (Durum-Görev-Eylem-Sonuç) "
            "sorularına biraz daha fazla yer verilebilir."
        )
    else:
        lines.append(
            "- Teknik ve davranışsal soru ağırlığı dengeli biçimde korunabilir."
        )

    lines.append(_GUARD_LINE_TR)
    lines.append(FOOTPRINT_TRANSPARENCY_NOTE_TR)
    return "\n".join(lines)


# ── C) Outreach / email-draft context ────────────────────────────────────────

def _build_outreach_note(communication_metrics: Optional[dict[str, Any]]) -> str:
    """Build the footprint context block for outreach / email drafting.

    Uses ONLY the Phase B.2.3 communication-footprint raw-fact rates
    (next-step mention rate, schedule/logistics mention rate, average email
    length) — never tone/personality labels (those are explicitly NOT stored).
    """
    if not communication_metrics:
        return FOOTPRINT_LOW_CONFIDENCE_NOTE_TR

    confidence  = communication_metrics.get("confidence")
    sample_size = communication_metrics.get("sample_size")
    if _insufficient(confidence, sample_size):
        return FOOTPRINT_LOW_CONFIDENCE_NOTE_TR

    next_steps = communication_metrics.get("contains_next_steps_rate") or 0.0
    schedule   = communication_metrics.get("contains_schedule_rate") or 0.0
    avg_len    = communication_metrics.get("average_email_length")

    lines: list[str] = [_HEADER_TR]
    lines.append(
        f"- Kayıtlı işe alım e-postalarının %{round(next_steps * 100)}'inde "
        "sonraki adım bilgisi yer almaktadır."
    )
    lines.append(
        f"- Kayıtlı işe alım e-postalarının %{round(schedule * 100)}'inde "
        "planlama/randevu bilgisi yer almaktadır."
    )
    if avg_len is not None:
        lines.append(f"- Kayıtlı e-postaların ortalama uzunluğu {avg_len} karakterdir.")

    if next_steps >= 0.5:
        lines.append("- Bu nedenle mesaja net bir 'sonraki adımlar' bölümü eklenmelidir.")
    if schedule >= 0.5:
        lines.append("- Bu nedenle mesaja planlama/randevu bilgisi eklenmelidir.")
    if avg_len is not None and avg_len < 300:
        lines.append("- Mesaj kısa ve öz tutulmalıdır.")

    lines.append(_GUARD_LINE_TR)
    lines.append(FOOTPRINT_TRANSPARENCY_NOTE_TR)
    return "\n".join(lines)


# ── Public entry point ───────────────────────────────────────────────────────

def build_personalization_context(recruiter_id: str) -> FootprintPersonalizationContext:
    """Compute all three footprint-personalization context blocks for a recruiter.

    Pure function of on-disk state (via compute_footprint_summary) — no LLM,
    no randomness, no new stores. Safe to call on every operational request;
    each underlying read is a small JSONL tail read.
    """
    summary = compute_footprint_summary(recruiter_id)

    cv_note = _build_cv_evaluation_note(
        summary.metrics, summary.confidence, summary.sample_size
    )
    interview_note = _build_interview_note(summary.interview_metrics)
    outreach_note = _build_outreach_note(summary.communication_metrics)

    return FootprintPersonalizationContext(
        cv_evaluation_note=cv_note,
        interview_note=interview_note,
        outreach_note=outreach_note,
        decision_confidence=summary.confidence,
        interview_confidence=(summary.interview_metrics or {}).get("confidence", "low"),
        communication_confidence=(summary.communication_metrics or {}).get("confidence", "low"),
    )
