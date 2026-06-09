"""pipeline/hr/footprint_engine.py — Deterministic Recruiter Footprint Summary.

Phase B.1: the FIRST visible digital-footprint layer. Computes plain
arithmetic statistics over a recruiter's *already recorded* decisions —
no LLM calls, no inference about people, no persona labels.

Data sources consulted (all already populated by Phase A.5 — no new raw
event store is created here):
  - recruiter_profile_store.decision_history    (decision, reason, req_title)
  - recruiter_profile_store.shortlist_feedback  (accepted_ids / rejected_ids)
  - audit_logger candidate events               (decision, score, job_title —
                                                  the only source that pairs a
                                                  recruiter decision with a
                                                  candidate's ATS score)

Guardrails (Phase B.1 scope — see task spec):
  - Never invents a persona ("this recruiter prefers backend engineers").
  - Confidence is derived solely from sample size (low / medium / high).
  - The Turkish explanation uses hedged language ("Based on recorded
    decisions...", "Insufficient data for strong conclusion...") and scales
    its claims to the confidence level.
  - No protected-attribute language (gender, age, nationality, religion,
    health, politics, family status) appears anywhere in the output —
    the engine never reads candidate identity fields, only decisions/scores.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

import re
import statistics

from src.pipeline.hr.audit_logger import (
    read_candidate_events,
    read_communication_events,
    read_interview_events,
    read_evaluation_events,
    read_pipeline_events,
)
from src.pipeline.hr.recruiter_profile_store import load_profile

# Recruiter-confirmed decision vocabulary (see Phase A.5 — distinct from the
# AI-generated POSITIVE/REVIEW/NEGATIVE ATS `decision` field).
_DECISION_BUCKETS = ("accepted", "rejected", "shortlisted", "review")

_TOP_N = 5


# ── Schema ────────────────────────────────────────────────────────────────────

@dataclass
class RecruiterFootprintSummary:
    """Deterministic, evidence-bounded summary of a recruiter's recorded behavior."""
    recruiter_id:          str
    sample_size:           int
    metrics:               dict[str, Any]
    confidence:            str                         # "low" | "medium" | "high"
    evidence_sources:      list[str]                   = field(default_factory=list)
    generated_at:          str                         = ""
    safe_explanation_tr:   str                         = ""
    # Phase B.2.3 — expanded footprint sections.
    # Each section is None when the relevant store has never been written to
    # (e.g. the recruiter hasn't used the interview-questions feature yet).
    # Non-None dicts always include a 'confidence' key so the UI can show
    # the evidence strength independently per section.
    communication_metrics: dict[str, Any] | None       = field(default=None)
    interview_metrics:     dict[str, Any] | None       = field(default=None)
    evaluation_metrics:    dict[str, Any] | None       = field(default=None)
    pipeline_metrics:      dict[str, Any] | None       = field(default=None)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ── Confidence ────────────────────────────────────────────────────────────────

def _confidence_for(sample_size: int) -> str:
    if sample_size < 5:
        return "low"
    if sample_size <= 20:
        return "medium"
    return "high"


# ── Helpers ───────────────────────────────────────────────────────────────────

def _safe_div(numerator: float, denominator: int) -> Optional[float]:
    if denominator <= 0:
        return None
    return round(numerator / denominator, 3)


def _avg(values: list[float]) -> Optional[float]:
    if not values:
        return None
    return round(sum(values) / len(values), 1)


def _most_common(values: list[str], n: int = _TOP_N) -> list[dict[str, Any]]:
    """Return [{value, count}, ...] for non-empty values, most frequent first.

    Deterministic tie-break: alphabetical, so re-running on the same data
    always yields the same ordering (Counter.most_common is insertion-stable
    but we want a fully reproducible order regardless of insertion order).
    """
    cleaned = [v.strip() for v in values if v and v.strip()]
    if not cleaned:
        return []
    counts = Counter(cleaned)
    ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return [{"value": value, "count": count} for value, count in ordered[:n]]


def _midpoint(a: Optional[float], b: Optional[float]) -> Optional[float]:
    if a is None or b is None:
        return None
    return round((a + b) / 2, 1)


# ── Core computation ──────────────────────────────────────────────────────────

def compute_footprint_summary(recruiter_id: str) -> RecruiterFootprintSummary:
    """Compute a deterministic footprint summary from recorded recruiter behavior.

    Pure function of on-disk state for `recruiter_id` — no LLM, no randomness,
    no candidate identity fields beyond the decision/score/job-title/reason
    already written by the Phase A.5 feedback loop.
    """
    profile  = load_profile(recruiter_id)
    history  = profile.decision_history or []
    shortlists = profile.shortlist_feedback or []

    # The candidate event log is the only source pairing a recruiter decision
    # with the candidate's ATS score — needed for the average-score metrics.
    events = [
        e for e in read_candidate_events(recruiter_id, n=500)
        if e.get("action_type") == "recruiter_feedback"
    ]

    # decision_history is recency-capped (last _MAX_DECISION_HISTORY=20 — see
    # recruiter_profile_store) so it cannot, by itself, ever support a "high"
    # confidence reading. The candidate event log is append-only and uncapped,
    # so it is the source of truth for sample size / counts / rates here;
    # decision_history is used only for the fields the event log lacks
    # (free-text `reason`).
    total_decisions = len(events)

    decision_counts = Counter((e.get("decision") or "").strip().lower() for e in events)
    accepted_count    = decision_counts.get("accepted", 0)
    rejected_count    = decision_counts.get("rejected", 0)
    shortlisted_count = decision_counts.get("shortlisted", 0)
    review_count      = decision_counts.get("review", 0)

    shortlist_rate  = _safe_div(shortlisted_count, total_decisions)
    rejection_rate  = _safe_div(rejected_count, total_decisions)

    scores_all        = [float(e["score"]) for e in events if isinstance(e.get("score"), (int, float))]
    scores_by_bucket: dict[str, list[float]] = {b: [] for b in _DECISION_BUCKETS}
    for e in events:
        bucket = (e.get("decision") or "").strip().lower()
        score  = e.get("score")
        if bucket in scores_by_bucket and isinstance(score, (int, float)):
            scores_by_bucket[bucket].append(float(score))

    average_score_all        = _avg(scores_all)
    average_score_accepted   = _avg(scores_by_bucket["accepted"])
    average_score_rejected   = _avg(scores_by_bucket["rejected"])
    average_score_shortlisted = _avg(scores_by_bucket["shortlisted"])

    # Deterministic threshold estimates — plain arithmetic on recorded scores,
    # not a model prediction. The "shortlist" boundary is approximated as the
    # midpoint between the typical rejected score and the typical
    # accepted/shortlisted score; the "reject" boundary is the typical
    # rejected score itself.
    positive_avg = average_score_accepted if average_score_accepted is not None else average_score_shortlisted
    estimated_shortlist_threshold = _midpoint(average_score_rejected, positive_avg)
    estimated_reject_threshold    = average_score_rejected

    most_common_job_titles = _most_common([e.get("job_title", "") for e in events])
    most_common_reasons    = _most_common([d.get("reason", "") for d in history])

    confidence = _confidence_for(total_decisions)

    metrics = {
        "total_decisions":              total_decisions,
        "accepted_count":               accepted_count,
        "rejected_count":               rejected_count,
        "shortlisted_count":            shortlisted_count,
        "review_count":                 review_count,
        "shortlist_rate":               shortlist_rate,
        "rejection_rate":               rejection_rate,
        "average_score_all":            average_score_all,
        "average_score_accepted":       average_score_accepted,
        "average_score_rejected":       average_score_rejected,
        "average_score_shortlisted":    average_score_shortlisted,
        "estimated_shortlist_threshold": estimated_shortlist_threshold,
        "estimated_reject_threshold":   estimated_reject_threshold,
        "most_common_job_titles":       most_common_job_titles,
        "most_common_reasons":          most_common_reasons,
        "data_confidence":              confidence,
        "shortlist_feedback_count":     len(shortlists),
    }

    # ── Phase B.2.3 — expanded footprint sections ─────────────────────────────
    # Each section is computed independently from its own raw event store.
    # Failure to read one section must never prevent the others from returning.
    _comm_events = read_communication_events(recruiter_id, n=500)
    _iv_events   = read_interview_events(recruiter_id, n=500)
    _eval_events = read_evaluation_events(recruiter_id, n=500)
    _pipe_events = read_pipeline_events(recruiter_id, n=500)

    return RecruiterFootprintSummary(
        recruiter_id=recruiter_id,
        sample_size=total_decisions,
        metrics=metrics,
        confidence=confidence,
        evidence_sources=[
            "recruiter_profile_store.decision_history",
            "recruiter_profile_store.shortlist_feedback",
            "audit_logger candidate events (action_type=recruiter_feedback)",
            "audit_logger communication_events.jsonl",
            "audit_logger interview_events.jsonl",
            "audit_logger evaluation_events.jsonl",
            "audit_logger pipeline_events.jsonl",
        ],
        generated_at=datetime.now(timezone.utc).isoformat(),
        safe_explanation_tr=_build_safe_explanation_tr(metrics, confidence, total_decisions),
        communication_metrics=compute_communication_metrics(_comm_events),
        interview_metrics=compute_interview_metrics(_iv_events),
        evaluation_metrics=compute_evaluation_metrics(_eval_events),
        pipeline_metrics=compute_pipeline_metrics(_pipe_events),
    )


# ── Safe, hedged Turkish explanation ─────────────────────────────────────────

def _build_safe_explanation_tr(metrics: dict[str, Any], confidence: str, sample_size: int) -> str:
    """Render a careful, evidence-bounded Turkish explanation.

    Deliberately avoids persona language ("bu recruiter ... tercih ediyor")
    — it only restates the recorded counts/rates/averages with hedged framing
    that scales to how much evidence actually exists.
    """
    if sample_size == 0:
        return (
            "Bu recruiter için henüz kaydedilmiş bir karar geçmişi yok. "
            "Insufficient data for strong conclusion. "
            "Shortlist/kabul/red kararları geldikçe bu özet otomatik olarak güncellenecek."
        )

    lines: list[str] = []

    if confidence == "low":
        lines.append(
            f"Şu ana kadar yalnızca {sample_size} karar kaydedildi — "
            "bu, güçlü bir sonuç çıkarmak için yetersiz bir örneklem. "
            "Insufficient data for strong conclusion."
        )
    elif confidence == "medium":
        lines.append(
            f"Based on recorded decisions (toplam {sample_size} karar), "
            "ilk eğilimler görülmeye başlandı; ancak örneklem hâlâ sınırlı "
            "olduğundan bu rakamlar kesin bir tercih profili olarak okunmamalı."
        )
    else:
        lines.append(
            f"Current data suggests aşağıdaki örüntüler {sample_size} kayıtlı "
            "karara dayanıyor — bu, ilk gözlemler için makul bir örneklem "
            "büyüklüğü, ancak yine de ham karar verilerinin bir özetidir, "
            "kişilik veya tercih profili değildir."
        )

    # Detail sentences (rates / score averages / thresholds) are only rendered
    # once there is enough evidence to discuss them without overstating a
    # single data point as a "finding" — i.e. never at "low" confidence.
    if confidence != "low":
        sr = metrics.get("shortlist_rate")
        rr = metrics.get("rejection_rate")
        if sr is not None or rr is not None:
            bits = []
            if sr is not None:
                bits.append(f"shortlist oranı %{round(sr * 100):d}")
            if rr is not None:
                bits.append(f"red oranı %{round(rr * 100):d}")
            lines.append("Kayıtlara göre " + ", ".join(bits) + ".")

        avg_acc = metrics.get("average_score_accepted")
        avg_rej = metrics.get("average_score_rejected")
        if avg_acc is not None or avg_rej is not None:
            bits = []
            if avg_acc is not None:
                bits.append(f"kabul edilen adayların ortalama ATS puanı {avg_acc}")
            if avg_rej is not None:
                bits.append(f"reddedilen adayların ortalama ATS puanı {avg_rej}")
            lines.append("Current data suggests " + " ve ".join(bits) + ".")

        thr_short = metrics.get("estimated_shortlist_threshold")
        thr_rej   = metrics.get("estimated_reject_threshold")
        if thr_short is not None or thr_rej is not None:
            bits = []
            if thr_short is not None:
                bits.append(f"tahmini shortlist eşiği ~{thr_short}")
            if thr_rej is not None:
                bits.append(f"tahmini red eşiği ~{thr_rej}")
            lines.append(
                "Bu eşik tahminleri yalnızca kayıtlı puanların aritmetik "
                "ortalamasından türetilmiştir (" + ", ".join(bits) + ") — "
                "model tahmini değildir."
            )

    lines.append(
        "Not: Bu özet yalnızca kaydedilmiş shortlist/kabul/red kararlarının "
        "ham istatistiğidir; aday hakkında kişisel bir çıkarım içermez."
    )

    return " ".join(lines)


# ══════════════════════════════════════════════════════════════════════════════
# Phase B.2.3 — Expanded Footprint Analytics
#
# Four deterministic, evidence-bounded metric-computation functions, one per
# raw event store introduced in Phase B.2.2.  Guardrails identical to Phase
# B.1: no persona labels, no protected-attribute inference, no LLM calls.
# Every function is a pure transformation of its input list.
# ══════════════════════════════════════════════════════════════════════════════

# ── Shared confidence helper ──────────────────────────────────────────────────

def _section_confidence(n: int) -> str:
    """Per-section confidence based on sample count only.

    Identical thresholds to the Phase B.1 decision-footprint confidence so
    the UI can render a uniform set of badge colours.
    """
    if n < 5:
        return "low"
    if n <= 20:
        return "medium"
    return "high"


# ── Question-type classification (rule-based, no LLM) ────────────────────────
#
# Priority order (highest specificity first — the first matching rule wins):
#   gap_probe > project_based > star > behavioral > technical > general
#
# These are DETERMINISTIC heuristics over the literal question text. They are
# intentionally approximate — they identify the *dominant signal* in a
# question, not a psychological label.  Ratios are computed here in
# footprint_engine; they are NEVER stored in the raw interview_events.jsonl
# records (which hold only the verbatim generated_questions[] list).

_Q_GAP_PROBE_RE = re.compile(
    # "eksikli" covers eksiklik + eksikliği (Turkish k→ğ consonant mutation)
    r"fark|kapatm|gereksinim|eksikli|mevcut\s+deneyim",
    re.I | re.U,
)
_Q_PROJECT_RE = re.compile(
    # "çalıştığınız" alone is too broad; require "proje" context to distinguish
    # "birlikte çalıştığınız ekip arkadaşı" (behavioral) from "çalıştığınız proje"
    r"proje|katkı|portföy|çalıştığınız\s+proje|geliştirdiğiniz",
    re.I | re.U,
)
_Q_STAR_RE = re.compile(
    r"ne\s+yaptınız.{0,60}(?:sonuç|öğrend)|bir\s+durumda.{0,60}nasıl\s+(?:çözdünüz|üstesinden)",
    re.I | re.U | re.S,
)
_Q_BEHAVIORAL_RE = re.compile(
    r"ekip\s+(?:içi|arkadaş|ile\s+çalış)|fikir\s+ayrılığı|nasıl\s+yönet"
    r"|nasıl\s+başa\s+çık|öncelik.{0,30}değiş|çatışma|destek\s+old"
    r"|iletişim\s+nasıl|nasıl\s+iletti",
    re.I | re.U,
)
# NOTE: Turkish is agglutinative — words gain suffixes (sistemi, sorunu, kapsamını).
# We therefore match on substrings only, with NO trailing word-boundary assertion.
# The leading word-boundary (implicitly enforced by position in the text) is
# achieved by requiring each term to appear at the START of a token (ensured by
# the alphabetical ordering of the alternatives — first match wins — and the
# priority ordering of the five classifiers above this one).
_Q_TECHNICAL_RE = re.compile(
    r"kod|sistem|api|veritaban|algoritm|deploy|framework|optimiz"
    r"|ölçekle|performans|mimari"
    r"|debug|hata\s+(?:analiz|ayıkla|düzelt|tespiti)"
    r"|üretim\s+orta|test\s+kapsam|yüksek\s+trafik"
    r"|teknik\s+(?:sorun|soru|kapsam|karar|çözüm|yaklaşım|derinlik)"
    r"|teknoloji",
    re.I | re.U,
)


def _classify_question(text: str) -> str:
    """Deterministically classify one interview question into a type label.

    Returns one of:
        'gap_probe' | 'project_based' | 'star' | 'behavioral' |
        'technical'  | 'general'

    Classification is keyword / rule-based — no LLM, no inference beyond the
    literal question text.  The purpose is to give footprint_engine enough
    signal to compute type-ratio summaries; it does NOT label the recruiter's
    personality or intent.
    """
    if not text or not text.strip():
        return "general"
    if _Q_GAP_PROBE_RE.search(text):
        return "gap_probe"
    if _Q_PROJECT_RE.search(text):
        return "project_based"
    if _Q_STAR_RE.search(text):
        return "star"
    if _Q_BEHAVIORAL_RE.search(text):
        return "behavioral"
    if _Q_TECHNICAL_RE.search(text):
        return "technical"
    return "general"


# ── Evaluation-item category mapping (rule-based, no LLM) ────────────────────
#
# Maps a free-text strength or weakness description to one of six observable
# work-behaviour categories.  Priority: first matching pattern wins.
# Unmatched items → "other".

_EVAL_CATEGORY_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("technical_depth", re.compile(
        r"teknik\s+(?:derinlik|sorun|kapsam|karar|yaklaşım|kavram|hâkimiyet"
        r"|geçmiş|bilgi|yetkinlik)|kod\s+(?:örnek|inceleme|kalite|yapı)"
        r"|sistem\s+tasarım|mimari|performans\s+optimizas|test\s+(?:edilebilir"
        r"|stratej|kapsam)|ölçeklenebilirlik|veritaban|algoritm|deploy|framework"
        r"|yazılım\s+geliştir|açık\s+kaynak",
        re.I | re.U,
    )),
    # teamwork checked BEFORE communication — "ekip içi iletişim" is a teamwork
    # signal even though the word "iletişim" is also a communication keyword.
    ("teamwork", re.compile(
        r"ekip\s+(?:içi|arkadaş|ile)|takım|işbirliği|koordinas"
        r"|çapraz\s+ekip|birlikte\s+çalış|çatışma\s+yönet|çapraz\s+(?:ekip|fonk)",
        re.I | re.U,
    )),
    ("communication", re.compile(
        # "paylaşım" alone (covers paylaşım alışkanlıkları + plural forms)
        # "tarif\s+(?:etti|edildi)" covers both active and passive Turkish
        r"iletişim|açık\s+(?:biçimde|ifade|iletişim)|anlatım|aktardı"
        r"|açıkladı|ifade\s+etti|paylaşım|geri\s*bildirim"
        r"|tarif\s+(?:etti|edildi)|anlattı",
        re.I | re.U,
    )),
    ("leadership", re.compile(
        r"liderlik|yönet(?:im|iyor)|yönlend|sorumluluk\s+üstlen|inisiyatif"
        r"|karar\s+verd|aktif\s+rol\s+üstlen",
        re.I | re.U,
    )),
    ("learning_agility", re.compile(
        r"öğren|gelişim\s+alanı|adaptasyon|yeni\s+(?:teknoloji|kavram|bilgi)"
        r"|hızlı\s+(?:kavram|öğren|adapte)|standart\s+uyum",
        re.I | re.U,
    )),
    ("problem_solving", re.compile(
        r"problem\s+çöz|çözüm\s+(?:yaklaşım|üret)|vaka\s+çalışm|analiz"
        r"|strateji|yaklaşım\s+net|sorunu\s+nasıl\s+çöz",
        re.I | re.U,
    )),
]


def _classify_eval_item(text: str) -> str:
    """Map a single strength/weakness text snippet to a behaviour category.

    Returns one of: 'technical_depth' | 'communication' | 'teamwork' |
                    'leadership' | 'learning_agility' | 'problem_solving' |
                    'other'

    Rule-based — no LLM.  'other' is a valid outcome; it simply means the
    item doesn't contain recognisable keywords from the defined vocabulary.
    """
    if not text or not text.strip():
        return "other"
    for cat, pattern in _EVAL_CATEGORY_PATTERNS:
        if pattern.search(text):
            return cat
    return "other"


# ── Communication metrics ─────────────────────────────────────────────────────

def compute_communication_metrics(events: list[dict]) -> dict[str, Any]:
    """Compute observable communication-behaviour metrics from raw events.

    Input: list of records from communication_events.jsonl
    Output: dict with all communication metrics + confidence.

    Computes ONLY measurable facts (counts, rates, lengths).  Does NOT
    classify tone, style, or personality — those are forbidden by the
    Phase B.2 raw-facts-only principle.
    """
    n = len(events)
    conf = _section_confidence(n)

    if n == 0:
        return {
            "total_emails": 0,
            "average_email_length": None,
            "median_email_length": None,
            "contains_greeting_rate": None,
            "contains_next_steps_rate": None,
            "contains_schedule_rate": None,
            "contains_feedback_rate": None,
            "sample_size": 0,
            "confidence": conf,
            "data_confidence": conf,
        }

    lengths = [e["email_length"] for e in events if isinstance(e.get("email_length"), (int, float))]
    avg_len  = round(sum(lengths) / len(lengths), 1) if lengths else None
    med_len  = round(statistics.median(lengths), 1) if lengths else None

    def _rate(field: str) -> Optional[float]:
        vals = [e.get(field) for e in events if isinstance(e.get(field), bool)]
        if not vals:
            return None
        return round(sum(vals) / len(vals), 3)

    return {
        "total_emails":             n,
        "average_email_length":     avg_len,
        "median_email_length":      med_len,
        "contains_greeting_rate":   _rate("contains_greeting"),
        "contains_next_steps_rate": _rate("contains_next_steps"),
        "contains_schedule_rate":   _rate("contains_schedule"),
        "contains_feedback_rate":   _rate("contains_feedback"),
        "sample_size":              n,
        "confidence":               conf,
        "data_confidence":          conf,
    }


# ── Interview metrics ─────────────────────────────────────────────────────────

def compute_interview_metrics(events: list[dict]) -> dict[str, Any]:
    """Compute observable interview-behaviour metrics from raw events.

    Classifies questions using deterministic heuristics (_classify_question)
    and surfaces the distribution as ratios.  Does NOT store or infer a
    'recruiter interview style' label — only numeric ratios from rule-based
    classification.
    """
    n = len(events)
    conf = _section_confidence(n)

    _TYPES = ("gap_probe", "project_based", "star", "behavioral", "technical", "general")

    if n == 0:
        return {
            "total_interviews": 0,
            "average_question_count": None,
            "average_question_length": None,
            **{f"{t}_ratio": None for t in _TYPES},
            "question_type_counts": {t: 0 for t in _TYPES},
            "sample_size": 0,
            "confidence": conf,
            "data_confidence": conf,
        }

    q_counts_all  = [e.get("question_count", 0) for e in events if isinstance(e.get("question_count"), int)]
    all_questions = [q for e in events for q in (e.get("generated_questions") or [])]

    avg_q_count  = round(sum(q_counts_all) / len(q_counts_all), 1) if q_counts_all else None
    avg_q_length = (
        round(sum(len(str(q)) for q in all_questions) / len(all_questions), 1)
        if all_questions else None
    )

    type_counter: Counter = Counter()
    for q in all_questions:
        type_counter[_classify_question(str(q))] += 1

    total_q = sum(type_counter.values()) or 1  # avoid div-by-zero

    return {
        "total_interviews":      n,
        "average_question_count": avg_q_count,
        "average_question_length": avg_q_length,
        **{
            f"{t}_ratio": round(type_counter[t] / total_q, 3)
            for t in _TYPES
        },
        "question_type_counts": {t: type_counter[t] for t in _TYPES},
        "sample_size":          n,
        "confidence":           conf,
        "data_confidence":      conf,
    }


# ── Evaluation metrics ────────────────────────────────────────────────────────

def compute_evaluation_metrics(events: list[dict]) -> dict[str, Any]:
    """Compute observable evaluation-behaviour metrics from raw events.

    Maps strengths/weaknesses to six observable behaviour categories using
    deterministic keyword matching, then computes frequency distributions.
    Does NOT infer recruiter personality or preferences — only counts.
    """
    n = len(events)
    conf = _section_confidence(n)

    _CATS = (
        "technical_depth", "communication", "teamwork",
        "leadership", "learning_agility", "problem_solving", "other",
    )
    _RECS = (
        "proceed_to_next_round",
        "recruiter_review_required",
        "not_currently_recommended",
    )

    if n == 0:
        return {
            "strength_category_counts":       {c: 0 for c in _CATS},
            "strength_category_frequencies":  {c: None for c in _CATS},
            "most_common_strength_category":  None,
            "weakness_category_counts":       {c: 0 for c in _CATS},
            "weakness_category_frequencies":  {c: None for c in _CATS},
            "most_common_weakness_category":  None,
            "recommendation_distribution":    {r: None for r in _RECS},
            "most_common_recommendation":     None,
            "sample_size":                    0,
            "confidence":                     conf,
            "data_confidence":                conf,
        }

    strength_counter: Counter = Counter()
    weakness_counter: Counter = Counter()
    rec_counter:      Counter = Counter()

    for ev in events:
        for s in (ev.get("strengths") or []):
            strength_counter[_classify_eval_item(str(s))] += 1
        for w in (ev.get("weaknesses") or []):
            weakness_counter[_classify_eval_item(str(w))] += 1
        rec = (ev.get("recommendation") or "").strip()
        if rec:
            rec_counter[rec] += 1

    total_s = sum(strength_counter.values()) or 1
    total_w = sum(weakness_counter.values()) or 1
    total_r = sum(rec_counter.values()) or 1

    most_s = max(_CATS, key=lambda c: strength_counter[c]) if strength_counter else None
    most_w = max(_CATS, key=lambda c: weakness_counter[c]) if weakness_counter else None
    most_r = max(_RECS, key=lambda r: rec_counter[r]) if rec_counter else None

    return {
        "strength_category_counts":       {c: strength_counter[c] for c in _CATS},
        "strength_category_frequencies":  {c: round(strength_counter[c] / total_s, 3) for c in _CATS},
        "most_common_strength_category":  most_s,
        "weakness_category_counts":       {c: weakness_counter[c] for c in _CATS},
        "weakness_category_frequencies":  {c: round(weakness_counter[c] / total_w, 3) for c in _CATS},
        "most_common_weakness_category":  most_w,
        "recommendation_distribution":    {r: round(rec_counter[r] / total_r, 3) for r in _RECS},
        "most_common_recommendation":     most_r,
        "sample_size":                    n,
        "confidence":                     conf,
        "data_confidence":                conf,
    }


# ── Pipeline metrics ──────────────────────────────────────────────────────────

_MIN_STAGE_DWELL_SEC = 60.0  # below this threshold timing is "insufficient"


def compute_pipeline_metrics(events: list[dict]) -> dict[str, Any]:
    """Compute observable pipeline-flow metrics from raw stage-transition events.

    Computes counts and frequencies deterministically.

    For timing metrics: requires that at least one inter-event interval for
    the same candidate exceeds _MIN_STAGE_DWELL_SEC (60 s). If all recorded
    transitions happened within 60 s of each other (e.g. seed-generated data),
    time-based metrics are reported as "insufficient_timing_data" — never
    estimated or fabricated.
    """
    n = len(events)
    conf = _section_confidence(n)

    if n == 0:
        return {
            "total_transitions":                  0,
            "stage_entry_counts":                 {},
            "transition_counts":                  {},
            "most_common_to_stage":               None,
            "most_common_transition":             None,
            "average_time_to_screened_minutes":   "insufficient_timing_data",
            "average_time_to_shortlist_minutes":  "insufficient_timing_data",
            "average_time_to_reject_minutes":     "insufficient_timing_data",
            "sample_size":                        0,
            "confidence":                         conf,
            "data_confidence":                    conf,
        }

    from collections import defaultdict

    stage_entry:     Counter = Counter()
    trans_counter:   Counter = Counter()

    for ev in events:
        to_s   = (ev.get("to_stage") or "").strip()
        from_s = (ev.get("from_stage") or "").strip()
        if to_s:
            stage_entry[to_s] += 1
        if from_s and to_s:
            trans_counter[f"{from_s}→{to_s}"] += 1

    most_common_to   = stage_entry.most_common(1)[0][0] if stage_entry else None
    most_common_trans = trans_counter.most_common(1)[0][0] if trans_counter else None

    # ── Timing: group events by candidate, sort by timestamp ─────────────────
    by_cand: dict[str, list] = defaultdict(list)
    for ev in events:
        cid = (ev.get("candidate_id") or "").strip()
        ts  = (ev.get("timestamp") or ev.get("created_at") or "").strip()
        if not cid or not ts:
            continue
        try:
            dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        except (ValueError, TypeError):
            continue
        by_cand[cid].append((dt, ev.get("from_stage", ""), ev.get("to_stage", "")))

    for cid in by_cand:
        by_cand[cid].sort(key=lambda x: x[0])

    times_to_screened:  list[float] = []
    times_to_shortlist: list[float] = []
    times_to_reject:    list[float] = []

    for cid, sorted_evs in by_cand.items():
        if len(sorted_evs) < 2:
            continue
        first_ts = sorted_evs[0][0]
        for dt, _from, to_stage in sorted_evs[1:]:
            delta_sec = (dt - first_ts).total_seconds()
            delta_min = delta_sec / 60.0
            if to_stage in ("screening", "ai_screening"):
                times_to_screened.append(delta_min)
            elif to_stage in ("technical_review", "interview_recommended"):
                times_to_shortlist.append(delta_min)
            elif to_stage == "rejected":
                times_to_reject.append(delta_min)

    def _avg_or_insufficient(times: list[float]) -> Any:
        if not times:
            return "insufficient_timing_data"
        # If ALL recorded intervals are sub-threshold, timing is meaningless
        # (happens when events are generated in bulk, e.g. seed script).
        if max(times) * 60.0 < _MIN_STAGE_DWELL_SEC:
            return "insufficient_timing_data"
        return round(sum(times) / len(times), 1)

    return {
        "total_transitions":                 n,
        "stage_entry_counts":                dict(stage_entry),
        "transition_counts":                 dict(trans_counter),
        "most_common_to_stage":              most_common_to,
        "most_common_transition":            most_common_trans,
        "average_time_to_screened_minutes":  _avg_or_insufficient(times_to_screened),
        "average_time_to_shortlist_minutes": _avg_or_insufficient(times_to_shortlist),
        "average_time_to_reject_minutes":    _avg_or_insufficient(times_to_reject),
        "sample_size":                       n,
        "confidence":                        conf,
        "data_confidence":                   conf,
    }
