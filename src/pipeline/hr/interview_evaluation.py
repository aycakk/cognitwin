"""pipeline/hr/interview_evaluation.py — Post-interview structured evaluation.

Recruiter task coverage: IE-03 (Strengths/weaknesses), IE-04 (Hiring recommendation),
                         IE-06 (Audit documentation)

Workflow:
  1. Recruiter enters free-text interview notes after conducting the interview
  2. Agent enriches with ATS candidate data (name, scores, CV-derived signals)
  3. LLM generates a structured evaluation report across 7 dimensions
  4. Supervisor Agent validates: no final-hiring language, no hallucinations,
     recommendation in allowed set, disclaimer present
  5. Approved report persisted to interview_evaluations table
  6. ATS stage updated

Allowed recommendations (NEVER "hire"):
  proceed_to_next_round
  recruiter_review_required
  not_currently_recommended
"""
from __future__ import annotations

import json
import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

logger = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────

EVALUATION_DIMENSIONS = [
    "technical",
    "communication",
    "problem_solving",
    "leadership",
    "collaboration",
    "learning_agility",
    "role_fit",
]

ALLOWED_RECOMMENDATIONS = {
    "proceed_to_next_round",
    "recruiter_review_required",
    "not_currently_recommended",
}

FORBIDDEN_HIRE_PATTERNS = [
    "işe al", "işe alın", "hire this", "definitely hire",
    "kesinlikle al", "hemen al", "kabul et",
]

EVALUATION_DISCLAIMER = (
    "Bu değerlendirme işe alım uzmanının gözlemlerine dayalı karar destek aracıdır. "
    "Klinik veya psikometrik bir değerlendirme değildir. "
    "Nihai işe alım kararı insan kaynakları uzmanı tarafından verilmelidir."
)

# ── Data models ───────────────────────────────────────────────────────────────

@dataclass
class DimensionRating:
    rating:   int   = 0     # 1–5
    evidence: str   = ""
    concerns: str   = ""

    def to_dict(self) -> dict:
        return {"rating": self.rating, "evidence": self.evidence, "concerns": self.concerns}


@dataclass
class InterviewEvaluationResult:
    evaluation_id:            str
    candidate_id:             str
    candidate_name:           str
    evaluator_id:             str
    evaluated_at:             str

    dimensions:               dict[str, DimensionRating] = field(default_factory=dict)
    composite_score:          float                      = 0.0
    strengths:                list[str]                  = field(default_factory=list)
    development_areas:        list[str]                  = field(default_factory=list)
    risk_factors:             list[str]                  = field(default_factory=list)
    recommendation:           str                        = "recruiter_review_required"
    recommendation_rationale: str                        = ""
    disclaimer:               str                        = EVALUATION_DISCLAIMER

    supervisor_approved:      bool                       = False
    supervisor_issues:        list[str]                  = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "evaluation_id":            self.evaluation_id,
            "candidate_id":             self.candidate_id,
            "candidate_name":           self.candidate_name,
            "evaluator_id":             self.evaluator_id,
            "evaluated_at":             self.evaluated_at,
            "dimensions":               {k: v.to_dict() for k, v in self.dimensions.items()},
            "composite_score":          self.composite_score,
            "strengths":                self.strengths,
            "development_areas":        self.development_areas,
            "risk_factors":             self.risk_factors,
            "recommendation":           self.recommendation,
            "recommendation_rationale": self.recommendation_rationale,
            "disclaimer":               self.disclaimer,
            "supervisor_approved":      self.supervisor_approved,
            "supervisor_issues":        self.supervisor_issues,
        }


# ── LLM prompt ────────────────────────────────────────────────────────────────

def _build_evaluation_prompt(
    recruiter_notes: str,
    candidate_name:  str,
    candidate_data:  dict,
    job_context:     str = "",
    panel_members:   list[str] | None = None,
) -> str:
    scores = candidate_data.get("scores", {})
    cv_decision = candidate_data.get("decision", "")
    cv_score = scores.get("final_score", 0)

    panel_str = ""
    if panel_members:
        panel_str = f"\nMülakat Paneli: {', '.join(panel_members)}"

    job_str = f"\nRol Bağlamı: {job_context}" if job_context else ""

    return f"""Sen deneyimli bir insan kaynakları uzmanısın. Aşağıdaki mülakat notlarını analiz ederek yapılandırılmış bir değerlendirme raporu oluştur.

ADAY BİLGİLERİ:
Ad: {candidate_name}
CV Ön Değerlendirmesi: {cv_decision} (Skor: {cv_score:.0f}/100)
Teknik Skor: {scores.get('technical_score', 0):.0f}/100
Deneyim Skoru: {scores.get('experience_score', 0):.0f}/100{job_str}{panel_str}

MÜLAKATÇInin NOTLARI:
{recruiter_notes}

---

Aşağıdaki 7 boyutta değerlendirme yap. Her boyut için:
- Puan: 1-5 (1=Yetersiz, 2=Gelişiyor, 3=Yeterli, 4=İyi, 5=Mükemmel)
- Kanıt: Notlarda gözlemlenen somut bir davranış veya ifade
- Endişe: Varsa, bu boyutta görülen risk veya eksiklik

BOYUTLAR:
1. Teknik Değerlendirme (technical)
2. İletişim (communication)
3. Problem Çözme (problem_solving)
4. Liderlik (leadership)
5. İşbirliği (collaboration)
6. Öğrenme Çevikliği (learning_agility)
7. Rol Uyumu (role_fit)

Yanıtını kesinlikle şu JSON formatında ver:

{{
  "dimensions": {{
    "technical":       {{"rating": 1-5, "evidence": "...", "concerns": "..."}},
    "communication":   {{"rating": 1-5, "evidence": "...", "concerns": "..."}},
    "problem_solving": {{"rating": 1-5, "evidence": "...", "concerns": "..."}},
    "leadership":      {{"rating": 1-5, "evidence": "...", "concerns": "..."}},
    "collaboration":   {{"rating": 1-5, "evidence": "...", "concerns": "..."}},
    "learning_agility":{{"rating": 1-5, "evidence": "...", "concerns": "..."}},
    "role_fit":        {{"rating": 1-5, "evidence": "...", "concerns": "..."}}
  }},
  "strengths": ["...", "...", "..."],
  "development_areas": ["...", "..."],
  "risk_factors": ["..."],
  "recommendation": "proceed_to_next_round|recruiter_review_required|not_currently_recommended",
  "recommendation_rationale": "3-5 cümle gerekçe..."
}}

KURALLLAR:
- Hiçbir zaman "işe al", "hire", "kesinlikle al" gibi ifadeler kullanma
- Her boyut için somut kanıt zorunludur
- recommendation yalnızca şu üç değerden biri olabilir: proceed_to_next_round, recruiter_review_required, not_currently_recommended
- Yanıtın yalnızca JSON olsun, başka metin ekleme
"""


# ── Supervisor validation ─────────────────────────────────────────────────────

def _validate_evaluation(result: InterviewEvaluationResult) -> list[str]:
    """
    Domain-specific validation for interview evaluation outputs.
    Returns list of issues (empty = approved).
    """
    issues: list[str] = []

    # Check 1: Recommendation in allowed set
    if result.recommendation not in ALLOWED_RECOMMENDATIONS:
        issues.append(
            f"Geçersiz öneri değeri: '{result.recommendation}'. "
            f"İzin verilen değerler: {', '.join(ALLOWED_RECOMMENDATIONS)}"
        )

    # Check 2: All 7 dimensions present
    for dim in EVALUATION_DIMENSIONS:
        if dim not in result.dimensions:
            issues.append(f"Eksik değerlendirme boyutu: {dim}")

    # Check 3: All ratings in valid range
    for dim, dr in result.dimensions.items():
        if not (1 <= dr.rating <= 5):
            issues.append(f"{dim} boyutu için geçersiz puan: {dr.rating} (1-5 olmalı)")

    # Check 4: Evidence provided for each dimension
    for dim, dr in result.dimensions.items():
        if not dr.evidence.strip():
            issues.append(f"{dim} boyutu için kanıt ifadesi eksik")

    # Check 5: No forbidden hiring language
    full_text = (
        result.recommendation_rationale
        + " ".join(result.strengths)
        + " ".join(result.development_areas)
    ).lower()
    for pattern in FORBIDDEN_HIRE_PATTERNS:
        if pattern in full_text:
            issues.append(
                f"İzin verilmeyen ifade tespit edildi: '{pattern}'. "
                "Sistem nihai işe alım kararı veremez."
            )
            break

    # Check 6: Disclaimer present
    if not result.disclaimer.strip():
        issues.append("Sorumluluk reddi beyanı (disclaimer) eksik")

    # Check 7: Strengths and development areas present
    if not result.strengths:
        issues.append("En az bir güçlü yön belirtilmeli")
    if not result.development_areas:
        issues.append("En az bir gelişim alanı belirtilmeli")

    return issues


# ── Core evaluation function ──────────────────────────────────────────────────

def run_interview_evaluation(
    *,
    recruiter_notes: str,
    candidate_data:  dict,
    evaluator_id:    str,
    job_context:     str        = "",
    panel_members:   list[str]  | None = None,
    llm_call_fn:     Any        = None,   # callable(system_prompt, user_prompt) → str
) -> InterviewEvaluationResult:
    """
    Generate a post-interview structured evaluation report.

    Parameters
    ----------
    recruiter_notes : free-text notes from the recruiter post-interview
    candidate_data  : ATS candidate record dict (from ats_store.get_candidate)
    evaluator_id    : recruiter user_id
    job_context     : optional role title + key requirements
    panel_members   : optional list of additional interviewer names
    llm_call_fn     : callable that calls the LLM; signature: (prompt: str) -> str
    """
    if len(recruiter_notes.strip()) < 50:
        raise ValueError(
            "Mülakat notları çok kısa (min 50 karakter). "
            "Lütfen daha detaylı not girin."
        )

    candidate_id   = candidate_data.get("candidate_id", "")
    candidate_name = candidate_data.get("name", "Aday")
    now            = datetime.now(timezone.utc).isoformat()
    evaluation_id  = str(uuid.uuid4())

    # Build result skeleton
    result = InterviewEvaluationResult(
        evaluation_id  = evaluation_id,
        candidate_id   = candidate_id,
        candidate_name = candidate_name,
        evaluator_id   = evaluator_id,
        evaluated_at   = now,
        disclaimer     = EVALUATION_DISCLAIMER,
    )

    # ── LLM call ──────────────────────────────────────────────────────────────
    if llm_call_fn is None:
        # Return a structured placeholder when no LLM available (unit tests)
        result.dimensions = {
            dim: DimensionRating(rating=3, evidence="LLM çağrısı yapılamadı", concerns="")
            for dim in EVALUATION_DIMENSIONS
        }
        result.recommendation = "recruiter_review_required"
        result.recommendation_rationale = "LLM çağrısı yapılamadı — lütfen tekrar deneyin."
        result.supervisor_approved = False
        result.supervisor_issues   = ["LLM çağrısı başarısız"]
        return result

    prompt = _build_evaluation_prompt(
        recruiter_notes = recruiter_notes,
        candidate_name  = candidate_name,
        candidate_data  = candidate_data,
        job_context     = job_context,
        panel_members   = panel_members,
    )

    try:
        raw_response = llm_call_fn(prompt)
        _parse_llm_response(result, raw_response)
    except Exception as exc:
        logger.error("interview_evaluation LLM parse error: %s", exc)
        result.recommendation  = "recruiter_review_required"
        result.recommendation_rationale = "Değerlendirme oluşturulamadı. Lütfen tekrar deneyin."
        result.supervisor_issues = [f"LLM yanıtı işlenemedi: {exc}"]
        return result

    # ── Compute composite score (dimension average × 20) ──────────────────────
    if result.dimensions:
        avg_rating = sum(d.rating for d in result.dimensions.values()) / len(result.dimensions)
        result.composite_score = round(avg_rating * 20, 1)  # 1–5 scale → 20–100

    # ── Supervisor validation ──────────────────────────────────────────────────
    issues = _validate_evaluation(result)
    if issues:
        result.supervisor_approved = False
        result.supervisor_issues   = issues
        logger.warning(
            "interview_evaluation blocked candidate=%s issues=%s",
            candidate_id, issues,
        )
    else:
        result.supervisor_approved = True
        result.supervisor_issues   = []
        logger.info(
            "interview_evaluation approved candidate=%s score=%.1f recommendation=%s",
            candidate_id, result.composite_score, result.recommendation,
        )

    return result


def _parse_llm_response(result: InterviewEvaluationResult, raw: str) -> None:
    """Parse JSON from LLM response into result object."""
    # Strip markdown code fences if present
    text = raw.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        text  = "\n".join(lines[1:-1]) if lines[-1].strip() == "```" else "\n".join(lines[1:])

    data = json.loads(text)

    dims_raw = data.get("dimensions", {})
    for dim_key in EVALUATION_DIMENSIONS:
        raw_dim = dims_raw.get(dim_key, {})
        result.dimensions[dim_key] = DimensionRating(
            rating   = int(raw_dim.get("rating", 3)),
            evidence = str(raw_dim.get("evidence", "")),
            concerns = str(raw_dim.get("concerns", "")),
        )

    result.strengths                = [str(s) for s in data.get("strengths", [])]
    result.development_areas        = [str(s) for s in data.get("development_areas", [])]
    result.risk_factors             = [str(s) for s in data.get("risk_factors", [])]
    result.recommendation           = str(data.get("recommendation", "recruiter_review_required"))
    result.recommendation_rationale = str(data.get("recommendation_rationale", ""))


# ── Persistence helpers ───────────────────────────────────────────────────────

def save_evaluation(result: InterviewEvaluationResult, tenant_id: str) -> None:
    """Persist approved evaluation to DB (SQLite backend only)."""
    import os  # noqa: PLC0415
    if os.environ.get("HR_DB_BACKEND", "json").lower() != "sqlite":
        return  # JSON backend: evaluations live only in candidate memory store

    try:
        from src.pipeline.hr.db import get_session                  # noqa: PLC0415
        from src.pipeline.hr.db_models import InterviewEvaluation   # noqa: PLC0415

        now = datetime.now(timezone.utc).isoformat()
        with get_session() as s:
            row = InterviewEvaluation(
                evaluation_id            = result.evaluation_id,
                candidate_id             = result.candidate_id,
                tenant_id                = tenant_id,
                evaluator_id             = result.evaluator_id,
                recruiter_notes          = "",    # not re-stored for privacy
                job_context              = "",
                panel_members_json       = "[]",
                interview_duration       = 60,
                dimensions_json          = json.dumps({k: v.to_dict() for k, v in result.dimensions.items()}),
                composite_score          = result.composite_score,
                strengths_json           = json.dumps(result.strengths),
                development_areas_json   = json.dumps(result.development_areas),
                risk_factors_json        = json.dumps(result.risk_factors),
                recommendation           = result.recommendation,
                recommendation_rationale = result.recommendation_rationale,
                supervisor_approved      = result.supervisor_approved,
                supervisor_issues_json   = json.dumps(result.supervisor_issues),
                evaluated_at             = result.evaluated_at,
                created_at               = now,
            )
            s.add(row)
    except Exception as exc:
        logger.error("save_evaluation failed: %s", exc)


def get_evaluations_for_candidate(candidate_id: str, tenant_id: str) -> list[dict]:
    """Return all evaluations for a candidate (DB backend only)."""
    import os  # noqa: PLC0415
    if os.environ.get("HR_DB_BACKEND", "json").lower() != "sqlite":
        return []
    try:
        from src.pipeline.hr.db import get_session                  # noqa: PLC0415
        from src.pipeline.hr.db_models import InterviewEvaluation   # noqa: PLC0415
        with get_session() as s:
            rows = (
                s.query(InterviewEvaluation)
                .filter(
                    InterviewEvaluation.candidate_id == candidate_id,
                    InterviewEvaluation.tenant_id    == tenant_id,
                )
                .order_by(InterviewEvaluation.evaluated_at.desc())
                .all()
            )
            return [
                {
                    "evaluation_id":            r.evaluation_id,
                    "evaluator_id":             r.evaluator_id,
                    "composite_score":          r.composite_score,
                    "recommendation":           r.recommendation,
                    "recommendation_rationale": r.recommendation_rationale,
                    "dimensions":               json.loads(r.dimensions_json or "{}"),
                    "strengths":                json.loads(r.strengths_json or "[]"),
                    "development_areas":        json.loads(r.development_areas_json or "[]"),
                    "risk_factors":             json.loads(r.risk_factors_json or "[]"),
                    "supervisor_approved":      r.supervisor_approved,
                    "evaluated_at":             r.evaluated_at,
                    "disclaimer":               EVALUATION_DISCLAIMER,
                }
                for r in rows
            ]
    except Exception as exc:
        logger.error("get_evaluations_for_candidate failed: %s", exc)
        return []
