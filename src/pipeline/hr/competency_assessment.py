"""pipeline/hr/competency_assessment.py — Evidence-based competency profiling.

Recruiter task coverage: PP-01 through PP-05

NOT a personality assessment. NOT a clinical instrument.
Every output carries a mandatory disclaimer.

Seven dimensions: communication, leadership, ownership, collaboration,
learning_agility, problem_solving, adaptability.
Each rated: Low / Medium / High with mandatory evidence statement.
"""
from __future__ import annotations

import json
import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

logger = logging.getLogger(__name__)

COMPETENCY_DISCLAIMER = (
    "Bu yetkinlik profili, mevcut bilgilerden çıkarılan gözlemlere dayalı "
    "bir karar destek aracıdır. Klinik veya psikometrik bir değerlendirme değildir. "
    "Nihai değerlendirme insan kaynakları uzmanı tarafından yapılmalıdır."
)

DIMENSIONS = [
    "communication",
    "leadership",
    "ownership",
    "collaboration",
    "learning_agility",
    "problem_solving",
    "adaptability",
]

DIMENSION_LABELS = {
    "communication":   "İletişim",
    "leadership":      "Liderlik",
    "ownership":       "Sahiplenme",
    "collaboration":   "İşbirliği",
    "learning_agility":"Öğrenme Çevikliği",
    "problem_solving": "Problem Çözme",
    "adaptability":    "Uyum Yeteneği",
}

FORBIDDEN_PERSONALITY_TERMS = [
    "introvert", "extrovert", "introversion", "extroversion",
    "kişilik tipi", "personality type", "MBTI", "INTJ", "ENFP",
    "is a natural leader", "doğuştan lider",
]

# ── Data models ───────────────────────────────────────────────────────────────

@dataclass
class CompetencyDimension:
    level:    str  = "Medium"   # Low | Medium | High
    evidence: str  = ""
    gaps:     str  = ""

    def to_dict(self) -> dict:
        return {"level": self.level, "evidence": self.evidence, "gaps": self.gaps}


@dataclass
class CompetencyProfile:
    assessment_id:      str
    candidate_id:       str
    candidate_name:     str
    assessor_id:        str
    data_source:        str                           # cv_only | cv_plus_notes | notes_only
    assessed_at:        str
    job_context:        str                           = ""
    dimensions:         dict[str, CompetencyDimension] = field(default_factory=dict)
    summary:            str                           = ""
    probe_areas:        list[str]                     = field(default_factory=list)
    disclaimer:         str                           = COMPETENCY_DISCLAIMER

    supervisor_approved: bool      = False
    supervisor_issues:   list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "assessment_id":     self.assessment_id,
            "candidate_id":      self.candidate_id,
            "candidate_name":    self.candidate_name,
            "assessor_id":       self.assessor_id,
            "data_source":       self.data_source,
            "assessed_at":       self.assessed_at,
            "job_context":       self.job_context,
            "dimensions":        {k: v.to_dict() for k, v in self.dimensions.items()},
            "dimension_labels":  DIMENSION_LABELS,
            "summary":           self.summary,
            "probe_areas":       self.probe_areas,
            "disclaimer":        self.disclaimer,
            "supervisor_approved": self.supervisor_approved,
            "supervisor_issues": self.supervisor_issues,
        }


# ── LLM prompt ────────────────────────────────────────────────────────────────

def _build_prompt(
    candidate_name:  str,
    cv_text:         str,
    interview_notes: str,
    job_context:     str,
    data_source:     str,
) -> str:
    sources = []
    if cv_text.strip():      sources.append(f"CV METNİ:\n{cv_text[:3000]}")
    if interview_notes.strip(): sources.append(f"MÜLAKATÇı NOTLARI:\n{interview_notes[:2000]}")

    source_text = "\n\n".join(sources) or "Veri yok"
    job_str = f"\nROL: {job_context}" if job_context else ""

    return f"""Sen deneyimli bir insan kaynakları uzmanısın. Aşağıdaki bilgileri kullanarak kanıta dayalı yetkinlik profili oluştur.

ADAY: {candidate_name}{job_str}
VERİ KAYNAĞI: {data_source}

{source_text}

---

Yedi yetkinlik boyutunu değerlendir. Her boyut için:
- Düzey: Low (Düşük) | Medium (Orta) | High (Yüksek)
- Kanıt: CV veya mülakat notlarında gözlemlenen somut davranış veya ifade
- Eksik: Bu boyuttaki boşluk veya gelişim alanı (yoksa "Belirgin eksik yok")

ÖNEMLI KURALLAR:
- Kişilik tipi etiketi (MBTI, Big Five tipi) KULLANMA
- "introvert/extrovert" gibi ifadeler KULLANMA
- "Doğuştan lider" gibi özellik yükleme ifadeleri KULLANMA
- Yalnızca gözlemlenen kanıta dayalı ifadeler kullan
- Kanıt yoksa "Mevcut veriden çıkarılamadı" yaz, düzeyi Medium olarak ver

Yanıtını şu JSON formatında ver:
{{
  "dimensions": {{
    "communication":    {{"level": "Low|Medium|High", "evidence": "...", "gaps": "..."}},
    "leadership":       {{"level": "...", "evidence": "...", "gaps": "..."}},
    "ownership":        {{"level": "...", "evidence": "...", "gaps": "..."}},
    "collaboration":    {{"level": "...", "evidence": "...", "gaps": "..."}},
    "learning_agility": {{"level": "...", "evidence": "...", "gaps": "..."}},
    "problem_solving":  {{"level": "...", "evidence": "...", "gaps": "..."}},
    "adaptability":     {{"level": "...", "evidence": "...", "gaps": "..."}}
  }},
  "summary": "2-3 cümle genel profil özeti...",
  "probe_areas": ["mülakatta araştırılması önerilen konu 1", "konu 2"]
}}
"""


# ── Supervisor validation ─────────────────────────────────────────────────────

def _validate_competency(profile: CompetencyProfile) -> list[str]:
    issues: list[str] = []

    # All 7 dimensions present
    for dim in DIMENSIONS:
        if dim not in profile.dimensions:
            issues.append(f"Eksik yetkinlik boyutu: {DIMENSION_LABELS.get(dim, dim)}")

    # Evidence present for each
    for dim, d in profile.dimensions.items():
        if not d.evidence.strip():
            issues.append(
                f"{DIMENSION_LABELS.get(dim, dim)} boyutu için kanıt ifadesi eksik"
            )

    # No personality type labels
    full_text = (
        profile.summary
        + " ".join(d.evidence + " " + d.gaps for d in profile.dimensions.values())
    ).lower()
    for term in FORBIDDEN_PERSONALITY_TERMS:
        if term.lower() in full_text:
            issues.append(
                f"İzin verilmeyen kişilik etiketi tespit edildi: '{term}'. "
                "Yalnızca kanıta dayalı ifadeler kullanılabilir."
            )
            break

    # Disclaimer present
    if not profile.disclaimer.strip():
        issues.append("Sorumluluk reddi beyanı eksik")

    return issues


# ── Core function ─────────────────────────────────────────────────────────────

def run_competency_assessment(
    *,
    candidate_data:  dict,
    assessor_id:     str,
    cv_text:         str       = "",
    interview_notes: str       = "",
    job_context:     str       = "",
    llm_call_fn:     Any       = None,
) -> CompetencyProfile:
    """
    Generate an evidence-based competency profile.

    Parameters
    ----------
    candidate_data   : ATS candidate record
    assessor_id      : recruiter user_id
    cv_text          : raw CV text (optional, enriches assessment)
    interview_notes  : post-interview notes (optional)
    job_context      : role title + key competencies
    llm_call_fn      : callable(prompt: str) -> str
    """
    candidate_id   = candidate_data.get("candidate_id", "")
    candidate_name = candidate_data.get("name", "Aday")
    now            = datetime.now(timezone.utc).isoformat()

    # Determine data source label
    has_cv    = bool(cv_text.strip())
    has_notes = bool(interview_notes.strip())
    if has_cv and has_notes:
        data_source = "cv_plus_notes"
        source_label = "CV ve mülakat notları"
    elif has_cv:
        data_source = "cv_only"
        source_label = "Yalnızca CV"
    elif has_notes:
        data_source = "notes_only"
        source_label = "Yalnızca mülakat notları"
    else:
        data_source  = "no_data"
        source_label = "Veri yok"

    profile = CompetencyProfile(
        assessment_id = str(uuid.uuid4()),
        candidate_id  = candidate_id,
        candidate_name= candidate_name,
        assessor_id   = assessor_id,
        data_source   = data_source,
        assessed_at   = now,
        job_context   = job_context,
        disclaimer    = COMPETENCY_DISCLAIMER,
    )

    if data_source == "no_data" or llm_call_fn is None:
        for dim in DIMENSIONS:
            profile.dimensions[dim] = CompetencyDimension(
                level    = "Medium",
                evidence = "Mevcut veriden çıkarılamadı",
                gaps     = "",
            )
        profile.summary = (
            f"Yetkinlik profili {source_label} kaynağıyla oluşturulmuştur. "
            "Güvenilir bir değerlendirme için daha fazla veri gereklidir."
        )
        profile.supervisor_approved = False
        profile.supervisor_issues   = ["Yeterli veri yok"]
        return profile

    prompt = _build_prompt(
        candidate_name  = candidate_name,
        cv_text         = cv_text,
        interview_notes = interview_notes,
        job_context     = job_context,
        data_source     = source_label,
    )

    try:
        raw = llm_call_fn(prompt)
        _parse_response(profile, raw)
    except Exception as exc:
        logger.error("competency_assessment parse error: %s", exc)
        for dim in DIMENSIONS:
            profile.dimensions[dim] = CompetencyDimension(
                level="Medium", evidence="Değerlendirme oluşturulamadı", gaps=""
            )
        profile.supervisor_issues = [f"LLM yanıtı işlenemedi: {exc}"]
        return profile

    issues = _validate_competency(profile)
    if issues:
        profile.supervisor_approved = False
        profile.supervisor_issues   = issues
    else:
        profile.supervisor_approved = True

    # Append data-source disclaimer addendum
    if data_source == "cv_only":
        profile.disclaimer = (
            profile.disclaimer
            + "\n\nBu profil yalnızca CV metninden çıkarılmıştır. "
            "Mülakat gözlemleri eklendikçe değerlendirmenin güvenilirliği artacaktır."
        )

    return profile


def _parse_response(profile: CompetencyProfile, raw: str) -> None:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        text  = "\n".join(lines[1:-1]) if lines[-1].strip() == "```" else "\n".join(lines[1:])

    data = json.loads(text)
    for dim in DIMENSIONS:
        raw_dim = data.get("dimensions", {}).get(dim, {})
        profile.dimensions[dim] = CompetencyDimension(
            level    = str(raw_dim.get("level", "Medium")),
            evidence = str(raw_dim.get("evidence", "")),
            gaps     = str(raw_dim.get("gaps", "")),
        )
    profile.summary      = str(data.get("summary", ""))
    profile.probe_areas  = [str(s) for s in data.get("probe_areas", [])]
