"""pipeline/hr/candidate_comparison.py — Multi-candidate comparison engine.

Recruiter task coverage: SC-09 (Multi-candidate ranking)

Deterministic comparison table + optional LLM-generated trade-off narrative.
All ranking logic is reproducible rule-based code; only the written summary
is LLM-generated.

Constraints:
  - 2–5 candidates per comparison
  - All candidates must belong to the same tenant (enforced by caller)
  - Never produces "hire X" language
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

logger = logging.getLogger(__name__)

COMPARISON_DISCLAIMER = (
    "Bu karşılaştırma işe alım uzmanının kararını desteklemek amacıyla "
    "hazırlanmıştır. Nihai seçim insan kaynakları uzmanı tarafından yapılmalıdır."
)

# ── Data models ───────────────────────────────────────────────────────────────

@dataclass
class CandidateSummary:
    candidate_id:    str
    name:            str
    final_score:     float
    technical:       float
    experience:      float
    role_fit:        float
    project:         float
    communication:   float
    interview_score: Optional[float]  = None   # from interview_evaluation if available
    decision:        str              = ""
    key_strengths:   list[str]        = field(default_factory=list)
    key_concerns:    list[str]        = field(default_factory=list)

    @property
    def composite_rank_score(self) -> float:
        """Deterministic ranking score: final_score 60% + interview 40% (if available)."""
        if self.interview_score is not None:
            return self.final_score * 0.6 + self.interview_score * 0.4
        return self.final_score

    def to_dict(self) -> dict:
        return {
            "candidate_id":   self.candidate_id,
            "name":           self.name,
            "final_score":    round(self.final_score, 1),
            "technical":      round(self.technical, 1),
            "experience":     round(self.experience, 1),
            "role_fit":       round(self.role_fit, 1),
            "project":        round(self.project, 1),
            "communication":  round(self.communication, 1),
            "interview_score": round(self.interview_score, 1) if self.interview_score else None,
            "composite_rank_score": round(self.composite_rank_score, 1),
            "decision":       self.decision,
            "key_strengths":  self.key_strengths,
            "key_concerns":   self.key_concerns,
        }


@dataclass
class RankEntry:
    rank:         int
    candidate_id: str
    name:         str
    score:        float
    rationale:    str

    def to_dict(self) -> dict:
        return {
            "rank":         self.rank,
            "candidate_id": self.candidate_id,
            "name":         self.name,
            "score":        round(self.score, 1),
            "rationale":    self.rationale,
        }


@dataclass
class ComparisonReport:
    generated_at:        str
    job_context:         str
    comparison_table:    list[CandidateSummary] = field(default_factory=list)
    ranking:             list[RankEntry]        = field(default_factory=list)
    trade_off_analysis:  str                    = ""
    risk_notes:          str                    = ""
    recruiter_guidance:  str                    = ""
    disclaimer:          str                    = COMPARISON_DISCLAIMER

    def to_dict(self) -> dict:
        return {
            "generated_at":       self.generated_at,
            "job_context":        self.job_context,
            "comparison_table":   [c.to_dict() for c in self.comparison_table],
            "ranking":            [r.to_dict() for r in self.ranking],
            "trade_off_analysis": self.trade_off_analysis,
            "risk_notes":         self.risk_notes,
            "recruiter_guidance": self.recruiter_guidance,
            "disclaimer":         self.disclaimer,
        }


# ── Deterministic ranking ─────────────────────────────────────────────────────

def _rank_candidates(summaries: list[CandidateSummary]) -> list[RankEntry]:
    """Sort by composite_rank_score descending; tie-break: technical → role_fit → experience."""
    sorted_by = sorted(
        summaries,
        key=lambda c: (
            c.composite_rank_score,
            c.technical,
            c.role_fit,
            c.experience,
        ),
        reverse=True,
    )
    return [
        RankEntry(
            rank         = i + 1,
            candidate_id = c.candidate_id,
            name         = c.name,
            score        = c.composite_rank_score,
            rationale    = _rank_rationale(c, i + 1),
        )
        for i, c in enumerate(sorted_by)
    ]


def _rank_rationale(c: CandidateSummary, rank: int) -> str:
    """Deterministic rank rationale based on strongest dimension."""
    scores = {
        "teknik": c.technical,
        "deneyim": c.experience,
        "rol uyumu": c.role_fit,
        "proje": c.project,
        "iletişim": c.communication,
    }
    best_dim = max(scores, key=lambda k: scores[k])
    best_val = scores[best_dim]

    if rank == 1:
        prefix = "En yüksek toplam puana sahip aday."
    elif rank == 2:
        prefix = "İkinci sırada yer alan aday."
    else:
        prefix = f"{rank}. sırada yer alan aday."

    if c.interview_score is not None:
        return (
            f"{prefix} {best_dim.capitalize()} boyutunda öne çıkıyor "
            f"({best_val:.0f}/100). Mülakat skoru: {c.interview_score:.0f}/100."
        )
    return (
        f"{prefix} {best_dim.capitalize()} boyutunda öne çıkıyor ({best_val:.0f}/100). "
        "Mülakat değerlendirmesi henüz yapılmamış."
    )


# ── LLM narrative ─────────────────────────────────────────────────────────────

def _build_comparison_prompt(
    summaries:   list[CandidateSummary],
    ranking:     list[RankEntry],
    job_context: str,
) -> str:
    table_lines = ["Ad | Final | Teknik | Deneyim | Rol Uyumu | Proje | Karar"]
    table_lines.append("---|---|---|---|---|---|---")
    for c in summaries:
        table_lines.append(
            f"{c.name} | {c.final_score:.0f} | {c.technical:.0f} | "
            f"{c.experience:.0f} | {c.role_fit:.0f} | {c.project:.0f} | {c.decision}"
        )

    rank_lines = [f"{r.rank}. {r.name} ({r.score:.0f})" for r in ranking]

    return f"""Sen deneyimli bir insan kaynakları uzmanısın. Aday karşılaştırma raporu oluştur.

ROL: {job_context or 'Belirtilmedi'}

KARŞILAŞTIRMA TABLOSU:
{chr(10).join(table_lines)}

MEVCUT SIRALAMA:
{chr(10).join(rank_lines)}

Şu üç bölümü Türkçe yaz:

1. TRADE-OFF ANALİZİ (trade_off_analysis):
Her adayın diğerlerinin sunmadığı ne sunduğunu 2-3 paragrafta açıkla.
Güçlü yönlerin hangi durumda ne kadar önemli olduğunu belirt.

2. RİSK NOTLARI (risk_notes):
Her aday için varsa spesifik endişe veya eksik bilgi. Yoksa "Belirgin risk faktörü tespit edilmedi."

3. İK UZMANINA REHBERLİK (recruiter_guidance):
Değerlendirme sürecinde nelere dikkat edilmesi gerektiğini belirt.
"İşe al" veya "Reddet" gibi ifadeler KULLANMA.
Bunun yerine "X adayı için şu konuyu araştırmak faydalı olabilir" gibi yönlendirici ifadeler kullan.

Yanıtını JSON olarak ver:
{{
  "trade_off_analysis": "...",
  "risk_notes": "...",
  "recruiter_guidance": "..."
}}
"""


# ── Core comparison function ──────────────────────────────────────────────────

def run_candidate_comparison(
    *,
    candidate_records:  list[dict],
    job_context:        str  = "",
    llm_call_fn:        Any  = None,
) -> ComparisonReport:
    """
    Compare 2–5 candidates and produce a ranked comparison report.

    Parameters
    ----------
    candidate_records : list of ATS candidate dicts (from ats_store.get_candidate)
    job_context       : optional role title + key requirements
    llm_call_fn       : callable(prompt: str) -> str
    """
    if len(candidate_records) < 2:
        raise ValueError("Karşılaştırma için en az 2 aday gerekli.")
    if len(candidate_records) > 5:
        raise ValueError("Karşılaştırma en fazla 5 aday ile yapılabilir.")

    now     = datetime.now(timezone.utc).isoformat()
    report  = ComparisonReport(generated_at=now, job_context=job_context)

    # ── Build summaries from ATS records ──────────────────────────────────────
    for rec in candidate_records:
        scores = rec.get("scores", {})
        report.comparison_table.append(CandidateSummary(
            candidate_id  = rec["candidate_id"],
            name          = rec.get("name") or "İsimsiz Aday",
            final_score   = float(scores.get("final_score", 0)),
            technical     = float(scores.get("technical_score", 0)),
            experience    = float(scores.get("experience_score", 0)),
            role_fit      = float(scores.get("role_fit_score", 0)),
            project       = float(scores.get("project_score", 0)),
            communication = float(scores.get("communication_score", 0)),
            interview_score = None,  # populated if interview_evaluation data is injected
            decision      = rec.get("decision", ""),
            key_strengths = [],
            key_concerns  = [],
        ))

    # ── Deterministic ranking ──────────────────────────────────────────────────
    report.ranking = _rank_candidates(report.comparison_table)

    # ── LLM narrative ──────────────────────────────────────────────────────────
    if llm_call_fn:
        prompt = _build_comparison_prompt(
            summaries   = report.comparison_table,
            ranking     = report.ranking,
            job_context = job_context,
        )
        try:
            raw  = llm_call_fn(prompt)
            data = _parse_narrative(raw)
            report.trade_off_analysis = data.get("trade_off_analysis", "")
            report.risk_notes         = data.get("risk_notes", "")
            report.recruiter_guidance = data.get("recruiter_guidance", "")
        except Exception as exc:
            logger.error("comparison narrative parse error: %s", exc)
            report.trade_off_analysis = "Analiz oluşturulamadı. Lütfen tekrar deneyin."
    else:
        # No LLM — provide deterministic fallback guidance
        top = report.ranking[0] if report.ranking else None
        if top:
            report.recruiter_guidance = (
                f"{top.name} mevcut verilerle en yüksek puanı almıştır. "
                "Mülakat değerlendirmeleri tamamlandığında karşılaştırmayı güncelleyiniz."
            )

    return report


def _parse_narrative(raw: str) -> dict:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        text  = "\n".join(lines[1:-1]) if lines[-1].strip() == "```" else "\n".join(lines[1:])
    return json.loads(text)
