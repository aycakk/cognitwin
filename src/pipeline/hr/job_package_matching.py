"""pipeline/hr/job_package_matching.py — Candidate-to-job-package matching.

Recruiter tasks: WP-04 (Define screening criteria), CS-09 (Requirements matching),
                 WP-05 (Create job package)

Algorithm:
  1. Deterministic requirements match: candidate's extracted skills vs. package.required_skills
  2. Experience alignment: candidate years vs. package.years_experience
  3. Seniority match: inferred seniority vs. package seniority
  4. LLM narrative: strength areas, risk areas, role-fit assessment
  5. Recommendation: proceed_to_screening | review_needed | likely_misaligned
"""
from __future__ import annotations

import json
import logging
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

logger = logging.getLogger(__name__)

MATCH_DISCLAIMER = (
    "Bu eşleştirme, mevcut iş paketi kriterleri ile aday profili "
    "karşılaştırması sonucunda üretilmiştir. Nihai uygunluk değerlendirmesi "
    "insan kaynakları uzmanı tarafından yapılmalıdır."
)

ALLOWED_MATCH_RECS = {
    "proceed_to_screening",
    "review_needed",
    "likely_misaligned",
}

# ── Data models ───────────────────────────────────────────────────────────────

@dataclass
class JobMatchReport:
    report_id:             str
    candidate_id:          str
    candidate_name:        str
    package_id:            str
    job_title:             str
    generated_at:          str

    requirements_match_pct: float         = 0.0
    matched_skills:         list[str]     = field(default_factory=list)
    missing_skills:         list[str]     = field(default_factory=list)
    bonus_skills:           list[str]     = field(default_factory=list)

    experience_alignment:   str           = ""
    seniority_match:        str           = ""

    strength_areas:         list[str]     = field(default_factory=list)
    risk_areas:             list[str]     = field(default_factory=list)
    role_fit_assessment:    str           = ""
    recommendation:         str           = "review_needed"

    disclaimer:             str           = MATCH_DISCLAIMER

    def to_dict(self) -> dict:
        return {
            "report_id":              self.report_id,
            "candidate_id":           self.candidate_id,
            "candidate_name":         self.candidate_name,
            "package_id":             self.package_id,
            "job_title":              self.job_title,
            "generated_at":           self.generated_at,
            "requirements_match_pct": round(self.requirements_match_pct, 1),
            "matched_skills":         self.matched_skills,
            "missing_skills":         self.missing_skills,
            "bonus_skills":           self.bonus_skills,
            "experience_alignment":   self.experience_alignment,
            "seniority_match":        self.seniority_match,
            "strength_areas":         self.strength_areas,
            "risk_areas":             self.risk_areas,
            "role_fit_assessment":    self.role_fit_assessment,
            "recommendation":         self.recommendation,
            "disclaimer":             self.disclaimer,
        }


# ── Deterministic matching logic ──────────────────────────────────────────────

def _extract_skills_from_cv(cv_text: str) -> set[str]:
    """Extract technical skill tokens from CV text (lowercase)."""
    return {token.lower() for token in re.findall(r"[A-Za-z][A-Za-z0-9#+.\-]{1,30}", cv_text)}


def _match_requirements(
    candidate_skills_raw: set[str],
    required_skills:      list[str],
    nice_to_have:         list[str],
    cv_text:              str = "",
) -> tuple[float, list[str], list[str], list[str]]:
    """
    Returns (match_pct, matched, missing, bonus).
    Skill matching is case-insensitive and supports partial matches for compound names.
    """
    cv_lower   = cv_text.lower()
    all_tokens = candidate_skills_raw | {word.lower() for word in cv_lower.split()}

    matched = []
    missing = []
    for skill in required_skills:
        skill_lower = skill.lower().strip()
        # Direct match or substring match in full CV text
        if skill_lower in all_tokens or skill_lower in cv_lower:
            matched.append(skill)
        else:
            missing.append(skill)

    bonus = []
    for skill in nice_to_have:
        skill_lower = skill.lower().strip()
        if skill_lower in all_tokens or skill_lower in cv_lower:
            bonus.append(skill)

    total = len(required_skills)
    pct   = (len(matched) / total * 100) if total > 0 else 100.0

    # Nice-to-have bonus: up to 10 extra points
    if bonus and total > 0:
        bonus_pts = min(len(bonus) / max(len(nice_to_have), 1) * 10, 10.0)
        pct = min(pct + bonus_pts, 100.0)

    return pct, matched, missing, bonus


def _experience_alignment(candidate_years: float, required_years: int) -> str:
    gap = abs(candidate_years - required_years)
    if gap == 0:
        return "Tam eşleşme"
    if gap <= 1:
        return "Güçlü eşleşme"
    if gap <= 2:
        return "Kabul edilebilir"
    return "Belirgin fark"


def _seniority_match(candidate_decision: str, package_seniority: str) -> str:
    """Simple heuristic: POSITIVE = likely meets or exceeds seniority requirement."""
    if candidate_decision == "POSITIVE":
        return "Eşleşiyor"
    if candidate_decision == "REVIEW":
        return "Yakın eşleşme"
    return "Uyumsuzluk riski"


def _determine_recommendation(
    match_pct:      float,
    exp_alignment:  str,
    seniority_match: str,
) -> str:
    if match_pct >= 70 and exp_alignment in ("Tam eşleşme", "Güçlü eşleşme"):
        return "proceed_to_screening"
    if match_pct >= 50 or exp_alignment == "Kabul edilebilir":
        return "review_needed"
    return "likely_misaligned"


# ── LLM narrative ─────────────────────────────────────────────────────────────

def _build_narrative_prompt(
    candidate_name:    str,
    job_title:         str,
    matched_skills:    list[str],
    missing_skills:    list[str],
    match_pct:         float,
    exp_alignment:     str,
    cv_snippet:        str = "",
) -> str:
    matched_str = ", ".join(matched_skills) if matched_skills else "—"
    missing_str = ", ".join(missing_skills) if missing_skills else "—"
    cv_str = f"\nCV ÖZETİ:\n{cv_snippet[:1500]}" if cv_snippet.strip() else ""

    return f"""Sen bir insan kaynakları uzmanısın. Aday-rol eşleşmesi için güçlü yönleri, riskleri ve rol uyum değerlendirmesini yaz.

ADAY: {candidate_name}
POZİSYON: {job_title}
GEREKSİNİM EŞLEŞMESİ: %{match_pct:.0f}
DENEYİM UYUMU: {exp_alignment}
EŞLEŞEN BECERİLER: {matched_str}
EKSİK BECERİLER: {missing_str}{cv_str}

Yanıtını JSON olarak ver:
{{
  "strength_areas": ["güçlü yön 1", "güçlü yön 2"],
  "risk_areas": ["risk 1", "risk 2"],
  "role_fit_assessment": "2-3 cümle detaylı değerlendirme..."
}}

Kurallar:
- Nihai işe alım kararı verme
- Somut kanıta dayalı ol
- Yalnızca JSON döndür
"""


# ── Core matching function ────────────────────────────────────────────────────

def run_job_match(
    *,
    candidate_data:  dict,
    package_data:    dict,
    cv_text:         str = "",
    llm_call_fn:     Any = None,
) -> JobMatchReport:
    """
    Match a candidate against a job package.

    Parameters
    ----------
    candidate_data : ATS candidate record (from ats_store.get_candidate)
    package_data   : job package dict (from job_package_store.get_package)
    cv_text        : raw CV text for skill extraction (optional but recommended)
    llm_call_fn    : callable(prompt: str) -> str for narrative generation
    """
    candidate_id   = candidate_data.get("candidate_id", "")
    candidate_name = candidate_data.get("name", "Aday")
    package_id     = package_data.get("package_id", "")
    job_title      = package_data.get("title", "")
    now            = datetime.now(timezone.utc).isoformat()

    # Extract skills from CV text if provided
    cv_skills = _extract_skills_from_cv(cv_text) if cv_text else set()

    # Deterministic matching
    required = [s.strip() for s in (package_data.get("required_skills") or []) if s.strip()]
    nice_have = [s.strip() for s in (package_data.get("nice_to_have") or []) if s.strip()]

    match_pct, matched, missing, bonus = _match_requirements(
        candidate_skills_raw = cv_skills,
        required_skills      = required,
        nice_to_have         = nice_have,
        cv_text              = cv_text,
    )

    # Experience alignment
    scores         = candidate_data.get("scores", {})
    exp_score      = float(scores.get("experience_score", 0))
    # Rough years estimate: experience_score / 10 (heuristic)
    candidate_years = max(1.0, exp_score / 10.0)
    pkg_years       = int(package_data.get("years_experience", 0))
    exp_alignment   = _experience_alignment(candidate_years, pkg_years)

    # Seniority match
    sen_match = _seniority_match(
        candidate_data.get("decision", ""),
        package_data.get("seniority", "mid"),
    )

    recommendation = _determine_recommendation(match_pct, exp_alignment, sen_match)

    report = JobMatchReport(
        report_id             = str(uuid.uuid4()),
        candidate_id          = candidate_id,
        candidate_name        = candidate_name,
        package_id            = package_id,
        job_title             = job_title,
        generated_at          = now,
        requirements_match_pct = match_pct,
        matched_skills        = matched,
        missing_skills        = missing,
        bonus_skills          = bonus,
        experience_alignment  = exp_alignment,
        seniority_match       = sen_match,
        recommendation        = recommendation,
    )

    # LLM narrative
    if llm_call_fn and (required or cv_text):
        prompt = _build_narrative_prompt(
            candidate_name = candidate_name,
            job_title      = job_title,
            matched_skills = matched,
            missing_skills = missing,
            match_pct      = match_pct,
            exp_alignment  = exp_alignment,
            cv_snippet     = cv_text[:1500] if cv_text else "",
        )
        try:
            raw  = llm_call_fn(prompt)
            data = _parse_narrative(raw)
            report.strength_areas      = data.get("strength_areas", [])
            report.risk_areas          = data.get("risk_areas", [])
            report.role_fit_assessment = data.get("role_fit_assessment", "")
        except Exception as exc:
            logger.error("job_match narrative error: %s", exc)
            report.strength_areas  = [f"{s} alanında yetkinlik mevcut" for s in matched[:3]]
            report.risk_areas      = [f"{s} alanında gelişim gerekebilir" for s in missing[:3]]

    else:
        # Deterministic fallback narrative
        report.strength_areas = [f"{s} konusunda yetkinlik" for s in matched[:3]]
        report.risk_areas     = [f"{s} konusunda eksiklik" for s in missing[:3]]
        report.role_fit_assessment = (
            f"{candidate_name} gereksinimlerinin %{match_pct:.0f}'ini karşılıyor. "
            f"Deneyim uyumu: {exp_alignment}."
        )

    return report


# ── Best-package recommendation ───────────────────────────────────────────────

_RECOMMENDATION_RANK = {
    "proceed_to_screening": 2,
    "review_needed":        1,
    "likely_misaligned":    0,
}


def recommend_package(
    *,
    candidate_data: dict,
    packages:       list[dict],
    cv_text:        str = "",
    llm_call_fn:    Any = None,
) -> Optional[JobMatchReport]:
    """Pick the best-matching job package for a candidate out of `packages`.

    Runs the deterministic half of run_job_match (no LLM call) against every
    package to rank them, then re-runs run_job_match with `llm_call_fn` only
    for the winning package — so this costs at most one LLM call regardless
    of how many packages the recruiter has.

    Returns None if `packages` is empty.
    """
    if not packages:
        return None

    scored: list[tuple[JobMatchReport, dict]] = []
    for package_data in packages:
        report = run_job_match(
            candidate_data=candidate_data,
            package_data=package_data,
            cv_text=cv_text,
            llm_call_fn=None,
        )
        scored.append((report, package_data))

    scored.sort(
        key=lambda pair: (
            _RECOMMENDATION_RANK.get(pair[0].recommendation, 0),
            pair[0].requirements_match_pct,
        ),
        reverse=True,
    )

    best_report, best_package = scored[0]

    if llm_call_fn:
        best_report = run_job_match(
            candidate_data=candidate_data,
            package_data=best_package,
            cv_text=cv_text,
            llm_call_fn=llm_call_fn,
        )

    return best_report


def _parse_narrative(raw: str) -> dict:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        text  = "\n".join(lines[1:-1]) if lines[-1].strip() == "```" else "\n".join(lines[1:])
    return json.loads(text)
