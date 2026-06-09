"""pipeline/hr/ats_scoring.py — Heuristic ATS scoring.

No extra LLM call — scoring runs in < 10 ms after CV analysis.
Input: raw CV text only (deterministic — no LLM analysis text is consulted,
so the same CV always produces the same score and decision).

Score dimensions (all 0-100):
  technical_score     breadth / depth of tech stack
  experience_score    years of professional experience
  role_fit_score      relevance to target role
  communication_score CV structure, language depth, clarity
  project_score       portfolio quantity and diversity signals
  github_score        GitHub profile presence
  final_score         weighted composite (weights below)

Weight table (sums to 1.0):
  technical      0.30
  experience     0.25
  role_fit       0.20
  project        0.15
  github         0.05
  communication  0.05

Decision thresholds:
  POSITIVE  ≥ 80
  REVIEW    50 – 79
  NEGATIVE  < 50

Guard: if critical information is missing (name, email, experience),
decision is capped at REVIEW to avoid false NEGATIVE on incomplete CVs.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# ── Vocabulary ────────────────────────────────────────────────────────────────

_TECH_KW: frozenset[str] = frozenset({
    # Languages
    "python", "java", "javascript", "typescript", "golang", "go",
    "rust", "kotlin", "swift", "php", "ruby", "scala", "c#", "c++",
    # Frontend
    "react", "angular", "vue", "nextjs", "next.js", "nuxt", "svelte",
    "html", "css", "sass", "webpack", "vite", "redux",
    # Backend
    "fastapi", "django", "flask", "spring", "express", "nestjs",
    "laravel", "rails",
    # Data / ML
    "pandas", "numpy", "scikit", "tensorflow", "pytorch", "keras",
    "spark", "kafka", "airflow", "dbt", "mlflow",
    # DevOps / Infra
    "docker", "kubernetes", "k8s", "terraform", "ansible",
    "aws", "azure", "gcp", "linux", "nginx", "ci/cd", "jenkins",
    "github actions", "gitlab ci",
    # Data stores
    "postgresql", "postgres", "mysql", "mongodb", "redis",
    "elasticsearch", "cassandra", "dynamodb",
    # Other
    "git", "graphql", "rest", "grpc", "sql", "nosql",
    "microservices", "rabbitmq", "celery",
})

# ── Regexes ───────────────────────────────────────────────────────────────────

_YEARS_RE = re.compile(
    r"(?:(\d+)\s*[+]?\s*yıl\s*(?:deneyim|tecrübe)?|"
    r"(\d+)\s*[+]?\s*years?\s*(?:of\s+experience)?)",
    re.I | re.UNICODE,
)
_EMAIL_RE     = re.compile(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,7}")
_GITHUB_RE    = re.compile(r"github\.com/([a-zA-Z0-9\-._]+)", re.I)
_PROJECT_RE   = re.compile(r"proje(?:ler)?|project(?:s)?|github\.com/\S+|portfolio", re.I | re.UNICODE)
_LANGUAGE_RE  = re.compile(
    r"\b(ingilizce|türkçe|english|turkish|almanca|fransızca|"
    r"ispanyolca|rusça|arapça|german|french|spanish|chinese)\b",
    re.I | re.UNICODE,
)
_EDUCATION_RE = re.compile(
    r"\b(üniversite|university|lisans|bachelor|master|yüksek\s*lisans|"
    r"doktora|phd|mba|bsc|msc|mühendislik|engineering)\b",
    re.I | re.UNICODE,
)


# ── Dimension scoring functions ───────────────────────────────────────────────

def _tech_score(cv: str) -> float:
    lower = cv.lower()
    found = sum(1 for kw in _TECH_KW if kw in lower)
    if found >= 15: return 92.0
    if found >= 10: return 82.0
    if found >= 7:  return 72.0
    if found >= 4:  return 58.0
    if found >= 2:  return 42.0
    return 25.0


def _exp_score(cv: str) -> float:
    best = 0
    for m1, m2 in _YEARS_RE.findall(cv):
        try:
            best = max(best, int(m1 or m2 or 0))
        except ValueError:
            pass
    if best >= 8: return 95.0
    if best >= 5: return 87.0
    if best >= 3: return 72.0
    if best >= 1: return 52.0
    return 30.0


def _project_score(cv: str) -> float:
    signals = len(_PROJECT_RE.findall(cv))
    github  = len(_GITHUB_RE.findall(cv))
    total   = signals + github * 2
    if total >= 8: return 88.0
    if total >= 4: return 72.0
    if total >= 2: return 56.0
    if total >= 1: return 42.0
    return 26.0


def _github_score(cv: str) -> float:
    if _GITHUB_RE.search(cv):     return 82.0
    if "github" in cv.lower():    return 58.0
    return 36.0


def _comm_score(cv: str) -> float:
    score = 50.0
    if re.search(r"\b(özet|hakkımda|profil|about|summary|profile)\b", cv, re.I | re.UNICODE):
        score += 15
    if _LANGUAGE_RE.search(cv):
        score += 10
    if _EDUCATION_RE.search(cv):
        score += 10
    if len(cv) > 1500:
        score += 10
    return min(score, 100.0)


def _fit_score(cv: str, job_title: str = "") -> float:
    """Deterministic role-fit score — derived only from CV text and job title.

    Deliberately does NOT read LLM-generated analysis text: that text varies
    between runs for an identical CV, which made final_score/decision
    non-reproducible (same CV uploaded twice could land in different
    POSITIVE/REVIEW/NEGATIVE buckets).
    """
    score = 60.0
    if job_title:
        words = [w for w in job_title.lower().split() if len(w) > 3]
        hits  = sum(1 for w in words if w in cv.lower())
        score += min(hits * 8, 30)
    return min(max(score, 20.0), 100.0)


# ── Email helper (used by hr_router) ─────────────────────────────────────────

def extract_email_from_cv(cv_text: str) -> str:
    m = _EMAIL_RE.search(cv_text)
    return m.group(0) if m else ""


# ── Main entry point ──────────────────────────────────────────────────────────

@dataclass
class ATSScoreResult:
    technical_score:     float = 0.0
    experience_score:    float = 0.0
    role_fit_score:      float = 0.0
    communication_score: float = 0.0
    project_score:       float = 0.0
    github_score:        float = 0.0
    final_score:         float = 0.0
    decision:            str   = "REVIEW"   # POSITIVE | REVIEW | NEGATIVE
    reasoning:           str   = ""
    missing_information: list  = field(default_factory=list)


def score_candidate(
    cv_text:        str,
    job_title:      str  = "",
    candidate_name: str  = "",
    candidate_email: str = "",
) -> ATSScoreResult:
    """Compute ATS scores deterministically from CV text alone.

    Scores depend only on (cv_text, job_title, candidate_name, candidate_email)
    so that uploading the same CV twice always yields the same final_score and
    decision — no LLM-generated text is consulted.
    """

    tech = _tech_score(cv_text)
    exp  = _exp_score(cv_text)
    fit  = _fit_score(cv_text, job_title)
    comm = _comm_score(cv_text)
    proj = _project_score(cv_text)
    gh   = _github_score(cv_text)

    final = round(
        tech * 0.30 +
        exp  * 0.25 +
        fit  * 0.20 +
        proj * 0.15 +
        gh   * 0.05 +
        comm * 0.05,
        1,
    )

    # ── Missing information detection ──────────────────────────────────────────
    missing: list[str] = []
    if not candidate_email and not extract_email_from_cv(cv_text):
        missing.append("E-posta adresi")
    if not candidate_name:
        missing.append("Aday adı")
    if exp <= 30.0:
        missing.append("Deneyim süresi")
    if tech <= 25.0:
        missing.append("Teknik yetkinlik listesi")

    # ── Decision ───────────────────────────────────────────────────────────────
    if final >= 80.0:
        decision = "POSITIVE"
    elif final >= 50.0:
        decision = "REVIEW"
    else:
        decision = "NEGATIVE"

    # Cap NEGATIVE → REVIEW when critical data is missing
    if missing and decision == "NEGATIVE":
        decision = "REVIEW"

    # ── Reasoning string ───────────────────────────────────────────────────────
    lines = [
        f"Teknik yetkinlik : {tech:.0f}/100",
        f"Deneyim          : {exp:.0f}/100",
        f"Rol uyumu        : {fit:.0f}/100",
        f"Proje portföy    : {proj:.0f}/100",
        f"GitHub profili   : {gh:.0f}/100",
        f"İletişim/yapı    : {comm:.0f}/100",
        f"─────────────────────────────",
        f"Genel puan       : {final:.1f}/100  →  {decision}",
    ]
    if missing:
        lines.append(f"Eksik bilgiler   : {', '.join(missing)}")

    return ATSScoreResult(
        technical_score=tech,
        experience_score=exp,
        role_fit_score=fit,
        communication_score=comm,
        project_score=proj,
        github_score=gh,
        final_score=final,
        decision=decision,
        reasoning="\n".join(lines),
        missing_information=missing,
    )
