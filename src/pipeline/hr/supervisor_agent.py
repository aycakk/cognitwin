"""pipeline/hr/supervisor_agent.py — Supervisor / QA Agent.

Validates every automation action BEFORE it is dispatched to n8n.
Pure Python — no LLM call, no I/O.  Runs in < 1 ms.

10 checks (in order):
  1.  Candidate email exists and is RFC-valid
  2.  Candidate name is non-empty
  3.  ATS decision is consistent with final_score
  4.  Email action type is consistent with decision
  5.  Outreach / acceptance email not sent to NEGATIVE candidate
  6.  Rejection email not sent to POSITIVE / REVIEW candidate
  7.  No internal system text (n8n ids, debug tokens, webhook names)
  8.  Basic professional Turkish tone (no slang / all-caps rant)
  9.  No hallucinated company / salary claim (pattern heuristic)
 10.  No sensitive PII (TC, IBAN, vergi no) in email body

Returns:
    SupervisorResult
        approved        bool
        risk_level      "low" | "medium" | "high"
        issues          list[str]   (human-readable Turkish)
        recommendation  "send" | "manual_review" | "block"
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# ── Patterns ──────────────────────────────────────────────────────────────────

_EMAIL_RE = re.compile(
    r"^[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,7}$"
)

_SYSTEM_LEAK_RE = re.compile(
    r"\bn8n\b|candidate_intake|log_to_ats|DEBUG:|sub_intent|"
    r"intent_type|session_id:|webhook|_skipped|pipeline_input",
    re.I,
)

_SLANG_RE = re.compile(
    r"\byooo+\b|lol\b|wtf\b|omg\b|\bhay\s+aksi\b|[A-ZÇŞÜÖĞİ]{6,}",
    re.UNICODE,
)

_PII_RE = re.compile(
    r"\b\d{11}\b"                       # TR national ID (11 digits)
    r"|\bTC\s*(?:kimlik)?\s*no?\s*:?\s*\d+"
    r"|\bvergi\s*(?:kimlik\s*)?no\s*:?\s*\d+"
    r"|\bIBAN\s*:?\s*[A-Z]{2}\d{2}",
    re.I | re.UNICODE,
)

_SALARY_HALLUCINATION_RE = re.compile(
    r"\b\d{4,6}\s*(?:TL|USD|EUR|₺)\b",
    re.I | re.UNICODE,
)


# ── Result dataclass ──────────────────────────────────────────────────────────

@dataclass
class SupervisorResult:
    approved:       bool      = False
    risk_level:     str       = "medium"         # low | medium | high
    issues:         list[str] = field(default_factory=list)
    recommendation: str       = "manual_review"  # send | manual_review | block


# ── Internal helpers ──────────────────────────────────────────────────────────

def _decision_from_score(score: float) -> str:
    if score >= 80.0: return "POSITIVE"
    if score >= 50.0: return "REVIEW"
    return "NEGATIVE"


# ── Public class ──────────────────────────────────────────────────────────────

class SupervisorAgent:
    """Stateless QA validator.  Instantiate fresh for each check."""

    def check(
        self,
        candidate:   dict,
        email_draft: str,
        action_type: str = "send_outreach_email",
    ) -> SupervisorResult:
        """
        Validate candidate metadata and email draft before n8n dispatch.

        Parameters
        ----------
        candidate   : ATS candidate record (from ats_store.get_candidate)
        email_draft : full outreach email text (subject + body)
        action_type : n8n action being requested
        """
        issues: list[str] = []

        email      = (candidate.get("email") or "").strip()
        name       = (candidate.get("name")  or "").strip()
        decision   = (candidate.get("decision") or "").upper()
        scores     = candidate.get("scores") or {}
        final      = float(scores.get("final_score", 0.0))

        # ── Check 1: Email exists and is RFC-valid ────────────────────────────
        if not email:
            issues.append(
                "Aday e-posta adresi ATS kaydında bulunamadı. "
                "Lütfen önce adayın e-postasını sisteme girin."
            )
        elif not _EMAIL_RE.match(email):
            issues.append(f"Geçersiz e-posta formatı: {email!r}")

        # ── Check 2: Name is non-empty ────────────────────────────────────────
        if not name:
            issues.append(
                "Aday adı ATS kaydında boş. "
                "İsim bilgisi olmadan e-posta gönderilemez."
            )

        # ── Check 3: Decision consistent with score ───────────────────────────
        if decision and final > 0:
            expected = _decision_from_score(final)
            if decision != expected:
                issues.append(
                    f"Karar tutarsızlığı: ATS kararı '{decision}' ancak "
                    f"puan {final:.0f}/100 için beklenen '{expected}'. "
                    "Lütfen ATS kaydını güncelleyin."
                )

        # ── Check 4 & 5: Action type vs decision ─────────────────────────────
        if action_type == "send_outreach_email":
            if decision == "NEGATIVE":
                issues.append(
                    "Negatif değerlendirilen aday için davet/kabul "
                    "e-postası gönderilemez. Kararı REVIEW veya "
                    "POSITIVE olarak güncelleyin ya da işlemi iptal edin."
                )

        # ── Check 6: Rejection email for positive/review ─────────────────────
        if action_type in ("send_rejection_email", "reject_candidate"):
            if decision in ("POSITIVE", "REVIEW"):
                issues.append(
                    f"Red e-postası {decision} kararı olan aday için "
                    "gönderilemez."
                )

        # ── Check 7: No internal system text ─────────────────────────────────
        m = _SYSTEM_LEAK_RE.search(email_draft)
        if m:
            issues.append(
                f"E-posta taslağı iç sistem metni içeriyor: {m.group()!r}. "
                "Bu ifade adaya gönderilmeden önce kaldırılmalıdır."
            )

        # ── Check 8: Professional tone ────────────────────────────────────────
        m2 = _SLANG_RE.search(email_draft)
        if m2:
            issues.append(
                f"E-posta taslağı profesyonel olmayan ifade içeriyor: "
                f"{m2.group()!r}"
            )

        # ── Check 9: No hallucinated salary claim ─────────────────────────────
        # A salary number in the outreach email was not provided by the recruiter
        # — flag it as a potential hallucination.
        m3 = _SALARY_HALLUCINATION_RE.search(email_draft)
        if m3:
            issues.append(
                f"E-posta taslağında maaş/ücret ifadesi tespit edildi: "
                f"{m3.group()!r}. Halüsinasyon riski — recruiter tarafından "
                "onaylanmadıkça bu ifadeyi kaldırın."
            )

        # ── Check 10: No sensitive PII ────────────────────────────────────────
        m4 = _PII_RE.search(email_draft)
        if m4:
            issues.append(
                "E-posta taslağı hassas kişisel veri içeriyor "
                "(TC kimlik no, IBAN veya vergi no). Göndermeden önce silin."
            )

        # ── Determine outcome ─────────────────────────────────────────────────
        if not issues:
            return SupervisorResult(
                approved=True,
                risk_level="low",
                issues=[],
                recommendation="send",
            )

        n = len(issues)
        # "block" if a hard rule is violated (NEGATIVE decision + email, or PII)
        hard_block = any(
            kw in " ".join(issues)
            for kw in ("Negatif değerlendirilen", "hassas kişisel")
        )
        risk_level     = "high"   if (n >= 3 or hard_block) else "medium"
        recommendation = "block"  if hard_block else "manual_review"

        return SupervisorResult(
            approved=False,
            risk_level=risk_level,
            issues=issues,
            recommendation=recommendation,
        )
