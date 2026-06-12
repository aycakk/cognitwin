"""pipeline/hr_runner.py — Agentic HR Recruitment Pipeline Runner.

Architecture (hr-new refactor)
───────────────────────────────
  Stage 0 — Scope guard (regex; no LLM, no budget consumed)
  Stage 1 — LLM intent classification → {intent_type, sub_intent, n8n_actions}
  Stage 2 — Route by intent_type:

      conversational  ─► Direct answer via ontology + recruiter profile context.
                          NO n8n trigger.  Zero cost for lightweight queries.

      operational     ─► Specialized handler (HRAgent prompt builder + LLM call).
                          Budget deducted.  C1 + C4 gates applied.
                          n8n webhook triggered with LLM-determined actions.
                          User informed that background automation has started.

  Stage 3 — C1 (PII) + C4 (hallucination) gates on any LLM-generated output.
  Stage 4 — Audit log (every request, every path).
  Stage 5 — Response emission.

Scope: recruitment / talent-acquisition only.
  IN  — CV evaluation, candidate scoring, shortlisting, interview scheduling,
        outreach drafts, job package creation, pipeline reporting.
  OUT — Payroll, leave management, performance reviews, severance,
        social security, employee relations, salary reviews.

No vector memory is used (HR works with data supplied in the message).
"""
from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timedelta, timezone
from typing import Any

from ollama import chat

from src.core.schemas import AgentTask, AgentResponse, AgentRole, TaskStatus
from src.agents.hr_agent import HRAgent
from src.pipeline.hr.hr_schemas import (
    HRSessionContext,
    HRStructuredResponse,
    INTENT_AUTOMATION_MAP,
    TOKEN_ACTION_COSTS,
    JobPackage,
)
from src.pipeline.hr.recruiter_profile_store import (
    load_profile,
    save_profile,
    build_profile_summary,
    update_preferences,
)
from src.pipeline.hr.token_ledger import (
    load_ledger,
    check_and_deduct,
    budget_status_block,
    action_cost_table,
)
from src.pipeline.hr.audit_logger import (
    log_action,
    log_communication_event,
    log_interview_event,
)
from src.pipeline.hr.n8n_client import build_payloads, trigger_all, _is_enabled as _n8n_enabled
from src.ontology.recruitment_contract import build_recruitment_context, build_policy_context
from src.pipeline.hr.job_package_store import save_package, load_packages
from src.pipeline.hr.ats_scoring import score_candidate as _ats_score_candidate
from src.pipeline.hr.ats_store import (
    get_candidate as _ats_get_candidate,
    update_candidate as _ats_update_candidate,
)
from src.pipeline.hr.supervisor_agent import SupervisorAgent as _SupervisorAgent
from src.pipeline.hr.footprint_personalization import build_personalization_context

logger = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────

_ISTANBUL_TZ = timezone(timedelta(hours=3))
_DEFAULT_MODEL = "llama3.2"

_agent = HRAgent()
_hr_sessions: dict[str, HRSessionContext] = {}

# ── Scope guard ───────────────────────────────────────────────────────────────
# Detects non-recruitment HR requests and returns a clean rejection before
# any LLM call or budget consumption.

_SCOPE_REJECTION_RE = re.compile(
    r"\bbordro|\bmaaş\s*bordro|\bücret\s*bordro|\bbordro\s*işlem"
    r"|\byıllık\s*izin|\bhastalık\s*izni?|\bmazeret\s*izni?|\bizin\s*talebi?|\bizin\s*başvuru"
    r"|\bücretsiz\s*izin|\bdoğum\s*izni?|\bbabalık\s*izni?"
    r"|\bperformans\s*değerlendirme|\byetkinlik\s*değerlendirme|\bperformans\s*görüşme"
    r"|\bperformans\s*inceleme|\bpuanlama\s*formu"
    r"|\bkıdem\s*tazminatı|\bihbar\s*tazminatı|\bişten\s*çıkarma\s*tazminat"
    r"|\bsgk\s*prim|\bsosyal\s*güvenlik\s*prim|\bsigorta\s*prim|\bsgk\s*bildir"
    r"|\bdisiplin\s*sürec|\bdisiplin\s*ceza|\bçalışan\s*şikayet|\bşikayet\s*yönet"
    r"|\bmaaş\s*zammı|\bücret\s*artışı|\bzam\s*talebi",
    re.I | re.UNICODE,
)

_SCOPE_REJECTION_MESSAGE = (
    "Bu konu işe alım sürecimin kapsamı dışındadır.\n\n"
    "Ben yalnızca aşağıdaki işe alım (recruitment) süreçlerinde destek sağlayabilirim:\n"
    "  • Özgeçmiş analizi ve aday değerlendirmesi\n"
    "  • İş ilanı analizi ve pozisyon uyum puanlaması\n"
    "  • Kısa liste oluşturma ve aday sıralama\n"
    "  • Mülakat sorusu hazırlama ve görüşme planlama\n"
    "  • İşe davet mesajı taslağı oluşturma\n"
    "  • İşe alım süreç durum raporu\n\n"
    "Bordro, izin yönetimi, performans değerlendirme, kıdem/ihbar tazminatı, "
    "SGK işlemleri ve çalışan ilişkileri gibi konular için "
    "İK Operasyon biriminizle iletişime geçiniz."
)


def _is_out_of_scope(text: str) -> bool:
    return bool(_SCOPE_REJECTION_RE.search(text))


# ── LLM intent classifier (Stage 1) ──────────────────────────────────────────
# One fast LLM call before any expensive operation.  Returns a structured
# routing decision that drives the entire pipeline.

_CLASSIFIER_SYSTEM = """\
Sen bir işe alım asistanının niyet sınıflandırıcısısın.
Kullanıcının mesajını analiz et ve SADECE aşağıdaki JSON formatında yanıt ver — başka hiçbir şey yazma.

{"intent_type": "...", "sub_intent": "...", "n8n_actions": [...], "reasoning": "..."}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
ZORUNLU ÖN KOŞUL — OPERATIONAL atamadan önce kontrol et:
  OPERATIONAL intent YALNİZCA mesaj somut, belirli bir adaya ait veriler içerdiğinde seçilir.
  Aşağıdaki unsurlardan EN AZ BİRİ mesajda açıkça bulunmalıdır:
    • Gerçek CV veya özgeçmiş metni (deneyim, eğitim, beceri listeleri vb.)
    • Belirli bir adayın adı + özellikleri
    • Belirli bir pozisyon için değerlendirilmesi istenen aday profili
    • Kısa listeye alınacak birden fazla aday listesi
  Bu unsurlardan hiçbiri yoksa → intent_type="conversational" ata.
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

CONVERSATIONAL — Soru sormak, bilgi edinmek, süreç öğrenmek (n8n_actions her zaman []):
  policy_query      → İşe alım süreci, kriterleri, kuralları, politikaları HAKKINDA genel soru.
                      "Nasıl yapılır?", "Kriterlerimiz neler?", "Sürecimiz nedir?" gibi bilgi soruları.
                      SOMUT ADAY VERİSİ YOKTUR.
  budget_status     → Token bütçe ve kullanım durumu sorgulama
  profile_show      → Recruiter profil görüntüleme
  profile_update    → Recruiter profil veya tercih güncelleme
  recruiter_history → Geçmiş kararlar ve seçimler
  audit_show        → Denetim kaydı görüntüleme
  cost_table        → İşlem maliyet tablosu
  create_job_package → Yeni iş ilanı / paket oluşturma talebi (aday verisi yok)
  general           → Yukarıdaki kategorilere girmeyen genel sohbet veya soru

OPERATIONAL — Somut aday/CV verisiyle işlem yapmak (ön koşul sağlanmalı):
  cv_analyze        → Mesajda gerçek CV metni var; analiz ve normalleştirme isteniyor → ["log_cv_analysis"]
  req_parse         → Mesajda iş ilanı metni var; ilan analizi isteniyor              → []
  candidate_match   → Mesajda aday bilgisi VE pozisyon bilgisi var; uyum değerlendirmesi → ["log_to_ats"]
  shortlist         → Mesajda birden fazla aday listesi var; sıralama/kısa liste      → ["shortlist_to_sheets","notify_slack"]
  interview_questions → Mesajda aday/pozisyon bilgisi var; mülakat sorusu hazırlama  → []
  schedule_interview → Tarih/saat bilgisi içeren görüşme/mülakat takvim talebi       → ["create_calendar_event"]
  outreach_draft    → Mesajda aday veya pozisyon var; işe davet mesajı yazma         → ["send_outreach_email"]
  missing_skills    → Mesajda aday bilgisi var; eksik yetkinlik analizi              → []

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
ÖRNEKLER (doğru sınıflandırmayı öğren):

KULLANICI: "Şirketimizin genel işe alım süreçleri veya kriterleri nelerdir?"
DOĞRU → {"intent_type":"conversational","sub_intent":"policy_query","n8n_actions":[],"reasoning":"Genel süreç sorusu; somut aday verisi yok"}

KULLANICI: "Bir adayı nasıl değerlendirmeliyim?"
DOĞRU → {"intent_type":"conversational","sub_intent":"policy_query","n8n_actions":[],"reasoning":"Değerlendirme süreci hakkında genel soru; somut aday verisi yok"}

KULLANICI: "Senior Developer pozisyonu için hangi kriterleri kullanıyoruz?"
DOĞRU → {"intent_type":"conversational","sub_intent":"policy_query","n8n_actions":[],"reasoning":"Pozisyon kriterleri hakkında genel soru; somut aday verisi yok"}

KULLANICI: "Mehmet Yılmaz, 5 yıl Python, Docker, Kubernetes. Senior Backend pozisyonu için uygun mu?"
DOĞRU → {"intent_type":"operational","sub_intent":"candidate_match","n8n_actions":["log_to_ats"],"reasoning":"Somut aday adı ve beceri listesi var; uyum değerlendirmesi isteniyor"}

KULLANICI: "Bu CV'yi analiz et: [Ad: Ayşe Kaya, Deneyim: 3 yıl React...]"
DOĞRU → {"intent_type":"operational","sub_intent":"cv_analyze","n8n_actions":["log_cv_analysis"],"reasoning":"Gerçek CV metni mevcut"}

KULLANICI: "Kısa listem şu 5 aday: Ali, Fatma, Can, Deniz, Ece. Sıralar mısın?"
DOĞRU → {"intent_type":"operational","sub_intent":"shortlist","n8n_actions":["shortlist_to_sheets","notify_slack"],"reasoning":"Birden fazla somut aday adı var; sıralama isteniyor"}
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

KURAL: Yalnızca yukarıdaki sub_intent değerlerinden birini kullan.
Yanıt: sadece JSON, markdown blok veya açıklama ekleme.
"""


def _llm_classify_intent(user_input: str, model: str = _DEFAULT_MODEL) -> dict:
    """
    Call the LLM to classify the user's intent into conversational vs operational.

    Returns a dict with keys:
      intent_type : "conversational" | "operational"
      sub_intent  : specific sub-intent string
      n8n_actions : list[str]  (empty for conversational)
      reasoning   : brief explanation (not shown to user)

    Falls back to regex-based classification if JSON parsing fails.
    """
    try:
        resp = chat(
            model=model,
            messages=[
                {"role": "system", "content": _CLASSIFIER_SYSTEM},
                {"role": "user",   "content": user_input[:1500]},  # truncate to save tokens
            ],
            options={"temperature": 0.0},  # deterministic classification
        )
        raw = resp.message.content.strip()
        # Strip markdown code fences if model wraps in ```json ... ```
        raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.I)
        raw = re.sub(r"\s*```$", "", raw)
        result = json.loads(raw)
        # Validate required keys
        if "intent_type" not in result or "sub_intent" not in result:
            raise ValueError("Missing required keys in classifier output")
        result.setdefault("n8n_actions", [])
        result.setdefault("reasoning", "")
        return result
    except Exception as exc:
        logger.warning("LLM intent classifier failed (%s) — falling back to regex", exc)
        return _regex_classify_intent(user_input)


# ── Regex fallback classifier ─────────────────────────────────────────────────
# Used only when the LLM classifier call fails (e.g., Ollama down, parse error).

_CONVERSATIONAL_INTENTS: frozenset[str] = frozenset({
    "budget_status", "profile_show", "profile_update",
    "recruiter_history", "audit_show", "cost_table",
    "create_job_package", "policy_query", "general",
})

_OPERATIONAL_INTENTS: frozenset[str] = frozenset({
    "cv_analyze", "req_parse", "candidate_match", "shortlist",
    "interview_questions", "schedule_interview", "outreach_draft", "missing_skills",
})

# Prerequisite: a message must show concrete candidate data before the regex
# fallback treats it as operational.  Matches CV-style content, an explicit
# candidate name + attributes, or a comma-separated list of names to rank.
_HAS_CANDIDATE_DATA_RE = re.compile(
    r"(?:deneyim|tecrübe|yıl(?:\s+deneyim)?)\s*[:·\-]"           # experience block
    r"|(?:eğitim|mezuniyet)\s*[:·\-]"                             # education block
    r"|(?:yetkinlik(?:ler)?|beceri(?:ler)?|teknoloji(?:ler)?)\s*[:·\-]"  # skills block
    r"|\b(?:python|java|javascript|typescript|react|angular|vue|"
    r"docker|kubernetes|sql|aws|azure|gcp|golang|rust|swift)\b"   # concrete tech keywords
    r"|özgeçmiş(?:im)?\s+(?:ekte|aşağıda|şöyle|buyur)"            # "CV attached / below"
    r"|\bözgeçmiş(?:ini|ini)?\s+(?:gönder|paylaş|ekle|incele)"    # "send/share the CV"
    r"|\b(?:cv|resume)\b.*(?:analiz|değerlendir|incele|gönder)"   # "cv to analyze/evaluate"
    r"|(?:aday\s+adı|ad\s+soyad)\s*[:·\-]\s*\S"                   # "Candidate name: ..."
    r"|(?:\d+\s*yıl\s+(?:deneyim|tecrübe))"                       # "5 years experience"
    r"|github\.com/\S+|linkedin\.com/in/\S+"                      # profile URLs
    r"|(?:[A-ZÇŞÜÖĞİ][a-zçşüöğı]+\s+[A-ZÇŞÜÖĞİ][a-zçşüöğı]+)"  # Proper Name (two words)
    r"|(?:\d+\s*aday.*(?:sırala|değerlendir|listele))",            # "X candidates to rank"
    re.I | re.UNICODE,
)

# Policy / process questions — used by BOTH the deterministic pre-check (before
# the LLM classifier) and the regex fallback classifier.  Add patterns here when
# a new class of general HR question is mis-routed to candidate evaluation.
_POLICY_QUERY_RE = re.compile(
    # "işe alım süreci/kriterleri/politikası/yaklaşımı"
    r"(?:genel\s+)?işe\s+alım\s+(?:süre[cç]|kriter|politika|kural|ilke|standart|yaklaşım)"
    # "sürecimiz / kriterlerimiz / politikamız … nedir/neler/nasıl"
    r"|(?:süre[cç]|kriter|politika|kural)(?:ler(?:imiz)?|[ıiuü]m[ıiuü]z)?\s+(?:nedir|neler|nasıl)"
    # "nasıl değerlendiriyoruz / seçiyoruz / işe alıyoruz / yürütüyoruz"
    r"|nasıl\s+(?:değerlendiri|seçi|işe\s+alı|yürütü)"
    # "hangi kriterlere / özelliklere / niteliklere / adımlara göre"
    r"|hangi\s+(?:kriter|özellik|nitelik|standart|adım)"
    # "değerlendirme kriterleri / süreci / adımları / aşamaları"
    r"|değerlendirme\s+(?:kriter|süre[cç]|adım|aşama)"
    # "mülakat süreci / aşamaları / adımları nasıl"
    r"|mülakat\s+(?:süre[cç]|aşama|adım|nasıl)"
    # "işe alım hakkında / ile ilgili genel soru"
    r"|işe\s+alım\s+(?:hakkında|konusunda|ile\s+ilgili)"
    # English equivalents
    r"|recruitment\s+(?:process|criteria|policy|standard)"
    r"|hiring\s+(?:process|criteria|policy|standard)",
    re.I | re.UNICODE,
)

_REGEX_INTENT_PATTERNS: list[tuple[str, re.Pattern]] = [
    # Conversational patterns checked unconditionally
    ("policy_query",       _POLICY_QUERY_RE),
    ("budget_status",      re.compile(r"bütçe|token.*(kaldı|durum)|ne kadar token", re.I)),
    ("profile_show",       re.compile(r"profilim|tercihlerim|profil.*göster", re.I)),
    ("profile_update",     re.compile(r"profil.*güncelle|tercih.*değiştir|ton.*değiştir", re.I)),
    ("recruiter_history",  re.compile(r"geçmişim|karar geçmişi|nasıl seçmiş", re.I)),
    ("audit_show",         re.compile(r"denetim kaydı|işlem geçmişi|yaptıklarım", re.I)),
    ("cost_table",         re.compile(r"maliyet tablosu|kaça mal olur|token maliyeti", re.I)),
    ("create_job_package", re.compile(r"ilan\s+paketi\s+(oluştur|hazırla)|yeni.*ilan.*(oluştur|hazırla|aç)\b", re.I | re.UNICODE)),
    # Operational patterns — only matched when candidate data is present (see below)
    ("missing_skills",     re.compile(r"eksik yetkinlik|eksik beceri|ne eksik|hangi yetkinlik.*eksik", re.I)),
    ("cv_analyze",         re.compile(r"cv.*analiz|özgeçmiş.*incele|özgeçmiş.*değerlendir|bu cv", re.I)),
    ("req_parse",          re.compile(r"ilan.*analiz|pozisyon.*analiz|bu ilan", re.I)),
    ("candidate_match",    re.compile(r"uygun mu|eşleştir|bu (cv|aday).*(ilan|pozisyon)|uyum değerlendir", re.I | re.UNICODE)),
    ("shortlist",          re.compile(r"kısa liste|en iyi \d+|ilk \d+ aday|adayları sırala", re.I)),
    ("interview_questions",re.compile(r"mülakat soru|hangi soru.*soray|soru.*hazırla|\d+ soru", re.I)),
    ("schedule_interview", re.compile(r"g[öo]r[üu][şs]me\s+planla|mülakat\s+ayarla|takvime\s+ekle|randevu\s+oluştur", re.I | re.UNICODE)),
    ("outreach_draft",     re.compile(r"e.?posta yaz|mesaj yaz|davet.*yaz|adaya.*yaz", re.I)),
]


def _regex_classify_intent(text: str) -> dict:
    """
    Regex-based fallback used only when the LLM classifier fails.

    Operational intents are only assigned when the message also contains
    concrete candidate data (_HAS_CANDIDATE_DATA_RE).  Without that signal
    a message that merely mentions 'evaluation' or 'criteria' is treated as
    policy_query / general — matching the LLM classifier's prerequisite rule.
    """
    has_candidate_data = bool(_HAS_CANDIDATE_DATA_RE.search(text))

    for sub_intent, pattern in _REGEX_INTENT_PATTERNS:
        if not pattern.search(text):
            continue
        is_operational = sub_intent in _OPERATIONAL_INTENTS
        # Block operational match when there is no concrete candidate payload
        if is_operational and not has_candidate_data:
            return {
                "intent_type": "conversational",
                "sub_intent":  "policy_query",
                "n8n_actions": [],
                "reasoning":   "regex-fallback: operational pattern matched but no candidate data",
            }
        intent_type = "operational" if is_operational else "conversational"
        return {
            "intent_type": intent_type,
            "sub_intent":  sub_intent,
            "n8n_actions": list(INTENT_AUTOMATION_MAP.get(sub_intent, [])),
            "reasoning":   "regex-fallback",
        }
    return {"intent_type": "conversational", "sub_intent": "general", "n8n_actions": [], "reasoning": "no-match"}


# ── Session store ─────────────────────────────────────────────────────────────

def _get_or_create_session(session_id: str, recruiter_id: str) -> HRSessionContext:
    if session_id not in _hr_sessions:
        _hr_sessions[session_id] = HRSessionContext(
            session_id=session_id,
            recruiter_id=recruiter_id,
        )
    return _hr_sessions[session_id]


# ── LLM call helper ───────────────────────────────────────────────────────────

def _llm(
    messages: list[dict],
    model: str = _DEFAULT_MODEL,
    temperature: float | None = None,
) -> str:
    try:
        kwargs: dict = {"model": model, "messages": messages}
        if temperature is not None:
            kwargs["options"] = {"temperature": temperature}
        resp = chat(**kwargs)
        return resp.message.content.strip()
    except Exception as exc:
        logger.error("HR LLM call failed: %s", exc)
        return f"LLM çağrısı başarısız oldu: {exc}"


# ── Gate pass ─────────────────────────────────────────────────────────────────

_BANNED_OUTPUT_RE = re.compile(
    r"잘"
    r"|(?<!\w)candidate(?!\w)"
    r"|(?<!\w)experience(?!\w)"
    r"|skillset"
    r"|(?<!\w)skills(?!\w)"
    r"|requirementlar?"
    r"|explainability"
    r"|(?<!\w)below(?!\w)"
    r"|(?<!\w)command(?!\w)"
    r"|RECRUITER PROFİLİ"
    r"|KULLANICI SORUSU"
    r"|ÇEVİRİ\s*:",
    re.I | re.UNICODE,
)

_LEAKED_HEADER_RE = re.compile(
    r"^(?:={3,}[^=]*={3,}|Recruiter\s*:|Industry focus\s*:|Industry\s*:"
    r"|Company\s*:|Seniority preference\s*:|Strictness\s*:"
    r"|Language preference\s*:|Tone preference\s*:).*$",
    re.I | re.UNICODE,
)

_FALLBACK_DRAFT = (
    "ADAY ÖN DEĞERLENDİRME SONUCU\n\n"
    "Verilen bilgiler doğrultusunda genel bir değerlendirme yapılmıştır. "
    "Aday, temel yetkinlik gereksinimleriyle uyumlu görünmektedir.\n\n"
    "Eksik Bilgiler:\n"
    "- Proje detayları, ekip deneyimi ve çalışma modeli bilgisi sağlanmamıştır.\n\n"
    "Recruiter Notu:\n"
    "Aday teknik uygunluğunu karşıladığı takdirde ilk görüşmeye alınabilir. "
    "Kesin karar için ayrıntılı özgeçmiş ve mülakat önerilir."
)

# Fallback text lives in an external template so it can be edited without
# touching Python code.  _load_policy_fallback() reads it lazily.
import pathlib as _pathlib

_POLICY_FALLBACK_TEMPLATE = (
    _pathlib.Path(__file__).resolve().parent / "hr" / "templates" / "policy_fallback_tr.md"
)
_FALLBACK_POLICY_DRAFT = ""   # populated lazily by _load_policy_fallback()


def _load_policy_fallback() -> str:
    """Read the policy fallback template from disk (cached after first read)."""
    global _FALLBACK_POLICY_DRAFT
    if _FALLBACK_POLICY_DRAFT:
        return _FALLBACK_POLICY_DRAFT
    try:
        _FALLBACK_POLICY_DRAFT = _POLICY_FALLBACK_TEMPLATE.read_text(encoding="utf-8").strip()
    except Exception:
        _FALLBACK_POLICY_DRAFT = (
            "İşe alım süreci hakkındaki sorunuzu yanıtlamaya çalıştım ancak "
            "yanıt üretilemedi. Lütfen sorunuzu yeniden sorun."
        )
    return _FALLBACK_POLICY_DRAFT


# Leakage detector: rejects policy outputs that echo internal action/code names.
_INTERNAL_LEAKAGE_RE = re.compile(
    r"\bcandidate_match\b"
    r"|\bcv_analyze\b"
    r"|\boutreach_draft\b"
    r"|\boutreach_email\b"
    r"|\boutreach_message\b"
    r"|\bpipeline_report\b"
    r"|\bschedule_interview\b"
    r"|\binterview_questions\b"
    r"|\bjob\s+requisition\b"
    r"|\bscore\s+candidate\b"
    r"|\blog_to_ats\b"
    r"|\bnotify_slack\b"
    r"|\bshortlist_to_sheets\b"
    r"|\brecruiter_?tone\b"
    r"|→|->"
    ,
    re.I,
)


def _clean_draft(draft: str) -> str:
    lines = [ln for ln in draft.splitlines() if not _LEAKED_HEADER_RE.match(ln.strip())]
    cleaned = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    if not cleaned:
        print("DEBUG: CLEAN_DRAFT_EMPTY after header strip", flush=True)
        return _FALLBACK_DRAFT
    m = _BANNED_OUTPUT_RE.search(cleaned)
    if m:
        print(
            f"DEBUG: CLEAN_DRAFT_REJECT reason='BANNED_OUTPUT_RE' match={m.group()!r}",
            flush=True,
        )
        print(f"DEBUG: REJECTED_PREVIEW={cleaned[:300]!r}", flush=True)
        return _FALLBACK_DRAFT
    return cleaned


# ── Policy-safe output gate ───────────────────────────────────────────────────
#
# Conversational / policy responses are valid Turkish HR text.  They naturally
# contain words like "skills", "experience", "candidate", and "below" — words
# that are harmless in a policy explanation but fire _BANNED_OUTPUT_RE (which
# was written for English-leakage in candidate-evaluation templates).
#
# _BANNED_POLICY_OUTPUT_RE keeps only the checks that are meaningful for policy
# answers: Korean hallucination characters, broken portmanteaux, raw prompt
# headers that the LLM accidentally echoed verbatim.

_BANNED_POLICY_OUTPUT_RE = re.compile(
    r"잘"                     # Korean characters — clear hallucination signal
    r"|requirementlar?"       # broken Turkish-English portmanteau (always wrong)
    r"|explainability"        # raw English jargon leakage
    r"|RECRUITER PROFİLİ"     # verbatim prompt-header leakage
    r"|KULLANICI SORUSU"      # verbatim prompt-header leakage
    r"|=== SORU ==="          # policy prompt header echoed back
    r"|ÇEVİRİ\s*:",           # translation instruction leaked into output
    re.I | re.UNICODE,
)

# Also strip policy-prompt structural headers from the LLM output.
_LEAKED_POLICY_HEADER_RE = re.compile(
    r"^(?:={3,}[^=]*={3,}"                    # any === ... === wrapper line
    r"|Recruiter\s*:|Industry focus\s*:|Industry\s*:"
    r"|Company\s*:|Seniority preference\s*:|Strictness\s*:"
    r"|Language preference\s*:|Tone preference\s*:).*$",
    re.I | re.UNICODE,
)


def _clean_policy_draft(draft: str) -> str:
    """Lighter cleaner for conversational/policy responses.

    Strips injected prompt headers but does NOT ban normal HR vocabulary
    (skills, experience, candidate, below) that appears in valid policy answers.
    Rejects outputs that leak internal action/tool names and returns the
    policy fallback template loaded from disk.
    """
    lines = [ln for ln in draft.splitlines() if not _LEAKED_POLICY_HEADER_RE.match(ln.strip())]
    cleaned = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    if not cleaned:
        print("DEBUG: POLICY_CLEAN_EMPTY after header strip", flush=True)
        print("DEBUG: POLICY_RESPONSE_SOURCE='fallback_template' reason='empty_after_header_strip'", flush=True)
        fallback = _load_policy_fallback()
        print(f"DEBUG: POLICY_FINAL_OUTPUT_LEN={len(fallback)}", flush=True)
        return fallback

    # Check for internal action/code leakage first (highest-priority rejection)
    m_leak = _INTERNAL_LEAKAGE_RE.search(cleaned)
    if m_leak:
        print(
            f"DEBUG: POLICY_OUTPUT_REJECTED_INTERNAL_LEAKAGE match={m_leak.group()!r}",
            flush=True,
        )
        print(f"DEBUG: POLICY_LEAKAGE_MATCH={m_leak.group()!r}", flush=True)
        print(f"DEBUG: POLICY_OUTPUT_PREVIEW={cleaned[:500]!r}", flush=True)
        print("DEBUG: POLICY_RESPONSE_SOURCE='fallback_template' reason='internal_leakage'", flush=True)
        fallback = _load_policy_fallback()
        print(f"DEBUG: POLICY_FINAL_OUTPUT_LEN={len(fallback)}", flush=True)
        return fallback

    # Generic banned-output check (Korean chars, broken portmanteaux, prompt echoes)
    m_ban = _BANNED_POLICY_OUTPUT_RE.search(cleaned)
    if m_ban:
        print(
            f"DEBUG: POLICY_GATE_REJECT reason='BANNED_POLICY_OUTPUT_RE' match={m_ban.group()!r}",
            flush=True,
        )
        print(f"DEBUG: POLICY_REJECTED_PREVIEW={cleaned[:500]!r}", flush=True)
        print("DEBUG: POLICY_RESPONSE_SOURCE='fallback_template' reason='banned_output_re'", flush=True)
        fallback = _load_policy_fallback()
        print(f"DEBUG: POLICY_FINAL_OUTPUT_LEN={len(fallback)}", flush=True)
        return fallback

    print("DEBUG: POLICY_RESPONSE_SOURCE='cleaned_llm'", flush=True)
    print(f"DEBUG: POLICY_FINAL_OUTPUT_LEN={len(cleaned)}", flush=True)
    return cleaned


# ── Interview-pack output gate ────────────────────────────────────────────────
#
# Completely isolated from the evaluation gate (_gate_pass) and the policy gate
# (_gate_pass_policy).  Strips evaluation section headers and standalone decision
# lines that a small LLM may emit despite instructions, then normalises the five
# required section headings to canonical markdown `# Title` format.
#
# Pattern design notes:
#   _INTERVIEW_EVAL_REMNANT_LINE_RE  — used with re.match() on individual lines
#     (no re.MULTILINE needed; ^ is anchor-by-default in match()).
#     The decision-line alternative uses a tight end anchor ($) with no .*
#     so a question that merely *mentions* "Önerilir" is NOT stripped.
#   _INTERVIEW_SECTION_RE  — applied with re.sub() on the full multi-line text;
#     re.MULTILINE is required so ^ / $ anchor at line boundaries.

_INTERVIEW_EVAL_REMNANT_LINE_RE = re.compile(
    # Evaluation section headers (with optional leading # chars)
    r"^#{0,3}\s*(?:"
    r"ADAY\s+ÖN\s+DEĞERLENDİRME\s+SONUCU"
    r"|GENEL\s+UYUM\s+PUANI?"
    r"|PUAN\s+GEREKÇESİ"
    r"|GÜÇLÜ\s+YÖNLER"
    r"|EKSİK\s+YETKİNLİKLER"
    r"|RİSK\s+ANALİZİ"
    r"|KARAR(?:\s+GEREKÇESİ)?"
    r"|UZMAN\s+PROFİLİ\s+ETKİSİ"
    r"|FAZLADAN\s+YETKİNLİKLER"
    r"|KIDEm\s+UYUMU"
    r"|KONUM(?:.*?)UYUMU"
    r"|SONUÇ\s+(?:ve\s+)?ÖNERİ"
    r"|ADAY\s+ÖZETİ"
    r"|DEĞERLENDİRME\s+ÖZETI"
    r"|ÖNER[İI]LEN\s+MÜLAKAT\s+SORULARI"
    r"|BU\s+(?:ADAY|CV)\s+İÇİN\s+(?:MÜLAKAT|SORU)"
    r")\s*[:\-]?.*$"
    # Standalone decision lines — tight end anchor so questions that
    # *mention* "Önerilir" mid-sentence are not accidentally stripped.
    r"|^\s*(?:KARAR\s*:?\s*)?(?:Önerilir|Önerilmez|Şartlı\s+Önerilir)\s*\.?\s*$",
    re.I | re.UNICODE,
)

_INTERVIEW_SECTION_RE: list[tuple[re.Pattern, str]] = [
    (re.compile(
        r"^[*#\s]*Teknik\s+(?:Yetkinlik\s+)?Sorular[ı]?\s*\**\s*(?:\(.*?\))?\s*[:\-]?\s*$",
        re.I | re.MULTILINE | re.UNICODE,
    ), "# Teknik Sorular"),
    (re.compile(
        r"^[*#\s]*Proje\s+ve\s+Deneyim\s+Soruları?\s*\**\s*(?:\(.*?\))?\s*[:\-]?\s*$",
        re.I | re.MULTILINE | re.UNICODE,
    ), "# Proje ve Deneyim Soruları"),
    (re.compile(
        r"^[*#\s]*Problem\s+Çözme\s+Soruları?\s*\**\s*(?:\(.*?\))?\s*[:\-]?\s*$",
        re.I | re.MULTILINE | re.UNICODE,
    ), "# Problem Çözme Soruları"),
    (re.compile(
        r"^[*#\s]*Davranışsal\s+Sorular[ı]?\s*\**\s*(?:\(.*?\))?\s*[:\-]?\s*$",
        re.I | re.MULTILINE | re.UNICODE,
    ), "# Davranışsal Sorular"),
    (re.compile(
        r"^[*#\s]*Takip\s+Soruları?\s*\**\s*(?:\(.*?\))?\s*[:\-]?\s*$",
        re.I | re.MULTILINE | re.UNICODE,
    ), "# Takip Soruları"),
]

_INTERVIEW_PACK_FALLBACK = """\
# Teknik Sorular

1. CV'nizde belirttiğiniz teknoloji yığınında karşılaştığınız en zorlu teknik problemi ve çözümünüzü anlatın.
2. Kullandığınız ana programlama dilinde bellek veya performans yönetimini nasıl ele alırsınız?
3. Mimari bir karar verirken hangi kriterleri ön plana alırsınız? Somut bir örnekle açıklayın.
4. Kod kalitesini ve bakım kolaylığını sağlamak için hangi pratikleri uygularsınız?
5. Test stratejinizi anlatır mısınız? Hangi test türlerini ne zaman tercih edersiniz?

# Proje ve Deneyim Soruları

1. Geçmiş projelerinizden en karmaşık olanını anlatın; aldığınız teknik kararları gerekçelendirin.
2. Bir projede teknik borç birikmesini engellemek için ne gibi önlemler aldınız?
3. Ekip içinde teknik bir görüş ayrılığını nasıl çözdünüz? Sonucu neydi?
4. Üstlendiğiniz en büyük teknik sorumluluk neydi ve nasıl yönettiniz?

# Problem Çözme Soruları

1. Beklenmedik bir üretim sorunu ile karşılaştığınızda ilk adımlarınız neler olur?
2. Sınırlı bilgi ile hızlı karar vermeniz gereken bir durumu anlatın.
3. Karmaşık bir problemi daha küçük parçalara bölerek çözdüğünüz bir örnek verin.

# Davranışsal Sorular

1. Sıkı bir son teslim tarihi baskısı altında çalışmak zorunda kaldığınız bir durumu Durum–Görev–Eylem–Sonuç formatında anlatın.
2. Bir ekip üyesiyle ciddi bir fikir ayrılığı yaşadığınızda nasıl ilerledi?
3. Hata yaptığınızda bunu nasıl ele aldığınızı bir örnekle açıklayın.

# Takip Soruları

1. Kariyer hedefiniz ile bu rol nasıl örtüşüyor?
2. Şirketimiz hakkında araştırma yaptınız mı? Hangi özelliğimiz sizi en çok etkiledi?
3. Bu pozisyon veya ekibimiz hakkında sormak istediğiniz sorular var mı?
"""


def _format_interview_pack(raw: str) -> str:
    """Strip evaluation remnants and normalise section headings.

    Pipeline:
      1. Remove leaked === prompt headers (reuses _LEAKED_HEADER_RE)
      2. Remove evaluation section headers and standalone decision lines
      3. Normalise section headings to required # markdown format
      4. Deduplicate consecutive identical section headings
      5. Collapse excess blank lines
    Returns _INTERVIEW_PACK_FALLBACK when result is empty or too short.
    """
    # 1. Strip leaked prompt-structure headers (=== ... ===)
    lines = [ln for ln in raw.splitlines() if not _LEAKED_HEADER_RE.match(ln.strip())]

    # 2. Remove evaluation remnant lines
    lines = [ln for ln in lines if not _INTERVIEW_EVAL_REMNANT_LINE_RE.match(ln)]

    text = "\n".join(lines)

    # 3. Normalise section headings
    for pattern, replacement in _INTERVIEW_SECTION_RE:
        text = pattern.sub(replacement, text)

    # 4. Deduplicate consecutive identical section headings
    text = re.sub(r"(# [^\n]+\n)\1+", r"\1", text)

    # 5. Collapse excess blank lines
    text = re.sub(r"\n{3,}", "\n\n", text).strip()

    if len(text) < 120:
        print(
            f"DEBUG: INTERVIEW_PACK_FALLBACK reason='output_too_short' len={len(text)}",
            flush=True,
        )
        return _INTERVIEW_PACK_FALLBACK

    print(f"DEBUG: INTERVIEW_PACK_FORMATTED len={len(text)}", flush=True)
    return text


def _gate_pass_interview(draft: str) -> tuple[str, dict]:
    """Interview-pack gate: C1 + C4 agent checks + interview formatter.

    Never returns the evaluation _FALLBACK_DRAFT — falls back to the
    interview-specific _INTERVIEW_PACK_FALLBACK instead.
    """
    report = _agent.gate_report(draft)
    if not report["conjunction"]:
        failed = {k: v for k, v in report["gates"].items() if not v[0]}
        warning = " | ".join(f"{k}: {v[1]}" for k, v in failed.items())
        print(
            f"DEBUG: INTERVIEW_GATE_BLOCKED failed_gates={list(failed.keys())!r}",
            flush=True,
        )
        blocked = (
            f"[Güvenlik uyarısı: {warning}]\n\n"
            "Yanıt güvenlik kontrolünden geçemedi. "
            "Lütfen isteğinizi PII içermeyecek biçimde yeniden iletin."
        )
        return blocked, report["gates"]
    return _format_interview_pack(draft), report["gates"]


def _gate_pass(draft: str) -> tuple[str, dict]:
    """Apply C1 (PII) and C4 (hallucination) gates.  Returns (cleaned_draft, gate_report)."""
    report = _agent.gate_report(draft)
    if not report["conjunction"]:
        failed = {k: v for k, v in report["gates"].items() if not v[0]}
        warning = " | ".join(f"{k}: {v[1]}" for k, v in failed.items())
        blocked = (
            f"[Güvenlik uyarısı: {warning}]\n\n"
            "Yanıt güvenlik kontrolünden geçemedi. "
            "Lütfen isteğinizi PII içermeyecek ve belirsizlik ifadesi taşımayacak biçimde yeniden iletin."
        )
        return blocked, report["gates"]
    return _clean_draft(draft), report["gates"]


def _gate_pass_policy(draft: str) -> tuple[str, dict]:
    """Policy-safe gate: C1 + C4 agent checks + lighter vocabulary cleaning.

    Uses _clean_policy_draft so common Turkish HR vocabulary does not trigger
    the fallback that was designed for candidate-evaluation English leakage.
    """
    report = _agent.gate_report(draft)
    if not report["conjunction"]:
        failed = {k: v for k, v in report["gates"].items() if not v[0]}
        warning = " | ".join(f"{k}: {v[1]}" for k, v in failed.items())
        print(f"DEBUG: POLICY_RESPONSE_SOURCE='gate_blocked' failed_gates={list(failed.keys())!r}", flush=True)
        blocked = (
            f"[Güvenlik uyarısı: {warning}]\n\n"
            "Yanıt güvenlik kontrolünden geçemedi. "
            "Lütfen isteğinizi PII içermeyecek ve belirsizlik ifadesi taşımayacak biçimde yeniden iletin."
        )
        print(f"DEBUG: POLICY_FINAL_OUTPUT_LEN={len(blocked)}", flush=True)
        return blocked, report["gates"]
    return _clean_policy_draft(draft), report["gates"]


# ── Interview datetime extraction ─────────────────────────────────────────────

_TR_MONTHS: dict[str, int] = {
    "ocak": 1, "şubat": 2, "mart": 3, "nisan": 4,
    "mayıs": 5, "haziran": 6, "temmuz": 7, "ağustos": 8,
    "eylül": 9, "ekim": 10, "kasım": 11, "aralık": 12,
}
_DATE_RE  = re.compile(r"(\d{1,2})\s+(ocak|şubat|mart|nisan|mayıs|haziran|temmuz|ağustos|eylül|ekim|kasım|aralık)(?:\s+(\d{4}))?", re.I | re.UNICODE)
_TIME_RE  = re.compile(r"(?:saat\s*)?(\d{1,2})[:\.](\d{2})(?:\s*[aA])?\b", re.I)
_RELDAY_RE = re.compile(r"\b(bugün|yarın)\b", re.I | re.UNICODE)


def _parse_interview_datetime(text: str) -> tuple[str, str]:
    now = datetime.now(_ISTANBUL_TZ)
    year, day, month = now.year, None, None
    has_explicit_year = False

    date_m = _DATE_RE.search(text)
    if date_m:
        day, month = int(date_m.group(1)), _TR_MONTHS.get(date_m.group(2).lower(), 0)
        if date_m.group(3):
            year, has_explicit_year = int(date_m.group(3)), True
    else:
        rel = _RELDAY_RE.search(text)
        if rel:
            delta = 1 if rel.group(1).lower() == "yarın" else 0
            ref = now + timedelta(days=delta)
            day, month, year = ref.day, ref.month, ref.year

    time_m = _TIME_RE.search(text)
    hour = minute = None
    if time_m:
        hour, minute = int(time_m.group(1)), int(time_m.group(2))

    if day is None or not month or hour is None:
        return "", ""
    try:
        start = datetime(year, month, day, hour, minute, tzinfo=_ISTANBUL_TZ)
        if not has_explicit_year and start < now:
            start = datetime(year + 1, month, day, hour, minute, tzinfo=_ISTANBUL_TZ)
        return start.isoformat(), (start + timedelta(minutes=45)).isoformat()
    except ValueError:
        return "", ""


# ── Automation note ───────────────────────────────────────────────────────────

_AUTOMATION_TR: dict[str, str] = {
    "notify_slack":          "Slack bildirimi",
    "shortlist_to_sheets":   "Kısa liste tablosu",
    "send_outreach_email":   "İşe davet e-postası",
    "create_calendar_event": "Takvim etkinliği",
    "log_to_ats":            "Aday takip sistemine kayıt",
    "log_cv_analysis":       "CV analiz kaydı",
}


def _automation_note(actions: list[str]) -> str:
    labels = ", ".join(_AUTOMATION_TR.get(a, a) for a in actions)
    return (
        "---\n"
        f"OTOMASYON: {labels} n8n otomasyon akışına iletildi. "
        "Teslim durumu n8n Executions ekranından doğrulanmalıdır."
    )


# ── Helper extractors ─────────────────────────────────────────────────────────

def _line_value(text: str, patterns: list[str]) -> str:
    for p in patterns:
        m = re.search(p, text, flags=re.I)
        if m:
            return m.group(1).strip()
    return ""


def _split_list(raw: str) -> list[str]:
    if not raw:
        return []
    parts = [p.strip(" .-") for p in re.split(r"[,\n;|]+", raw) if p.strip()]
    return [p for p in parts if p.lower() not in {"yok", "none"}]


# ── Phase B.2 — raw-fact extraction helpers (NOT interpretation) ─────────────
# These helpers detect the literal *presence* of an observable text pattern
# (a greeting word, a scheduling reference, ...). They do NOT classify tone,
# personality, or style — that judgment is deferred to footprint_engine,
# which will compute it later from the raw booleans recorded here.

_COMM_GREETING_RE = re.compile(
    r"\b(merhaba|sayın|selam|iyi günler|iyi akşamlar)\b", re.I | re.UNICODE,
)
_COMM_NEXT_STEPS_RE = re.compile(
    r"sonraki adım|bir sonraki adım|süreç(?:imiz|te|in)|ilerleyen (?:gün|hafta)|"
    r"değerlendirme sürecimiz|devam eden adımlar",
    re.I | re.UNICODE,
)
_COMM_SCHEDULE_RE = re.compile(
    r"\b(görüşme|mülakat|takvim|uygun (?:zaman|gün|saat)|tarih|saat)\b",
    re.I | re.UNICODE,
)
_COMM_FEEDBACK_RE = re.compile(
    r"geri\s*bildirim|geribildirim|değerlendirme sonu",
    re.I | re.UNICODE,
)

# Matches a numbered/bulleted list item, e.g. "1. Soru metni", "- Soru metni",
# "2) Soru metni", "• Soru metni".
_QUESTION_ITEM_RE = re.compile(r"^\s*(?:\d+[\.\)]|[-•*])\s*(.+)$")


def _extract_questions_from_draft(draft: str) -> list[str]:
    """Deterministically split a generated interview draft into a raw question list.

    Pure string parsing — no LLM call, no classification of question *type*
    (technical/behavioral/STAR ratios are computed later by footprint_engine
    from the literal question text stored here).

    Strategy: prefer numbered/bulleted list items; fall back to non-empty
    lines that look like a question (end with '?').
    """
    if not draft:
        return []

    lines = [ln.strip() for ln in draft.splitlines()]
    items = []
    for ln in lines:
        m = _QUESTION_ITEM_RE.match(ln)
        if m:
            text = m.group(1).strip()
            if text:
                items.append(text)

    if items:
        return items

    # Fallback: lines that read like a question.
    return [ln for ln in lines if ln.strip().endswith("?")]


def _extract_score(text: str) -> float:
    m = re.search(r"(\d{1,3})(?:[.,]\d+)?\s*/\s*100", text)
    if not m:
        m = re.search(r"puan(?:ı)?[^0-9]{0,12}(\d{1,3})", text, flags=re.I)
    if not m:
        return 0.0
    try:
        return float(max(0, min(100, int(m.group(1)))))
    except ValueError:
        return 0.0


# ── Skill extractors (used by create_job_package handler) ────────────────────

_SENIORITY_MAP: dict[str, str] = {
    "intern": "intern", "stajyer": "intern", "staj": "intern",
    "junior": "junior", "jr": "junior",
    "mid": "mid", "mid level": "mid", "orta": "mid",
    "senior": "senior", "sr": "senior", "kıdemli": "senior",
    "lead": "lead", "lider": "lead",
    "principal": "principal", "baş uzman": "principal",
    "director": "director",
}
_SENIORITY_RE  = re.compile(r"\b(intern|stajyer|staj|junior|jr\b|mid(?:\s*level)?|orta|senior|sr\b|kıdemli|lead|lider|principal|baş\s*uzman|director)\b", re.I | re.UNICODE)
_WORK_MODE_MAP = {"remote": "remote", "uzaktan": "remote", "onsite": "onsite", "ofis": "onsite", "hybrid": "hybrid", "hibrit": "hybrid", "karma": "hybrid"}
_WORK_MODE_RE  = re.compile(r"\b(remote|uzaktan|onsite|ofis|hybrid|hibrit|karma)\b", re.I | re.UNICODE)
_YEARS_EXP_RE  = re.compile(r"(?:minimum\s+|en\s+az\s+|min\s+)?(\d+)\s*\+?\s*yıl", re.I | re.UNICODE)
_LOCATION_RE   = re.compile(r"\b(istanbul|ankara|izmir|bursa|antalya|adana|hybrid|remote|uzaktan)\b", re.I | re.UNICODE)
_PKG_SKILL_RE  = re.compile(
    r"\b(python|fastapi|django|flask|java|spring|c#|\.net|javascript|typescript|"
    r"react|vue|angular|node\.?js|go|golang|rust|kotlin|swift|php|laravel|"
    r"docker|kubernetes|k8s|aws|azure|gcp|postgresql|postgres|mysql|mongodb|"
    r"redis|elasticsearch|sql|nosql|git|linux|ci/cd|terraform|ansible|"
    r"machine\s*learning|ml|deep\s*learning|nlp|data\s*science|pandas|numpy|"
    r"spark|kafka|rabbitmq|graphql|rest|grpc)\b",
    re.I | re.UNICODE,
)
_TITLE_NOISE_RE = re.compile(r"\s*(için|paket|oluştur|hazırla|yap|aç|ilanı?|pozisyon|başvuru)\s*", re.I | re.UNICODE)


def _extract_job_package_fields(text: str) -> dict:
    title = ""
    title_pat = re.compile(
        r"([A-Za-zÇŞÜÖĞİçşüöğı][A-Za-zÇŞÜÖĞİçşüöğı0-9 /#+\-\.]{2,50}?)\s+"
        r"(?:için\s+)?(?:ilan\s+paketi|başvuru\s+paketi|iş\s+ilan[ıi]|ilan[ıi]?\s+oluştur|paket\s+oluştur)",
        re.I | re.UNICODE,
    )
    m = title_pat.search(text)
    if m:
        raw = _TITLE_NOISE_RE.sub(" ", m.group(1)).strip()
        if len(raw) >= 3:
            title = raw

    seniority_m = _SENIORITY_RE.search(text)
    seniority = _SENIORITY_MAP.get((seniority_m.group(1).lower().strip() if seniority_m else ""), "")
    work_mode_m = _WORK_MODE_RE.search(text)
    work_mode = _WORK_MODE_MAP.get(work_mode_m.group(1).lower() if work_mode_m else "", "hybrid")
    location_m = _LOCATION_RE.search(text)
    location = location_m.group(1).capitalize() if location_m else ""
    years_m = _YEARS_EXP_RE.search(text)
    years_exp = int(years_m.group(1)) if years_m else 0
    skills = sorted({x.group(1).lower() for x in _PKG_SKILL_RE.finditer(text)})

    return {
        "title": title,
        "seniority": seniority,
        "work_mode": work_mode,
        "location": location,
        "years_experience": years_exp,
        "required_skills": skills,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# CONVERSATIONAL PATH — direct answers, no n8n, no budget (except profile_update)
# ═══════════════════════════════════════════════════════════════════════════════

def _handle_conversational(
    sub_intent: str,
    user_input: str,
    profile: Any,
    ledger: Any,
    session: HRSessionContext,
    session_id: str,
    recruiter_id: str,
) -> str:
    """
    Route conversational intents to fast, deterministic answers.
    Uses ontology context + recruiter profile — no operational LLM call needed.
    """
    profile_summary = build_profile_summary(profile)

    if sub_intent == "budget_status":
        draft = f"Mevcut bütçe durumunuz:\n{budget_status_block(ledger)}\n\n{action_cost_table()}"
        log_action(recruiter_id, "budget_status", session_id, token_cost=0, token_remaining=ledger.remaining)

    elif sub_intent == "profile_show":
        draft = f"Recruiter profili:\n\n{profile_summary}"
        log_action(recruiter_id, "profile_show", session_id, token_cost=0, token_remaining=ledger.remaining)

    elif sub_intent == "profile_update":
        ok, msg = check_and_deduct(ledger, "profile_update", note=session_id)
        if not ok:
            return msg
        tone_m    = re.search(r"ton[u]?[:=\s]+(\w+)", user_input, re.I)
        strict_m  = re.search(r"(strict|moderate|flexible|katı|orta|esnek)", user_input, re.I)
        size_m    = re.search(r"liste\s*boyutu?[:=\s]*(\d+)", user_input, re.I)
        _sm = {"katı": "strict", "orta": "moderate", "esnek": "flexible"}
        update_preferences(
            profile,
            tone=tone_m.group(1) if tone_m else None,
            strictness=_sm.get(strict_m.group(1).lower(), strict_m.group(1).lower()) if strict_m else None,
            shortlist_size=int(size_m.group(1)) if size_m else None,
        )
        draft = (
            "Profiliniz güncellendi.\n\n"
            f"Güncel profil:\n{build_profile_summary(profile)}\n\n"
            f"{budget_status_block(ledger)}"
        )
        log_action(recruiter_id, "profile_update", session_id,
                   token_cost=TOKEN_ACTION_COSTS["profile_update"],
                   token_remaining=ledger.remaining)

    elif sub_intent == "recruiter_history":
        if profile.decision_history:
            lines = ["Geçmiş kararlarınız:"]
            for d in profile.decision_history[-10:]:
                lines.append(
                    f"  [{d.get('decision','?').upper()}] {d.get('candidate_name','?')} "
                    f"({d.get('req_title','')}) — {d.get('reason','')}"
                )
            draft = "\n".join(lines)
        else:
            draft = "Henüz kaydedilmiş karar geçmişiniz yok."
        log_action(recruiter_id, "recruiter_history", session_id, token_cost=0, token_remaining=ledger.remaining)

    elif sub_intent == "audit_show":
        from src.pipeline.hr.audit_logger import read_audit_tail
        entries = read_audit_tail(recruiter_id, n=15)
        if entries:
            lines = ["Son 15 işlem:"]
            for e in entries:
                lines.append(
                    f"  [{e.get('ts','')[:19]}] {e.get('action','')} "
                    f"— {e.get('token_cost',0)} token — {e.get('result_summary','')}"
                )
            draft = "\n".join(lines)
        else:
            draft = "Henüz audit kaydı yok."
        log_action(recruiter_id, "audit_show", session_id, token_cost=0, token_remaining=ledger.remaining)

    elif sub_intent == "cost_table":
        draft = action_cost_table()
        log_action(recruiter_id, "cost_table", session_id, token_cost=0, token_remaining=ledger.remaining)

    elif sub_intent == "create_job_package":
        # Handled here (conversational) — no n8n automation triggered.
        fields = _extract_job_package_fields(user_input)
        if not fields["seniority"]:
            draft = (
                "İlan paketini oluşturmak için kıdem seviyesini belirtir misiniz?\n\n"
                "Örnek: stajyer, junior, mid-level, senior, lead"
            )
        elif not fields["required_skills"]:
            draft = (
                "İlan paketini oluşturmak için zorunlu teknik yetkinlikleri belirtir misiniz?\n\n"
                "Örnek: Python, SQL, Git"
            )
        else:
            ok, msg = check_and_deduct(ledger, "create_job_package", note=session_id)
            if not ok:
                return msg
            pkg = JobPackage(
                recruiter_id=recruiter_id,
                title=fields["title"] or f"{fields['seniority'].capitalize()} Pozisyonu",
                seniority=fields["seniority"],
                required_skills=fields["required_skills"],
                work_mode=fields["work_mode"],
                location=fields["location"],
                years_experience=fields["years_experience"],
                source="natural_language",
                status="active",
            )
            save_package(recruiter_id, pkg)
            log_action(recruiter_id, "create_job_package", session_id,
                       token_cost=TOKEN_ACTION_COSTS["create_job_package"],
                       token_remaining=ledger.remaining,
                       result_summary=f"{pkg.title} [{pkg.seniority}]")
            mode_label = {"onsite": "Ofis", "remote": "Uzaktan", "hybrid": "Hibrit", "any": "Fark etmez"}.get(pkg.work_mode, pkg.work_mode)
            draft = (
                f"İlan paketi oluşturuldu.\n\n"
                f"Başlık               : {pkg.title}\n"
                f"Kıdem                : {pkg.seniority}\n"
                f"Zorunlu yetkinlikler : {', '.join(pkg.required_skills)}\n"
                f"Çalışma modeli       : {mode_label}\n"
                f"Konum                : {pkg.location or 'Belirtilmedi'}\n"
                f"Deneyim              : {f'{pkg.years_experience}+ yıl' if pkg.years_experience else 'Belirtilmedi'}\n"
                f"Paket ID             : {pkg.package_id}\n\n"
                "Bu paket aktif olarak kaydedildi. "
                "Özgeçmişleri bu pakete göre değerlendirmek için paketi seçin."
            )

    else:
        # policy_query or general — LLM with policy-focused prompt (no evaluation framing)
        print(f"DEBUG: ENTERED _handle_conversational sub_intent={sub_intent!r}", flush=True)
        print("DEBUG: POLICY_QUERY_HANDLER_SELECTED", flush=True)
        ok, msg = check_and_deduct(ledger, "explanation", note=session_id)
        if not ok:
            return msg
        session_ctx  = f"Önceki işlem: {session.last_action}" if session.last_action else ""
        ontology_ctx = build_policy_context()
        messages = _agent.build_policy_prompt(
            user_input, profile_summary, ontology_ctx, session_ctx, budget_status_block(ledger)
        )
        raw_draft = _llm(messages)
        print(f"DEBUG: POLICY_LLM_RAW_LEN={len(raw_draft)}", flush=True)
        print(f"DEBUG: POLICY_LLM_RAW_PREVIEW={raw_draft[:300]!r}", flush=True)
        draft, _ = _gate_pass_policy(raw_draft)
        log_action(recruiter_id, sub_intent, session_id,
                   token_cost=TOKEN_ACTION_COSTS["explanation"],
                   token_remaining=ledger.remaining,
                   result_summary=draft[:100])

    return draft


# ── Phase C: footprint-informed personalization ──────────────────────────────
#
# Reads the recruiter's own deterministic footprint summary (B.1 + B.2.3) and
# converts it into short, factual Turkish prompt-context blocks. Injection is
# OPTIONAL and additive: prompt builders default footprint_context="" and
# behave exactly as before when this returns empty/fallback text. This NEVER
# triggers automation, never changes scoring, never advances ATS stages — it
# only adjusts wording/emphasis of LLM-generated text. See
# footprint_personalization.py for the guardrails (low-confidence fallback,
# mandatory transparency note, no protected-attribute language).
def _safe_footprint_context(recruiter_id: str):
    try:
        return build_personalization_context(recruiter_id)
    except Exception as exc:  # pragma: no cover — defensive, never blocks the request
        print(f"DEBUG: FOOTPRINT_PERSONALIZATION_FAILED error={exc!r}", flush=True)
        from src.pipeline.hr.footprint_personalization import (
            FootprintPersonalizationContext,
            FOOTPRINT_LOW_CONFIDENCE_NOTE_TR,
        )
        return FootprintPersonalizationContext(
            cv_evaluation_note=FOOTPRINT_LOW_CONFIDENCE_NOTE_TR,
            interview_note=FOOTPRINT_LOW_CONFIDENCE_NOTE_TR,
            outreach_note=FOOTPRINT_LOW_CONFIDENCE_NOTE_TR,
            decision_confidence="low",
            interview_confidence="low",
            communication_confidence="low",
        )


# ═══════════════════════════════════════════════════════════════════════════════
# OPERATIONAL PATH — LLM processing + n8n tool triggering
# ═══════════════════════════════════════════════════════════════════════════════

def _handle_operational(
    sub_intent: str,
    n8n_actions: list[str],
    user_input: str,
    profile: Any,
    ledger: Any,
    session: HRSessionContext,
    session_id: str,
    recruiter_id: str,
) -> tuple[str, list[str]]:
    """
    Handle operational intents:
      1. Budget check + deduct.
      2. Call HRAgent prompt builder → LLM.
      3. C1 + C4 gates.
      4. Return (draft, confirmed_n8n_actions).

    n8n_actions come from the LLM classifier and are validated against
    INTENT_AUTOMATION_MAP before firing.
    """
    profile_summary = build_profile_summary(profile)

    # ── CV analysis ───────────────────────────────────────────────────────────
    if sub_intent == "cv_analyze":
        ok, msg = check_and_deduct(ledger, "cv_parse", note=session_id)
        if not ok:
            return msg, []
        _fp = _safe_footprint_context(recruiter_id)
        messages = _agent.build_cv_analysis_prompt(
            user_input, profile_summary, budget_status_block(ledger),
            footprint_context=_fp.cv_evaluation_note,
        )
        draft, _ = _gate_pass(_llm(messages))
        log_action(recruiter_id, "cv_analyze", session_id,
                   token_cost=TOKEN_ACTION_COSTS["cv_parse"],
                   token_remaining=ledger.remaining, result_summary=draft[:100])

    # ── Job posting analysis ───────────────────────────────────────────────────
    elif sub_intent == "req_parse":
        ok, msg = check_and_deduct(ledger, "req_parse", note=session_id)
        if not ok:
            return msg, []
        req_summary = (
            f"Başlık: {session.current_req.title}, "
            f"Gerekli: {', '.join(session.current_req.required_skills)}"
        ) if session.current_req else "Mesajdaki ilan bilgilerini kullan."
        messages = _agent.build_match_prompt(user_input, req_summary, profile_summary, budget_status_block(ledger))
        draft, _ = _gate_pass(_llm(messages))
        log_action(recruiter_id, "req_parse", session_id,
                   token_cost=TOKEN_ACTION_COSTS["req_parse"],
                   token_remaining=ledger.remaining, result_summary=draft[:100])

    # ── Candidate–position match ───────────────────────────────────────────────
    elif sub_intent == "candidate_match":
        ok, msg = check_and_deduct(ledger, "candidate_match", note=session_id)
        if not ok:
            return msg, []
        req_summary = (
            f"Başlık: {session.current_req.title}, "
            f"Gerekli: {', '.join(session.current_req.required_skills)}, "
            f"Kıdem: {session.current_req.seniority}"
        ) if session.current_req else "Aktif iş ilanı yok — mesajdaki bilgilere göre değerlendir."
        _fp = _safe_footprint_context(recruiter_id)
        messages = _agent.build_match_prompt(
            user_input, req_summary, profile_summary, budget_status_block(ledger),
            footprint_context=_fp.cv_evaluation_note,
        )
        draft, _ = _gate_pass(_llm(messages))
        log_action(recruiter_id, "candidate_match", session_id,
                   token_cost=TOKEN_ACTION_COSTS["candidate_match"],
                   token_remaining=ledger.remaining, result_summary=draft[:100])

    # ── Shortlist ──────────────────────────────────────────────────────────────
    elif sub_intent == "shortlist":
        size_m = re.search(r"(\d+)\s*aday", user_input, re.I)
        size = int(size_m.group(1)) if size_m else profile.shortlist_size
        action = "shortlist_10" if size > 5 else "shortlist_5"
        ok, msg = check_and_deduct(ledger, action, note=session_id)
        if not ok:
            return msg, []
        req_summary = (
            f"Başlık: {session.current_req.title}, "
            f"Gerekli: {', '.join(session.current_req.required_skills)}, "
            f"Kıdem: {session.current_req.seniority}"
        ) if session.current_req else "İlan bilgisi yok — mesajdaki adayları değerlendir."
        messages = _agent.build_shortlist_prompt(
            user_input, req_summary, profile_summary, size, budget_status_block(ledger)
        )
        draft, _ = _gate_pass(_llm(messages))
        log_action(recruiter_id, action, session_id,
                   token_cost=TOKEN_ACTION_COSTS[action],
                   token_remaining=ledger.remaining, result_summary=draft[:100])

    # ── Interview questions ────────────────────────────────────────────────────
    elif sub_intent == "interview_questions":
        ok, msg = check_and_deduct(ledger, "interview_questions", note=session_id)
        if not ok:
            return msg, []
        req_summary = (
            f"Başlık: {session.current_req.title}, "
            f"Gerekli: {', '.join(session.current_req.required_skills)}"
        ) if session.current_req else "İlan bilgisi yok — mesajdaki pozisyon bilgilerini kullan."
        _fp = _safe_footprint_context(recruiter_id)
        messages = _agent.build_interview_prompt(
            candidate_summary=user_input,
            requisition_summary=req_summary,
            missing_skills=[],
            profile_summary=profile_summary,
            budget_block=budget_status_block(ledger),
            footprint_context=_fp.interview_note,
        )
        draft, _ = _gate_pass(_llm(messages))
        log_action(recruiter_id, "interview_questions", session_id,
                   token_cost=TOKEN_ACTION_COSTS["interview_questions"],
                   token_remaining=ledger.remaining, result_summary=draft[:100])

    # ── Schedule interview ─────────────────────────────────────────────────────
    elif sub_intent == "schedule_interview":
        int_start, _ = _parse_interview_datetime(user_input)
        if int_start:
            draft = (
                "Görüşme planı talebi alındı.\n\n"
                f"Tarih ve saat: {int_start[:10]} {int_start[11:16]} (İstanbul saati)\n\n"
                "Takvim etkinliği Google Calendar'a iletilecek."
            )
        else:
            draft = (
                "Görüşme planı talebi alındı. Takvim etkinliği için tarih ve saat bilgisi gerekli.\n"
                "Lütfen şu formatta belirtin:\n"
                "Örnek: '30 Nisan 2026 saat 14:00 için görüşme planla.'"
            )
            n8n_actions = []  # can't schedule without date/time
        log_action(recruiter_id, "schedule_interview", session_id,
                   token_cost=0, token_remaining=ledger.remaining)

    # ── Outreach draft ─────────────────────────────────────────────────────────
    elif sub_intent == "outreach_draft":
        ok, msg = check_and_deduct(ledger, "outreach_draft", note=session_id)
        if not ok:
            return msg, []
        req_summary = (
            f"Başlık: {session.current_req.title}"
        ) if session.current_req else "Pozisyon bilgisi yok — mesajdaki bilgilere göre yaz."
        _fp = _safe_footprint_context(recruiter_id)
        messages = _agent.build_outreach_prompt(
            candidate_summary=user_input,
            requisition_summary=req_summary,
            profile_summary=profile_summary,
            tone=profile.tone_preference,
            language=profile.language_preference,
            budget_block=budget_status_block(ledger),
            footprint_context=_fp.outreach_note,
        )
        draft, _ = _gate_pass(_llm(messages))
        log_action(recruiter_id, "outreach_draft", session_id,
                   token_cost=TOKEN_ACTION_COSTS["outreach_draft"],
                   token_remaining=ledger.remaining, result_summary=draft[:100])

    # ── CV-context interview questions ─────────────────────────────────────────
    # Triggered deterministically when the recruiter asks for interview questions
    # while a CV is active in the session.  Fully isolated route:
    #   - _INTERVIEW_PACK_SYSTEM_PROMPT  (no evaluation/decision language)
    #   - temperature=0.3                (less hallucination, tighter format)
    #   - _gate_pass_interview           (strips eval remnants, normalises headings)
    #   - n8n_actions = []               (never triggers automation)
    elif sub_intent == "cv_interview_questions":
        print("DEBUG: CV_INTERVIEW_QUESTIONS_HANDLER_SELECTED", flush=True)
        ok, msg = check_and_deduct(ledger, "interview_questions", note=session_id)
        if not ok:
            return msg, []
        messages = _agent.build_cv_interview_prompt(
            cv_and_question=user_input,
            profile_summary=profile_summary,
            budget_block=budget_status_block(ledger),
        )
        raw = _llm(messages, temperature=0.3)
        print(
            f"DEBUG: CV_INTERVIEW_RAW_LEN={len(raw)} PREVIEW={raw[:200]!r}",
            flush=True,
        )
        draft, _ = _gate_pass_interview(raw)
        log_action(recruiter_id, "cv_interview_questions", session_id,
                   token_cost=TOKEN_ACTION_COSTS["interview_questions"],
                   token_remaining=ledger.remaining, result_summary=draft[:100])
        n8n_actions = []   # never trigger n8n for this sub-intent

    # ── Missing skills ─────────────────────────────────────────────────────────
    elif sub_intent == "missing_skills":
        ok, msg = check_and_deduct(ledger, "explanation", note=session_id)
        if not ok:
            return msg, []
        req_summary = (
            f"Gerekli yetkinlikler: {', '.join(session.current_req.required_skills)}"
        ) if session.current_req else "İlan bilgisi yok — mesajdaki ilan bilgilerini kullan."
        messages = _agent.build_missing_skills_prompt(
            candidate_summary=user_input,
            requisition_summary=req_summary,
            profile_summary=profile_summary,
            budget_block=budget_status_block(ledger),
        )
        draft, _ = _gate_pass(_llm(messages))
        log_action(recruiter_id, "missing_skills", session_id,
                   token_cost=TOKEN_ACTION_COSTS["explanation"],
                   token_remaining=ledger.remaining, result_summary=draft[:100])

    else:
        # Unknown operational intent — treat as general and let LLM answer
        ok, msg = check_and_deduct(ledger, "explanation", note=session_id)
        if not ok:
            return msg, []
        ontology_ctx = build_recruitment_context()
        messages = _agent.build_general_prompt(
            user_input, profile_summary, "", budget_status_block(ledger), ontology_ctx
        )
        draft, _ = _gate_pass(_llm(messages))
        log_action(recruiter_id, sub_intent, session_id,
                   token_cost=TOKEN_ACTION_COSTS["explanation"],
                   token_remaining=ledger.remaining, result_summary=draft[:100])
        n8n_actions = []

    # Validate n8n_actions against allowed set for this intent
    allowed = set(INTENT_AUTOMATION_MAP.get(sub_intent, []))
    confirmed_actions = [a for a in n8n_actions if a in allowed]
    return draft, confirmed_actions


# ── n8n dispatch helper ───────────────────────────────────────────────────────

def _dispatch_n8n(
    *,
    sub_intent: str,
    n8n_actions: list[str],
    draft: str,
    user_input: str,
    recruiter_id: str,
    tenant_id: str = "demo-company",
    tenant_n8n_config: "dict | None" = None,
    session_id: str,
    session: HRSessionContext,
    ledger: Any,
    attachment_meta: dict | None = None,
) -> None:
    """Fire n8n webhooks in background daemon threads (fire-and-forget).
    tenant_n8n_config is passed to trigger_all so per-tenant webhooks are used.
    """
    if not n8n_actions:
        return

    # Build a minimal HRStructuredResponse so build_payloads can construct payloads
    score = _extract_score(draft)
    candidate_name = _line_value(draft, [r"ad soyad\s*[:\-]\s*(.+)", r"aday(?:\s*adı)?\s*[:\-]\s*(.+)"]) or ""
    decision = _line_value(draft, [r"karar\s*[:\-]\s*(Önerilir|Şartlı Önerilir|Önerilmez)", r"\b(Önerilir|Şartlı Önerilir|Önerilmez)\b"]) or ""
    job_title = (session.current_req.title if session.current_req else "") or "Belirtilmedi"

    # interview scheduling fields
    int_start, int_end, cal_status = "", "", ""
    if "create_calendar_event" in n8n_actions:
        int_start, int_end = _parse_interview_datetime(user_input)
        cal_status = "scheduled" if int_start else "needs_schedule_details"

    # Enrich extra fields with attachment metadata for candidate_intake action
    _extra: dict = {}
    if attachment_meta and "candidate_intake" in n8n_actions:
        _extra["attachment_filename"]   = attachment_meta.get("filename", "")
        _extra["attachment_format"]     = attachment_meta.get("format", "")
        _extra["attachment_chars"]      = attachment_meta.get("chars", 0)
        _gh_urls = attachment_meta.get("github_urls", [])
        _li_urls = attachment_meta.get("linkedin_urls", [])
        if _gh_urls:
            _extra["github_url"] = _gh_urls[0]
        if _li_urls:
            _extra["linkedin_url"] = _li_urls[0]

    structured = HRStructuredResponse(
        intent=sub_intent,
        decision=decision,
        candidate_name=candidate_name,
        job_title=job_title,
        score=score,
        strengths=_split_list(_line_value(draft, [r"g[üu]çl[üu] y[öo]nler\s*[:\-]\s*(.+)"])),
        missing_skills=_split_list(_line_value(draft, [r"eksik yetkinlikler\s*[:\-]\s*(.+)"])),
        risks=_line_value(draft, [r"risk analizi\s*[:\-]\s*(.+)"]),
        shortlist_status="oluşturuldu" if sub_intent == "shortlist" else "",
        automation_targets=n8n_actions,
        recommended_actions=n8n_actions,
        follow_up_actions=n8n_actions,
        should_trigger_automation=True,
        recruiter_summary=draft[:240],
        token_cost=0,
        remaining_budget=ledger.remaining,
        text_response=draft,
        interview_start=int_start,
        interview_end=int_end,
        calendar_status=cal_status,
    )
    payloads = build_payloads(structured=structured, recruiter_id=recruiter_id, session_id=session_id)
    # Stamp every payload with tenant identity for the webhook receiver
    for _p in payloads:
        _p.extra = {
            "tenant_id":   tenant_id,
            **(_p.extra or {}),
        }
        # Expose tenant_id / company_name as top-level payload attributes
        object.__setattr__(_p, "tenant_id",    tenant_id)   if not hasattr(_p, "tenant_id")    else None  # noqa: E501
        object.__setattr__(_p, "company_name", "")          if not hasattr(_p, "company_name")  else None  # noqa: E501
    # Enrich candidate_intake payloads with attachment metadata (filename, github_url, …)
    if _extra:
        for _p in payloads:
            if _p.action_type == "candidate_intake":
                _p.extra = {**_p.extra, **_extra}
    if not payloads:
        return

    try:
        trigger_all(payloads, tenant_n8n_config=tenant_n8n_config)
        log_action(
            recruiter_id, "automation_dispatch", session_id,
            token_cost=0, token_remaining=ledger.remaining,
            details={"intent": sub_intent, "actions": [p.action_type for p in payloads]},
            result_summary="n8n webhook tetikleme kuyruğa alındı",
        )
    except Exception as exc:
        log_action(
            recruiter_id, "automation_dispatch_failed", session_id,
            token_cost=0, token_remaining=ledger.remaining,
            details={"intent": sub_intent, "error": str(exc)},
            result_summary="n8n webhook tetikleme başarısız",
        )
        logger.warning("HR automation dispatch failed: %s", exc)


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════

def run_hr_pipeline(task: AgentTask) -> AgentResponse:
    """
    Agentic HR recruitment pipeline.

    Flow:
      0. Scope guard (regex, no LLM, no cost)
      1. LLM intent classification → {intent_type, sub_intent, n8n_actions}
      2. Route: conversational → direct answer | operational → handler + n8n
      3. C1 + C4 gates (already applied inside each handler)
      4. Audit log
      5. Emit AgentResponse
    """
    user_input        = task.masked_input
    session_id        = task.session_id or "hr-default"
    attachment_meta   = task.metadata.get("attachment_meta") or {}
    ats_candidate_id  = task.metadata.get("ats_candidate_id", "")

    if attachment_meta:
        _fn    = attachment_meta.get("filename", "")
        _chars = attachment_meta.get("chars", 0)
        _fmt   = attachment_meta.get("format", "?")
        if _fn:
            print(f"DEBUG: HR_ATTACHMENT_DETECTED filename={_fn!r} fmt={_fmt!r} chars={_chars}", flush=True)
        else:
            print(f"DEBUG: HR_ATTACHMENT_DETECTED fmt={_fmt!r} chars={_chars}", flush=True)

    # ── Stage 0: Scope guard ──────────────────────────────────────────────────
    if _is_out_of_scope(user_input):
        return AgentResponse(
            task_id=task.task_id,
            agent_role=AgentRole.HR_AGENT,
            draft=_SCOPE_REJECTION_MESSAGE,
            status=TaskStatus.COMPLETED,
            metadata={"intent_type": "out_of_scope", "sub_intent": "out_of_scope", "scope_rejected": True},
        )

    recruiter_id  = task.metadata.get("recruiter_id") or f"recruiter-{session_id[:8]}"
    no_automation = bool(task.metadata.get("no_automation", False))
    profile  = load_profile(recruiter_id)
    ledger   = load_ledger(recruiter_id)
    session  = _get_or_create_session(session_id, recruiter_id)
    session.conversation_turns += 1

    # Resolve tenant — JWT path sets tenant_id in metadata; fallback to store lookup
    from src.pipeline.hr.tenant_store import tenant_for_recruiter, load_tenant  # noqa: PLC0415
    _tenant_id: str = (
        task.metadata.get("tenant_id") or tenant_for_recruiter(recruiter_id)
    )
    _tenant_n8n_config: dict = load_tenant(_tenant_id).n8n_config

    # ── Stage 1: Intent classification ───────────────────────────────────────
    #
    # Priority order (highest to lowest):
    #   1. sub_intent_override in task metadata (set by hr_router for CV follow-ups)
    #   2. Deterministic policy pre-check (no LLM cost)
    #   3. LLM intent classifier
    sub_intent_override = task.metadata.get("sub_intent_override", "")
    if sub_intent_override:
        intent_type = "operational"
        sub_intent  = sub_intent_override
        n8n_actions = list(INTENT_AUTOMATION_MAP.get(sub_intent, []))
        reasoning   = f"metadata-override:{sub_intent_override}"
        print(f"DEBUG: CV_FOLLOWUP_INTENT='{sub_intent_override}'", flush=True)
    elif _POLICY_QUERY_RE.search(user_input) and not _HAS_CANDIDATE_DATA_RE.search(user_input):
        intent_type = "conversational"
        sub_intent  = "policy_query"
        n8n_actions = []
        reasoning   = "deterministic-policy-pre-check"
    else:
        classification = _llm_classify_intent(user_input)
        intent_type  = classification["intent_type"]   # "conversational" | "operational"
        sub_intent   = classification["sub_intent"]
        n8n_actions  = classification["n8n_actions"]   # [] for conversational
        reasoning    = classification.get("reasoning", "")

    print(
        f"DEBUG: HR_INTENT_CLASSIFIED intent_type={intent_type!r} sub_intent={sub_intent!r} reasoning={reasoning!r}",
        flush=True,
    )

    logger.info(
        "HR agentic router  session=%s recruiter=%s intent_type=%s sub_intent=%s n8n=%s reasoning=%s",
        session_id, recruiter_id, intent_type, sub_intent, n8n_actions, reasoning,
    )

    # ── Stage 2: Route ────────────────────────────────────────────────────────

    _n8n_skipped = False
    _ats_score_result: dict = {}
    _supervisor_blocked_actions: list[str] = []

    if intent_type == "conversational":
        draft = _handle_conversational(
            sub_intent=sub_intent,
            user_input=user_input,
            profile=profile,
            ledger=ledger,
            session=session,
            session_id=session_id,
            recruiter_id=recruiter_id,
        )
        triggered_actions: list[str] = []

    else:  # operational
        draft, triggered_actions = _handle_operational(
            sub_intent=sub_intent,
            n8n_actions=n8n_actions,
            user_input=user_input,
            profile=profile,
            ledger=ledger,
            session=session,
            session_id=session_id,
            recruiter_id=recruiter_id,
        )

        # ── Footprint (B.2.2): raw communication-event capture ────────────────
        # Fires whenever an outreach draft is produced. Records only observable
        # facts about the produced message (length + presence/absence of
        # content markers) — never an inferred tone. Tone/style classification
        # is computed later, deterministically, by footprint_engine.
        if sub_intent == "outreach_draft":
            _comm_job_title = session.current_req.title if session.current_req else ""
            _comm_job_id = session.current_req.req_id if session.current_req else ""
            _comm_cand_rec = (
                _ats_get_candidate(ats_candidate_id, tenant_id=_tenant_id)
                if ats_candidate_id else None
            )
            _comm_cand_name = (
                (_comm_cand_rec or {}).get("name", "")
                or _line_value(user_input, [r"ad[ıi]?\s*soyad[ıi]?\s*[:\-]\s*(.+)",
                                            r"aday(?:\s*ad[ıi]?)?\s*[:\-]\s*(.+)"])
            )
            _comm_score = float(((_comm_cand_rec or {}).get("scores") or {}).get("final_score", 0.0))
            log_communication_event(
                recruiter_id,
                candidate_id=ats_candidate_id,
                candidate_name=_comm_cand_name,
                job_id=_comm_job_id,
                job_title=_comm_job_title,
                email_type="outreach",
                email_length=len(draft),
                contains_greeting=bool(_COMM_GREETING_RE.search(draft)),
                contains_next_steps=bool(_COMM_NEXT_STEPS_RE.search(draft)),
                contains_schedule=bool(_COMM_SCHEDULE_RE.search(draft)),
                contains_feedback=bool(_COMM_FEEDBACK_RE.search(draft)),
                candidate_score=_comm_score,
            )

        # ── Footprint (B.2.2): raw interview-event capture ────────────────────
        # Fires whenever an interview-question draft is produced (both the
        # requisition-context and CV-context routes). Records the literal
        # generated question list — technical/behavioral/STAR ratios are
        # computed later by footprint_engine from this raw list, never here.
        if sub_intent in ("interview_questions", "cv_interview_questions"):
            _iv_job_title = session.current_req.title if session.current_req else ""
            _iv_job_id = session.current_req.req_id if session.current_req else ""
            _iv_cand_rec = (
                _ats_get_candidate(ats_candidate_id, tenant_id=_tenant_id)
                if ats_candidate_id else None
            )
            _iv_score = float(((_iv_cand_rec or {}).get("scores") or {}).get("final_score", 0.0))
            log_interview_event(
                recruiter_id,
                candidate_id=ats_candidate_id,
                job_id=_iv_job_id,
                job_title=_iv_job_title,
                generated_questions=_extract_questions_from_draft(draft),
                candidate_score=_iv_score,
            )

        # ── ATS: Score candidate after cv_analyze ─────────────────────────────
        if sub_intent == "cv_analyze" and ats_candidate_id:
            _candidate_record = _ats_get_candidate(ats_candidate_id, tenant_id=_tenant_id)
            if _candidate_record:
                _sr = _ats_score_candidate(
                    cv_text=user_input,      # combined CV + question text
                    job_title="",
                    candidate_name=_candidate_record.get("name", ""),
                    candidate_email=_candidate_record.get("email", ""),
                )
                _ats_update_candidate(
                    ats_candidate_id,
                    tenant_id=_tenant_id,
                    stage="ai_screening",
                    scores={
                        "technical_score":     _sr.technical_score,
                        "experience_score":    _sr.experience_score,
                        "role_fit_score":      _sr.role_fit_score,
                        "communication_score": _sr.communication_score,
                        "project_score":       _sr.project_score,
                        "github_score":        _sr.github_score,
                        "final_score":         _sr.final_score,
                    },
                    decision=_sr.decision,
                    scoring_reasoning=_sr.reasoning,
                    missing_information=_sr.missing_information,
                )
                _ats_score_result = {
                    "final_score":    _sr.final_score,
                    "decision":       _sr.decision,
                    "technical":      _sr.technical_score,
                    "experience":     _sr.experience_score,
                    "role_fit":       _sr.role_fit_score,
                    "project":        _sr.project_score,
                    "github":         _sr.github_score,
                    "communication":  _sr.communication_score,
                }
                print(
                    f"DEBUG: ATS_SCORED candidate_id={ats_candidate_id!r}"
                    f" final={_sr.final_score} decision={_sr.decision!r}",
                    flush=True,
                )

        # ── ATS: Supervisor gate before send_outreach_email ───────────────────
        if "send_outreach_email" in triggered_actions and ats_candidate_id:
            _cand_rec = _ats_get_candidate(ats_candidate_id, tenant_id=_tenant_id)
            if _cand_rec:
                _sv = _SupervisorAgent().check(
                    candidate=_cand_rec,
                    email_draft=draft,
                    action_type="send_outreach_email",
                )
                _ats_update_candidate(
                    ats_candidate_id,
                    tenant_id=_tenant_id,
                    supervisor_status="approved" if _sv.approved else "blocked",
                    supervisor_issues=_sv.issues,
                )
                if not _sv.approved:
                    triggered_actions = [a for a in triggered_actions if a != "send_outreach_email"]
                    _supervisor_blocked_actions.append("send_outreach_email")
                    _issue_lines = "\n".join(f"• {i}" for i in _sv.issues)
                    draft = (
                        f"{draft}\n\n"
                        f"---\n"
                        f"⚠️ **Supervisor Kontrolü — E-posta GÖNDERİLMEDİ** "
                        f"(Risk: {_sv.risk_level})\n\n"
                        f"Tespit edilen sorunlar:\n{_issue_lines}"
                    )
                    print(
                        f"DEBUG: SUPERVISOR_BLOCKED candidate_id={ats_candidate_id!r}"
                        f" issues={_sv.issues!r}",
                        flush=True,
                    )
                else:
                    _ats_update_candidate(ats_candidate_id, tenant_id=_tenant_id, email_status="sent")
                    print(
                        f"DEBUG: SUPERVISOR_APPROVED candidate_id={ats_candidate_id!r}",
                        flush=True,
                    )

        # ── Fire n8n webhooks (async, fire-and-forget) ────────────────────────
        if triggered_actions and _n8n_enabled():
            if no_automation:
                _n8n_skipped = True
                print(
                    f"DEBUG: N8N_SKIPPED reason='no_automation_flag'"
                    f" session={session_id!r} sub_intent={sub_intent!r}",
                    flush=True,
                )
            else:
                _dispatch_n8n(
                    sub_intent=sub_intent,
                    n8n_actions=triggered_actions,
                    draft=draft,
                    user_input=user_input,
                    recruiter_id=recruiter_id,
                    tenant_id=_tenant_id,
                    tenant_n8n_config=_tenant_n8n_config,
                    session_id=session_id,
                    session=session,
                    ledger=ledger,
                    attachment_meta=attachment_meta if attachment_meta else None,
                )

    session.last_action = sub_intent

    return AgentResponse(
        task_id=task.task_id,
        agent_role=AgentRole.HR_AGENT,
        draft=draft,
        status=TaskStatus.COMPLETED,
        metadata={
            "intent_type":           intent_type,
            "sub_intent":            sub_intent,
            "recruiter_id":          recruiter_id,
            "token_remaining":       ledger.remaining,
            "n8n_triggered":         [] if _n8n_skipped else triggered_actions,
            "n8n_skipped":           _n8n_skipped,
            "n8n_enabled":           _n8n_enabled(),
            "classifier":            "llm" if reasoning != "regex-fallback" else "regex-fallback",
            "ats_candidate_id":      ats_candidate_id,
            "ats_score":             _ats_score_result,
            "supervisor_blocked":    _supervisor_blocked_actions,
        },
    )
