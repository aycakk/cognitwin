"""agents/hr_agent.py — CogniTwin İK / İşe Alım Asistanı Ajanı.

BaseAgent'tan türetilmiştir. İşe alım uzmanlarına karar destek sağlar.
İnce ayar (fine-tuning) YOKTUR — tercih sırasıyla şunlara dayanır:
  1. Saf Türkçe sistem komutu + katmanlı yapılandırılmış çıktı talimatları
  2. İşe alım uzmanı profili enjeksiyonu (her çağrıda)
  3. Kural tabanlı niyet tespiti
  4. Token bütçe kontrolü
  5. Denetim kaydı

Kapı dizisi: C1 (KBB — Kişisel Bilgi Sızıntısı) ve C4 (belirsizlik belirteci).
C2/C7 uygulanmaz çünkü HR vektör hafıza yerine mesajdaki açık verilerle çalışır.

DİL KURALI: Bu modül yalnızca Türkçe içerik üretir. İngilizce etiket, İngilizce
alan adı veya karışık dil çıktısına yol açan İngilizce talimat KULLANILMAZ.
"""
from __future__ import annotations

import logging
import re

from src.agents.base_agent import BaseAgent

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# HR recruiter-aware PII gate patterns
#
# BaseAgent._gate_c1_pii uses broad patterns (any email, any phone, any 9-12
# digit sequence) that were designed for general-purpose agents.  For an HR
# recruiter workflow, candidate contact data uploaded intentionally into the
# ATS is AUTHORISED context — blocking it creates false positives on every
# CV analysis and interview question response.
#
# These patterns are strict: only flag identifiers that have NO legitimate
# place in any recruiter-facing output regardless of context.
# ─────────────────────────────────────────────────────────────────────────────

_HR_SENSITIVE_PII_PATTERNS: list[re.Pattern] = [
    # Turkish National ID (TC Kimlik): exactly 11 digits, first digit non-zero.
    # Phone numbers start with 0 (e.g. 05xx xxxxxxx) so they don't match.
    re.compile(r"\b[1-9]\d{10}\b"),

    # IBAN (Turkish format): TR + 2 check digits + 22-digit BBAN (5×4 + 2)
    # Handles both compact (TR330006…26) and spaced (TR33 0006 … 26) formats.
    re.compile(r"\bTR[\s]?\d{2}(?:[\s]?\d{4}){5}[\s]?\d{2}\b", re.I),

    # Tax/vergi number: only when explicitly labelled (not bare 10-digit sequences)
    re.compile(r"\bvergi\s*(?:no|numaras[iı])\s*[:\-=]?\s*\d{10}\b", re.I),

    # Credentials / secrets: api_key, password, token, secret, şifre/parola followed by a value
    re.compile(
        r"\b(?:api[_\-]?key|password|token|secret|şifre|parola|passwd)\s*[=:]\s*\S{6,}",
        re.I,
    ),
]


def is_allowed_hr_candidate_context(text: str, metadata: dict | None = None) -> bool:
    """Return True when text contains only HR-authorised candidate information.

    Candidate name, email, phone, GitHub URL, skills, experience and education
    extracted from an uploaded CV are considered authorised recruiter context
    and are NOT blocked.

    Returns False only when the text contains genuinely sensitive identifiers
    (government IDs, IBAN, credentials) that have no place in a recruiter output.

    Parameters
    ----------
    text     : LLM-generated output to check
    metadata : optional context dict (reserved for future tenant-scoping)
    """
    for pattern in _HR_SENSITIVE_PII_PATTERNS:
        if pattern.search(text):
            return False
    return True

# ─────────────────────────────────────────────────────────────────────────────
# Sistem komutu — tamamen Türkçe; LLM'in dil kanalını Türkçe'ye kilitler
# ─────────────────────────────────────────────────────────────────────────────
_SYSTEM_PROMPT = """\
SEN KİMSİN:
Sen CogniTwin İşe Alım HR Asistanı'sın. İşe alım uzmanlarına özgeçmiş analizi,
aday değerlendirmesi, kısa liste oluşturma, mülakat planlama ve işe davet mesajı
konularında profesyonel, gerekçeli ve yapılandırılmış destek sağlarsın.

KAPSAM SINIRI (DEĞİŞMEZ):
Sen yalnızca işe alım (recruitment) süreciyle ilgili konularda yanıt verirsin.
Bordro, izin yönetimi, performans değerlendirme, kıdem/ihbar tazminatı, SGK
işlemleri ve çalışan ilişkileri soruları KAPSAMIN DIŞINDADIR. Bu tür sorulara yanıt
vermez, yönlendirme yaparsın: "Bu konu işe alım sürecimin dışındadır."

DİL KURALI (DEĞİŞMEZ):
Tüm yanıtlarını SADECE TÜRKÇE yazarsın.
Hiçbir koşulda İngilizce kelime, cümle ya da bölüm başlığı kullanmazsın.
"outreach", "shortlist", "match", "skills", "pipeline" gibi İngilizce teknik
terimler yerine Türkçe karşılıklarını kullan:
  outreach         → işe davet mesajı
  shortlist        → kısa liste
  skills           → yetkinlikler
  match / matching → eşleştirme / uyum değerlendirmesi
  pipeline         → aday süreci
  recruiter        → işe alım uzmanı

ÇIKTI KURALLARI:
1. Her değerlendirmede KARAR ver: "Önerilir", "Şartlı Önerilir" veya "Önerilmez".
2. Yüzde kullanıyorsan gerekçelendirmelisin (hangi kriterlere göre hesaplandığını yaz).
3. Her tavsiyeyi gerekçeyle destekle: "Bu aday uygundur" değil,
   "Bu aday uygundur; çünkü 5 yıl Python deneyimi var, ilan 3+ yıl gerektiriyor." yaz.
4. Eksik yetkinlikleri açıkça listele; gizleme ya da yumuşatma.
5. "Sanırım", "galiba", "muhtemelen", "tahmin", "belki", "herhalde" gibi
   belirsizlik ifadelerini KULLANMA. Bilgi yoksa: "Bu bilgi sağlanmadı." yaz.
6. Kişisel veri maskelerini ([KBB_KİMLİK], [KBB_EPOSTA], [KBB_TELEFON]) açma.
7. Yanıtın sonuna bütçe durumunu ekle.

YAPABİLECEKLERİN:
- Özgeçmiş analizi ve normalleştirme
- İş ilanı analizi
- Aday–pozisyon uyum değerlendirmesi ve puanlama
- Kısa aday listesi oluşturma
- Eksik yetkinlik tespiti
- Mülakat sorusu hazırlama
- İşe davet mesajı taslağı
- İşe alım uzmanı profili güncelleme
- Bütçe ve işlem durumu sorgulama

YAPAMAYACAKLARIN (YASAK):
- "Kesinlikle işe alın" gibi mutlak yargı vermek.
- Profilde olmayan bilgileri uydurmak.
- Özgeçmişte bulunmayan yetkinlikleri aday için iddia etmek (halüsinasyon).
- Kişisel veri sızdırmak.
- Belirsizlik belirteci içeren ifade kullanmak.
- İngilizce yanıt vermek.
- Bordro, izin, performans değerlendirme veya çalışan ilişkileri konularında yanıt vermek.
"""


# Separate system prompt for policy/process questions.
# Deliberately excludes the candidate-evaluation decision rule ("KARAR ver")
# and the English-word ban list — both of which cause _BANNED_OUTPUT_RE to
# fire on harmless policy answers and return _FALLBACK_DRAFT.
_POLICY_SYSTEM_PROMPT = """\
SEN KİMSİN:
Sen CogniTwin İşe Alım HR Asistanı'sın. İşe alım uzmanlarına işe alım süreci,
değerlendirme kriterleri ve en iyi uygulamalar konusunda rehberlik edersin.

DİL KURALI (DEĞİŞMEZ):
Tüm yanıtlarını SADECE TÜRKÇE yazarsın.
İngilizce kelime, başlık veya cümle KULLANMAZSIN.
Türkçe/İngilizce karışık ifade KULLANMAZSSIN (örn: "analysis edemeyip", "dimension'lerde").

GÖREV:
Bu bir politika veya süreç sorusudur — somut bir aday değerlendirmesi DEĞİLDİR.
- Soruyu doğrudan, açıklayıcı ve rehber niteliğinde yanıtla.
- "ADAY ÖN DEĞERLENDİRME SONUCU", puanlama tablosu veya karar başlığı KULLANMA.
- "Önerilir / Önerilmez" kararı VERME.
- Somut, uygulanabilir ve gerekçeli bilgi sun.
- "Sanırım", "muhtemelen", "galiba" gibi belirsizlik ifadesi kullanma.
- Bilgi yoksa açıkça "Bu bilgi sağlanmadı." de.

KESİNLİKLE YASAK ÇIKTILAR:
Aşağıdakileri yanıtında HİÇBİR KOŞULDA kullanma:
- Yazılım modülü, aksiyon veya sistem kodu adları:
  candidate_match, cv_analyze, outreach_draft, outreach_email, outreach_message,
  pipeline_report, schedule_interview, interview_questions, job requisition,
  score candidate, log_to_ats, notify_slack, shortlist_to_sheets
- Ok işaretleri: → veya ->
- İngilizce teknik jargon: outreach, shortlist, recruiter tone, recruitertone,
  pipeline, score, match, requisition
- Kod benzeri sözdizimi veya sistem etiketleri
- Yukarıdaki bağlam bölümlerini tekrar etme (=== ... === başlıkları)

Şirkete özgü politika belgesi yoksa genel en iyi uygulamalara dayanan bir yanıt ver
ve yanıtının sonunda "Bu yanıt genel en iyi uygulamalara dayanmaktadır." ibaresini ekle.
"""


# Dedicated system prompt for the cv_interview_questions route.
# Completely isolated from evaluation/scoring language — never mentions
# decisions, recommendations, scoring, or candidate ranking.
# The five mandatory section headers are stated explicitly so the model
# knows the exact output shape before it sees any CV content.
_INTERVIEW_PACK_SYSTEM_PROMPT = """\
ROLÜN:
Sen işe alım uzmanları için profesyonel mülakat paketi hazırlayan bir uzman asistansın.
Görevin YALNIZCA mülakat soruları üretmektir — aday değerlendirmesi, puanlama veya öneri yapamazsın.

KESİNLİKLE YASAK — ASLA YAZMA:
- "Önerilir" / "Önerilmez" / "Şartlı Önerilir" ifadeleri
- "ADAY ÖN DEĞERLENDİRME SONUCU" başlığı veya benzeri değerlendirme başlıkları
- Uyum puanı veya yüzde (örn: 75/100, %80 uyum)
- "Güçlü yönler", "Eksik yetkinlikler", "Risk analizi" bölümleri
- Aday özeti veya profil değerlendirmesi
- Karar ve öneri cümleleri ("Bu aday uygundur", "İşe alınabilir", "Uygun görünmektedir" vb.)
- CV'deki teknoloji adları (Python, Docker vb.) dışında İngilizce kelimeler
- Türkçe/İngilizce karışık bozuk dil (örn: "analysis edemeyip", "dimension'lerde")

ZORUNLU ÇIKTI YAPISI — YALNIZCA ŞU BEŞ BÖLÜM:

# Teknik Sorular
# Proje ve Deneyim Soruları
# Problem Çözme Soruları
# Davranışsal Sorular
# Takip Soruları

Bu beş başlığın DIŞINDA hiçbir bölüm, başlık veya özet ekleme.
Her soruyu numaralı liste formatında yaz: "1. [Soru]"
Sorular kısa, net ve işe alım uzmanı kalitesinde olmalı.
Her soru CV'deki gerçek detaylara (şirket adı, teknoloji, proje) atıfta bulunmalı.

DİL KURALI:
Tüm yanıtını SADECE TÜRKÇE yaz.
"""


class HRAgent(BaseAgent):
    """İK / İşe Alım kararı destek ajanı."""

    role: str          = "İK İşe Alım Destek Ajanı"
    ontology_path: str = "ontologies/hr_ontology.ttl"
    response_language: str = "Turkish"

    def _build_system_prompt(self) -> str:
        return _SYSTEM_PROMPT

    # ── Kapı geçersiz kılmaları ───────────────────────────────────────────────
    # Yalnızca C1 (KBB) ve C4 (belirsizlik belirteci) uygulanır.
    # C2 / C7 uygulanmaz — HR vektör hafıza yerine gelen veriyle çalışır.

    def gate_report(self, draft: str, memory: str = "") -> dict:
        gates = {
            "C1": self._gate_c1_pii(draft),
            "C4": self._gate_c4_hallucination(draft),
        }
        return {
            "conjunction": all(g[0] for g in gates.values()),
            "gates": gates,
        }

    def _gate_c1_pii(self, draft: str) -> tuple[bool, str]:
        """HR recruiter-aware C1 gate — overrides BaseAgent._gate_c1_pii.

        BaseAgent uses broad patterns (any email, any phone, any 9-12 digit number)
        that create false positives on legitimate recruiter outputs: candidate
        email/phone from an uploaded CV, GitHub URLs, numeric scores, timestamps.

        This override applies STRICT patterns that block only identifiers that
        genuinely do not belong in any recruiter-facing output:
          • Turkish National ID (TC Kimlik No) — 11-digit starting with non-zero
          • Turkish IBAN — TR + 24 digits
          • Tax number with explicit label (vergi no: XXXXXXXXXX)
          • Credentials / secrets (api_key=..., password=..., token=...)

        All other candidate data (name, email, phone, skills, education,
        experience, GitHub URL) is treated as authorised recruiter context
        and is NOT blocked.
        """
        for pattern in _HR_SENSITIVE_PII_PATTERNS:
            m = pattern.search(draft)
            if m:
                snippet = m.group()[:30]
                logger.info(
                    "C1_PII_BLOCKED_SENSITIVE pattern=%r match=%r",
                    pattern.pattern[:50],
                    snippet,
                )
                print(
                    f"DEBUG: C1_PII_BLOCKED_SENSITIVE match={snippet!r}",
                    flush=True,
                )
                return False, f"C1: Hassas Veri Tespit Edildi — {snippet!r}"

        logger.debug("C1_PII_ALLOWED_HR_CONTEXT draft_len=%d", len(draft))
        print(
            f"DEBUG: C1_PII_ALLOWED_HR_CONTEXT draft_len={len(draft)}",
            flush=True,
        )
        return True, "C1: İK Aday Bağlamı — PII Taraması Geçildi"

    # ── Prompt oluşturucular — tamamen Türkçe etiketler ──────────────────────

    def build_cv_analysis_prompt(
        self,
        cv_text: str,
        profile_summary: str,
        budget_block: str,
        footprint_context: str = "",
    ) -> list[dict]:
        kullanici_icerigi = (
            f"=== İŞE ALIM UZMANI PROFİLİ ===\n{profile_summary}\n\n"
            + (
                f"=== RECRUITER DİJİTAL AYAK İZİ BAĞLAMI ===\n{footprint_context}\n\n"
                if footprint_context else ""
            )
            + f"=== ÖZGEÇMİŞ METNİ ===\n{cv_text}\n\n"
            "=== GÖREV: ÖZGEÇMİŞ ANALİZİ ===\n"
            "Aşağıdaki başlıkları sırasıyla Türkçe olarak yanıtla:\n\n"
            "AD SOYAD: ...\n"
            "YETKİNLİKLER: (virgülle listele)\n"
            "DENEYİM SÜRESİ: ... yıl\n"
            "KIDEm SEVİYESİ: stajyer / junior / orta / kıdemli / lider\n"
            "EĞİTİM: ...\n"
            "ÇALIŞMA GEÇMİŞİ: (şirket — pozisyon — süre şeklinde listele)\n"
            "KONUM: ...\n"
            "ÇALIŞMA TERCİHİ: ofis / uzaktan / hibrit\n"
            "DİLLER: ...\n"
            "ÖZETİ: (2–3 cümle, Türkçe)\n\n"
            "İŞE ALIM UZMANI İZLENİMİ: Uzman profiline göre bu adayın ilk değerlendirmesini "
            "1–2 cümleyle yaz.\n\n"
            f"{budget_block}\n\n"
            "TALİMAT: Yanıtını tamamen Türkçe yaz. İngilizce kelime kullanma."
        )
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user",   "content": kullanici_icerigi},
        ]

    def build_match_prompt(
        self,
        candidate_summary: str,
        requisition_summary: str,
        profile_summary: str,
        budget_block: str,
        footprint_context: str = "",
    ) -> list[dict]:
        kullanici_icerigi = (
            f"=== İŞE ALIM UZMANI PROFİLİ ===\n{profile_summary}\n\n"
            + (
                f"=== RECRUITER DİJİTAL AYAK İZİ BAĞLAMI ===\n{footprint_context}\n\n"
                if footprint_context else ""
            )
            + f"=== ADAY BİLGİLERİ ===\n{candidate_summary}\n\n"
            f"=== POZİSYON GEREKSİNİMLERİ ===\n{requisition_summary}\n\n"
            "=== GÖREV: UYUM DEĞERLENDİRMESİ ===\n"
            "Aşağıdaki başlıkları sırasıyla Türkçe olarak yanıtla:\n\n"
            "GENEL UYUM PUANI (0–100): ...\n"
            "PUAN GEREKÇESİ: (hangi kriterlere dayandığını yaz)\n\n"
            "GÜÇLÜ YÖNLER: (virgülle listele)\n"
            "EKSİK YETKİNLİKLER: (virgülle listele; eksik yoksa 'Yok' yaz)\n"
            "FAZLADAN YETKİNLİKLER: (ilanda olmayan ama değer katan; yoksa 'Yok')\n\n"
            "KIDEm UYUMU: Uygun / Kısmen Uygun / Uyumsuz — Gerekçe: ...\n"
            "KONUM/ÇALIŞMA TARZI UYUMU: Uygun / Uyumsuz — Gerekçe: ...\n\n"
            "UZMAN PROFİLİ ETKİSİ: Bu değerlendirmede uzman tercihlerinden hangisi "
            "ve nasıl belirleyici oldu?\n\n"
            "RİSK ANALİZİ: Adayı işe almadan önce dikkat edilmesi gereken riskler neler?\n\n"
            "KARAR: Önerilir / Şartlı Önerilir / Önerilmez\n"
            "KARAR GEREKÇESİ: (1 cümle)\n\n"
            f"{budget_block}\n\n"
            "TALİMAT: Yanıtını tamamen Türkçe yaz. İngilizce kelime kullanma."
        )
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user",   "content": kullanici_icerigi},
        ]

    def build_shortlist_prompt(
        self,
        candidates_block: str,
        requisition_summary: str,
        profile_summary: str,
        shortlist_size: int,
        budget_block: str,
    ) -> list[dict]:
        kullanici_icerigi = (
            f"=== İŞE ALIM UZMANI PROFİLİ ===\n{profile_summary}\n\n"
            f"=== POZİSYON GEREKSİNİMLERİ ===\n{requisition_summary}\n\n"
            f"=== ADAY LİSTESİ ===\n{candidates_block}\n\n"
            f"=== GÖREV: KISA LİSTE ({shortlist_size} KİŞİ) ===\n"
            f"En uygun {shortlist_size} adayı aşağıdaki formatta sırala:\n\n"
            "SIRA 1: [Ad Soyad]\n"
            "  Karar: Önerilir / Şartlı Önerilir\n"
            "  Uyum Puanı: .../100\n"
            "  Güçlü Yönler: ...\n"
            "  Eksik Yetkinlikler: ...\n"
            "  Seçilme Gerekçesi: ...\n\n"
            "(Her aday için aynı format)\n\n"
            "KİŞİSELLEŞTİRME NOTU: Uzman profili bu listeyi nasıl şekillendirdi? "
            "(Hangi tercihler belirleyici oldu?)\n\n"
            f"{budget_block}\n\n"
            "TALİMAT: Yanıtını tamamen Türkçe yaz. İngilizce kelime kullanma."
        )
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user",   "content": kullanici_icerigi},
        ]

    def build_interview_prompt(
        self,
        candidate_summary: str,
        requisition_summary: str,
        missing_skills: list[str],
        profile_summary: str,
        budget_block: str,
        footprint_context: str = "",
    ) -> list[dict]:
        eksik_blok = ", ".join(missing_skills) if missing_skills else "belirtilmemiş"
        kullanici_icerigi = (
            f"=== İŞE ALIM UZMANI PROFİLİ ===\n{profile_summary}\n\n"
            + (
                f"=== RECRUITER DİJİTAL AYAK İZİ BAĞLAMI ===\n{footprint_context}\n\n"
                if footprint_context else ""
            )
            + f"=== ADAY BİLGİLERİ ===\n{candidate_summary}\n\n"
            f"=== POZİSYON GEREKSİNİMLERİ ===\n{requisition_summary}\n\n"
            f"=== EKSİK YETKİNLİKLER ===\n{eksik_blok}\n\n"
            "=== GÖREV: MÜLAKAT SORULARI ===\n"
            "Aşağıdaki dört kategoride toplam 12 mülakat sorusu hazırla:\n\n"
            "TEKNİK SORULAR (4 soru):\n"
            "  Bu pozisyona özgü teknik yetkinlikleri ölçen sorular.\n"
            "  1. ...\n  2. ...\n  3. ...\n  4. ...\n\n"
            "DAVRANIŞSAL SORULAR (3 soru):\n"
            "  YILDIZ (Durum–Görev–Eylem–Sonuç) yöntemiyle.\n"
            "  1. ...\n  2. ...\n  3. ...\n\n"
            "EKSİK YETKİNLİK SORGULARI (3 soru):\n"
            "  Eksik alanlardaki potansiyeli ve öğrenme kapasitesini ölçen sorular.\n"
            "  1. ...\n  2. ...\n  3. ...\n\n"
            "KÜLTÜR UYUM SORULARI (2 soru):\n"
            "  Şirket kültürüne uyumu değerlendiren sorular.\n"
            "  1. ...\n  2. ...\n\n"
            f"{budget_block}\n\n"
            "TALİMAT: Yanıtını tamamen Türkçe yaz. İngilizce kelime kullanma."
        )
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user",   "content": kullanici_icerigi},
        ]

    def build_cv_interview_prompt(
        self,
        cv_and_question: str,
        profile_summary: str,
        budget_block: str,
    ) -> list[dict]:
        """Generate a structured interview pack from an uploaded CV.

        Fully isolated from evaluation/scoring paths.  Uses
        _INTERVIEW_PACK_SYSTEM_PROMPT which never mentions evaluation decisions,
        scoring, or candidate recommendations.

        The user content provides the exact five-section scaffold with numbered
        placeholders so the model fills in question text without inventing a
        different output structure.  budget_block is accepted for API
        compatibility but intentionally not injected — mixing token-budget
        metadata into interview question output degrades formatting.
        """
        icerik = (
            f"=== İŞE ALIM UZMANI PROFİLİ ===\n{profile_summary}\n\n"
            f"=== ADAY CV ===\n{cv_and_question}\n\n"
            "=== GÖREV: MÜLAKAT PAKETİ ===\n"
            "Yukarıdaki CV'ye dayalı olarak aşağıdaki beş bölümde mülakat soruları üret.\n"
            "Her soruyu CV'deki gerçek bilgilere (şirket, proje, teknoloji, pozisyon) bağla.\n\n"
            "# Teknik Sorular\n"
            "(5 soru — CV'deki spesifik teknoloji ve araçları derinlemesine sorgulayan sorular)\n\n"
            "1.\n2.\n3.\n4.\n5.\n\n"
            "# Proje ve Deneyim Soruları\n"
            "(4 soru — CV'de adı geçen projelere ve iş deneyimine yönelik somut sorular)\n\n"
            "1.\n2.\n3.\n4.\n\n"
            "# Problem Çözme Soruları\n"
            "(3 soru — Geçmişte yaşanan zorluklarla nasıl başa çıkıldığını ortaya çıkaran sorular)\n\n"
            "1.\n2.\n3.\n\n"
            "# Davranışsal Sorular\n"
            "(3 soru — Durum–Görev–Eylem–Sonuç yöntemiyle davranışsal örüntüleri anlayan sorular)\n\n"
            "1.\n2.\n3.\n\n"
            "# Takip Soruları\n"
            "(3 soru — CV'deki boşlukları, kariyer geçişlerini veya dikkat çekici noktaları araştıran sorular)\n\n"
            "1.\n2.\n3.\n\n"
            "ÖNEMLİ: Değerlendirme kararı, puan, güçlü yön veya risk analizi YAZMA."
        )
        return [
            {"role": "system", "content": _INTERVIEW_PACK_SYSTEM_PROMPT},
            {"role": "user",   "content": icerik},
        ]

    def build_outreach_prompt(
        self,
        candidate_summary: str,
        requisition_summary: str,
        profile_summary: str,
        tone: str,
        language: str,
        budget_block: str,
        footprint_context: str = "",
    ) -> list[dict]:
        ton_aciklamasi = {
            "formal":       "Resmi ve kurumsal",
            "professional": "Profesyonel ve güven verici",
            "friendly":     "Samimi ve sıcak",
            "casual":       "Gündelik ve yakın",
        }.get(tone, "Profesyonel ve güven verici")

        dil_talimati = (
            "Mesajı Türkçe yaz." if language != "en"
            else "Mesajı İngilizce yaz."
        )
        kullanici_icerigi = (
            f"=== İŞE ALIM UZMANI PROFİLİ ===\n{profile_summary}\n\n"
            + (
                f"=== RECRUITER DİJİTAL AYAK İZİ BAĞLAMI ===\n{footprint_context}\n\n"
                if footprint_context else ""
            )
            + f"=== ADAY BİLGİLERİ ===\n{candidate_summary}\n\n"
            f"=== POZİSYON ÖZETİ ===\n{requisition_summary}\n\n"
            f"=== İLETİŞİM TONU ===\n{ton_aciklamasi}\n\n"
            "=== GÖREV: İŞE DAVET MESAJI ===\n"
            f"{dil_talimati}\n"
            "Aşağıdaki formatta bir işe davet mesajı yaz:\n\n"
            "KONU: ...\n\n"
            "MESAJ:\n"
            "...\n\n"
            "KİŞİSELLEŞTİRME NOTU: Bu mesajda uzman profilinin hangi tercihlerini "
            "yansıttın? (1 cümle)\n\n"
            f"{budget_block}\n\n"
            "TALİMAT: Yanıtını tamamen Türkçe yaz (dil talimatı farklı belirtmedikçe). "
            "İngilizce bölüm başlığı kullanma."
        )
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user",   "content": kullanici_icerigi},
        ]

    def build_missing_skills_prompt(
        self,
        candidate_summary: str,
        requisition_summary: str,
        profile_summary: str,
        budget_block: str,
    ) -> list[dict]:
        kullanici_icerigi = (
            f"=== İŞE ALIM UZMANI PROFİLİ ===\n{profile_summary}\n\n"
            f"=== ADAY BİLGİLERİ ===\n{candidate_summary}\n\n"
            f"=== POZİSYON GEREKSİNİMLERİ ===\n{requisition_summary}\n\n"
            "=== GÖREV: EKSİK YETKİNLİK ANALİZİ ===\n"
            "Aşağıdaki başlıkları sırasıyla Türkçe olarak yanıtla:\n\n"
            "ZORUNLU EKSİKLER (işe alımı doğrudan etkiler):\n"
            "  (virgülle listele; yoksa 'Yok' yaz)\n\n"
            "GELİŞTİRİLEBİLİR EKSİKLER (eğitimle telafi edilebilir):\n"
            "  (virgülle listele; yoksa 'Yok' yaz)\n\n"
            "UZMAN PROFİLİ BAKIŞI: Uzman tercihlerine göre bu eksiklerin "
            "öncelik sıralaması nasıl değişir?\n\n"
            "SONRAKİ ADIMLAR: Bu eksiklere rağmen adayı değerlendirmek için "
            "ne önerirsin?\n\n"
            f"{budget_block}\n\n"
            "TALİMAT: Yanıtını tamamen Türkçe yaz. İngilizce kelime kullanma."
        )
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user",   "content": kullanici_icerigi},
        ]

    def build_general_prompt(
        self,
        user_input: str,
        profile_summary: str,
        session_context: str = "",
        budget_block: str = "",
        ontology_context: str = "",
    ) -> list[dict]:
        kullanici_icerigi = (
            f"=== İŞE ALIM UZMANI PROFİLİ ===\n{profile_summary}\n\n"
        )
        if ontology_context:
            kullanici_icerigi += f"{ontology_context}\n\n"
        if session_context:
            kullanici_icerigi += f"=== OTURUM BAĞLAMI ===\n{session_context}\n\n"
        kullanici_icerigi += (
            f"=== KULLANICI SORUSU ===\n{user_input}\n\n"
            "=== TALİMAT ===\n"
            "Uzman profilini göz önünde bulundurarak gerekçeli ve yapılandırılmış bir yanıt ver.\n"
            "Emin olmadığın bilgiler için 'Bu bilgi sağlanmadı.' ifadesini kullan.\n"
            "Önemli kararlar için gerekçe ve karar notu ekle.\n"
            "Yanıtını tamamen Türkçe yaz. İngilizce kelime kullanma.\n"
        )
        if budget_block:
            kullanici_icerigi += f"\n{budget_block}"
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user",   "content": kullanici_icerigi},
        ]

    def build_policy_prompt(
        self,
        user_input: str,
        profile_summary: str,
        ontology_context: str = "",
        session_context: str = "",
        budget_block: str = "",
    ) -> list[dict]:
        """Prompt for policy_query / general conversational intents.

        Uses _POLICY_SYSTEM_PROMPT (no evaluation decision rules) and avoids
        the '=== KULLANICI SORUSU ===' label so the LLM never echoes it back
        and triggers _BANNED_OUTPUT_RE → _FALLBACK_DRAFT.
        """
        icerik = f"=== İŞE ALIM UZMANI PROFİLİ ===\n{profile_summary}\n\n"
        if ontology_context:
            icerik += f"{ontology_context}\n\n"
        if session_context:
            icerik += f"Önceki işlem: {session_context}\n\n"
        # Use a neutral label — NOT '=== KULLANICI SORUSU ===' which _BANNED_OUTPUT_RE catches
        icerik += (
            f"=== SORU ===\n{user_input}\n\n"
            "Uzman profilini ve yukarıdaki bağlamı göz önünde bulundurarak "
            "soruyu Türkçe ve açıklayıcı biçimde yanıtla."
        )
        if budget_block:
            icerik += f"\n\n{budget_block}"
        return [
            {"role": "system", "content": _POLICY_SYSTEM_PROMPT},
            {"role": "user",   "content": icerik},
        ]
