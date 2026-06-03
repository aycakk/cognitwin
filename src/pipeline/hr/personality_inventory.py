"""pipeline/hr/personality_inventory.py — Workplace behaviour questionnaire.

NOT a clinical assessment. NOT MBTI. Does NOT produce personality types.
Produces workplace PREFERENCE PROFILES with mandatory disclaimers.

25 questions across 5 sections:
  A — Communication Style  (5 questions)
  B — Work Style           (5 questions)
  C — Collaboration        (5 questions)
  D — Leadership Tendencies(5 questions)
  E — Adaptability         (5 questions)

Output: five preference profiles + recruiter insights + mandatory disclaimer.
"""
from __future__ import annotations

import json
import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

logger = logging.getLogger(__name__)

INVENTORY_DISCLAIMER = (
    "⚠️ ÖNEMLİ UYARI: Bu anket sonuçları yalnızca işe alım uzmanı için "
    "karar destek aracı niteliğindedir. Klinik veya psikometrik bir "
    "değerlendirme değildir. Bilimsel açıdan geçerliliği test edilmemiş "
    "bir araçtır. Bu bilgiler tek başına işe alım kararı için kullanılamaz."
)

# ── The 25 questions ─────────────────────────────────────────────────────────

QUESTIONS: list[dict] = [
    # Section A — Communication Style
    {
        "id": "A1", "section": "A", "section_label": "İletişim Stili",
        "text": "Yeni bir projeye başlarken genellikle:",
        "type": "choice",
        "options": {
            "a": "Önce tüm detayları belgelerim, sonra ekiple paylaşırım",
            "b": "Hızla ekiple paylaşır, geri bildirimlere göre şekillendiririm",
        },
    },
    {
        "id": "A2", "section": "A", "section_label": "İletişim Stili",
        "text": "Karmaşık teknik bir konuyu açıklarken tercihiniz:",
        "type": "likert",
        "scale": {1: "Çok yazılı tercih", 3: "Duruma göre", 5: "Çok sözlü tercih"},
    },
    {
        "id": "A3", "section": "A", "section_label": "İletişim Stili",
        "text": "Geri bildirim verirken genellikle:",
        "type": "choice",
        "options": {
            "a": "Doğrudan ve açık sözlüyüm",
            "b": "Bağlamı ve olumlu yönleri ön plana çıkarırım",
        },
    },
    {
        "id": "A4", "section": "A", "section_label": "İletişim Stili",
        "text": "Toplantılarda genellikle:",
        "type": "likert",
        "scale": {1: "Çoğunlukla dinleyici", 3: "Duruma göre", 5: "Aktif konuşmacı"},
    },
    {
        "id": "A5", "section": "A", "section_label": "İletişim Stili",
        "text": "Yazılı iletişimde tercihiniz:",
        "type": "choice",
        "options": {
            "a": "Özlü ve sonuç odaklı",
            "b": "Detaylı ve kapsamlı",
        },
    },
    # Section B — Work Style
    {
        "id": "B1", "section": "B", "section_label": "Çalışma Stili",
        "text": "Görevleri yönetirken:",
        "type": "choice",
        "options": {
            "a": "Detaylı plan yapar, plana bağlı kalırım",
            "b": "Genel hedef belirler, esnek ilerlerim",
        },
    },
    {
        "id": "B2", "section": "B", "section_label": "Çalışma Stili",
        "text": "Baskı altında çalışma hızım:",
        "type": "likert",
        "scale": {1: "Belirgin yavaşlar", 3: "Değişmez", 5: "Belirgin artar"},
    },
    {
        "id": "B3", "section": "B", "section_label": "Çalışma Stili",
        "text": "İdeal çalışma ortamım:",
        "type": "choice",
        "options": {
            "a": "Sessiz, odaklanmış, az kesinti",
            "b": "Dinamik, sosyal, çok paralel iş",
        },
    },
    {
        "id": "B4", "section": "B", "section_label": "Çalışma Stili",
        "text": "Kariyer yönelimim:",
        "type": "choice",
        "options": {
            "a": "Derin uzmanlık — bir alanda ileri seviye",
            "b": "Geniş perspektif — birçok alanda yeterlilik",
        },
    },
    {
        "id": "B5", "section": "B", "section_label": "Çalışma Stili",
        "text": "Yeni bir teknolojiyle karşılaştığımda:",
        "type": "likert",
        "scale": {1: "Resmi eğitim veya rehber ararım", 3: "İkisini de denerim", 5: "Kendi kendime keşfederim"},
    },
    # Section C — Collaboration
    {
        "id": "C1", "section": "C", "section_label": "İşbirliği Tercihi",
        "text": "Projelerde genellikle:",
        "type": "choice",
        "options": {
            "a": "Bağımsız çalışmayı, biten işi paylaşmayı tercih ederim",
            "b": "Sürekli ekiple iterasyon yapmayı tercih ederim",
        },
    },
    {
        "id": "C2", "section": "C", "section_label": "İşbirliği Tercihi",
        "text": "Ekip içi görüş ayrılıklarında:",
        "type": "choice",
        "options": {
            "a": "Tarafsız arabulucu olurum",
            "b": "Pozisyonumu savunurum",
        },
    },
    {
        "id": "C3", "section": "C", "section_label": "İşbirliği Tercihi",
        "text": "Karar alma süreçlerinde:",
        "type": "likert",
        "scale": {1: "Hızlı karar, sonra ayarla", 3: "Duruma göre", 5: "Konsensüs, sonra karar"},
    },
    {
        "id": "C4", "section": "C", "section_label": "İşbirliği Tercihi",
        "text": "Gönüllü liderlik üstlenme eğilimim:",
        "type": "likert",
        "scale": {1: "Düşük — tercih etmem", 3: "Ortam gerektirince", 5: "Yüksek — aktif üstlenirim"},
    },
    {
        "id": "C5", "section": "C", "section_label": "İşbirliği Tercihi",
        "text": "Ekip başarısını kendi başarımdan:",
        "type": "choice",
        "options": {
            "a": "Daha önemli bulurum",
            "b": "Eşit önemde bulurum",
        },
    },
    # Section D — Leadership Tendencies
    {
        "id": "D1", "section": "D", "section_label": "Liderlik Eğilimi",
        "text": "Liderlik rolüne:",
        "type": "choice",
        "options": {
            "a": "Aktif olarak adım atarım",
            "b": "Ortam gerektirdiğinde üstlenirim",
            "c": "Tercih etmem ama gerekirse yaparım",
        },
    },
    {
        "id": "D2", "section": "D", "section_label": "Liderlik Eğilimi",
        "text": "Sorumluluğu başkasına devretme konusunda:",
        "type": "likert",
        "scale": {1: "Zorluk yaşarım", 3: "Duruma göre", 5: "Kolaylıkla devrederim"},
    },
    {
        "id": "D3", "section": "D", "section_label": "Liderlik Eğilimi",
        "text": "Bir şeyin yanlış gittiğini gördüğümde:",
        "type": "choice",
        "options": {
            "a": "Fark edilmeden önce müdahale ederim",
            "b": "Konuya dahil olmamı beklerim",
        },
    },
    {
        "id": "D4", "section": "D", "section_label": "Liderlik Eğilimi",
        "text": "Performans geri bildirimi verme konusunda:",
        "type": "likert",
        "scale": {1: "Rahatsız olduğumu hissederim", 3: "Duruma göre", 5: "Rahat ve açık hissederim"},
    },
    {
        "id": "D5", "section": "D", "section_label": "Liderlik Eğilimi",
        "text": "Vizyon oluşturmak ve başkalarını etkilemek:",
        "type": "choice",
        "options": {
            "a": "Güçlü yönlerimden biridir",
            "b": "Geliştirmeye çalıştığım bir alandır",
            "c": "Benim için öncelikli değildir",
        },
    },
    # Section E — Adaptability & Learning
    {
        "id": "E1", "section": "E", "section_label": "Uyum ve Öğrenme",
        "text": "Değişen gereksinimlerle karşılaştığımda:",
        "type": "likert",
        "scale": {1: "Bunaltıcı buluyorum", 3: "Tolere ederim", 5: "Heyecan verici buluyorum"},
    },
    {
        "id": "E2", "section": "E", "section_label": "Uyum ve Öğrenme",
        "text": "Hata yaptığımda:",
        "type": "choice",
        "options": {
            "a": "Hemen nedeni analiz eder, not alırım",
            "b": "Devam ederim, ileride dönüp bakarım",
        },
    },
    {
        "id": "E3", "section": "E", "section_label": "Uyum ve Öğrenme",
        "text": "Kariyer değişikliği veya rol dönüşümü:",
        "type": "choice",
        "options": {
            "a": "Planladım ve yaşadım",
            "b": "Düşündüm ama yapmadım",
            "c": "Olmadı, aynı alanda ilerliyorum",
        },
    },
    {
        "id": "E4", "section": "E", "section_label": "Uyum ve Öğrenme",
        "text": "Belirsizlik ortamında:",
        "type": "likert",
        "scale": {1: "Stresim artar, netlik ararım", 3: "Tolere ederim", 5: "Konforlu hissederim"},
    },
    {
        "id": "E5", "section": "E", "section_label": "Uyum ve Öğrenme",
        "text": "Öğrenme tercihi:",
        "type": "choice",
        "options": {
            "a": "Yaparak öğrenirim — deneme yanılma",
            "b": "Okuyup anlayarak öğrenirim",
            "c": "Birileriyle birlikte öğrenirim",
        },
    },
]


# ── Data models ───────────────────────────────────────────────────────────────

@dataclass
class PreferenceProfile:
    label:       str = ""
    description: str = ""

    def to_dict(self) -> dict:
        return {"label": self.label, "description": self.description}


@dataclass
class InventoryResult:
    response_id:          str
    candidate_id:         str
    candidate_name:       str
    completed_by:         str
    completion_mode:      str   # self_report | recruiter_proxy | interview_guide
    completed_at:         str
    answers:              dict  = field(default_factory=dict)

    communication_style:  PreferenceProfile = field(default_factory=PreferenceProfile)
    work_style:           PreferenceProfile = field(default_factory=PreferenceProfile)
    collaboration_style:  PreferenceProfile = field(default_factory=PreferenceProfile)
    leadership_tendency:  PreferenceProfile = field(default_factory=PreferenceProfile)
    adaptability:         PreferenceProfile = field(default_factory=PreferenceProfile)

    recruiter_insights:   list[str] = field(default_factory=list)
    role_alignment_notes: str       = ""
    disclaimer:           str       = INVENTORY_DISCLAIMER

    supervisor_approved:  bool      = False
    supervisor_issues:    list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "response_id":     self.response_id,
            "candidate_id":    self.candidate_id,
            "candidate_name":  self.candidate_name,
            "completed_by":    self.completed_by,
            "completion_mode": self.completion_mode,
            "completed_at":    self.completed_at,
            "profiles": {
                "communication_style": self.communication_style.to_dict(),
                "work_style":          self.work_style.to_dict(),
                "collaboration_style": self.collaboration_style.to_dict(),
                "leadership_tendency": self.leadership_tendency.to_dict(),
                "adaptability":        self.adaptability.to_dict(),
            },
            "recruiter_insights":   self.recruiter_insights,
            "role_alignment_notes": self.role_alignment_notes,
            "disclaimer":           self.disclaimer,
            "supervisor_approved":  self.supervisor_approved,
            "supervisor_issues":    self.supervisor_issues,
        }


# ── Public questionnaire accessor ────────────────────────────────────────────

def get_questionnaire() -> dict:
    """Return the questionnaire structure for the frontend."""
    return {
        "total_questions": len(QUESTIONS),
        "sections": [
            {"id": "A", "label": "İletişim Stili", "questions": [q for q in QUESTIONS if q["section"] == "A"]},
            {"id": "B", "label": "Çalışma Stili",  "questions": [q for q in QUESTIONS if q["section"] == "B"]},
            {"id": "C", "label": "İşbirliği Tercihi", "questions": [q for q in QUESTIONS if q["section"] == "C"]},
            {"id": "D", "label": "Liderlik Eğilimi", "questions": [q for q in QUESTIONS if q["section"] == "D"]},
            {"id": "E", "label": "Uyum ve Öğrenme", "questions": [q for q in QUESTIONS if q["section"] == "E"]},
        ],
        "instructions": (
            "Her soruyu dürüstçe yanıtlayın. Doğru veya yanlış cevap yoktur. "
            "Bu anketin amacı işyeri tercihlerinizi anlamaktır."
        ),
        "disclaimer": INVENTORY_DISCLAIMER,
    }


# ── LLM prompt ────────────────────────────────────────────────────────────────

def _build_analysis_prompt(
    candidate_name: str,
    answers:        dict,
    job_context:    str,
) -> str:
    answer_lines = []
    for q in QUESTIONS:
        ans = answers.get(q["id"], "—")
        answer_lines.append(f"{q['id']}: {q['text']} → {ans}")

    job_str = f"\nRol Bağlamı: {job_context}" if job_context else ""

    return f"""Sen bir insan kaynakları uzmanısın. Aşağıdaki işyeri davranış anketi yanıtlarını analiz ederek tercih profilleri oluştur.

ADAY: {candidate_name}{job_str}

ANKET YANITLERI:
{chr(10).join(answer_lines)}

---

Beş tercih profili oluştur. Her profil için:
- Kısa ve açıklayıcı bir etiket (ör: "Doğrudan İletişimci", "Yapılandırılmış Çalışan")
- 2-3 cümle açıklama

ÖNEMLI KURALLAR:
- "Kişilik tipi" ifadesi KULLANMA
- MBTI, Big Five tipi etiket KULLANMA
- "introvert/extrovert" KULLANMA
- "doğuştan lider" gibi özellik yükleme KULLANMA
- Tercih profili = işyeri davranış eğilimi (değiştirilebilir, bağlama bağlı)
- Her recruiter_insight "Bu aday için..." ile başlamalı

Yanıtını JSON olarak ver:
{{
  "communication_style":  {{"label": "...", "description": "..."}},
  "work_style":           {{"label": "...", "description": "..."}},
  "collaboration_style":  {{"label": "...", "description": "..."}},
  "leadership_tendency":  {{"label": "...", "description": "..."}},
  "adaptability":         {{"label": "...", "description": "..."}},
  "recruiter_insights": [
    "Bu aday için ...",
    "Bu aday için ...",
    "Bu aday için ..."
  ],
  "role_alignment_notes": "Rol bağlamı verilmişse uyum notu, aksi hâlde boş string"
}}
"""


# ── Supervisor validation ─────────────────────────────────────────────────────

def _validate_inventory(result: InventoryResult) -> list[str]:
    issues: list[str] = []

    FORBIDDEN = ["kişilik tipi", "personality type", "mbti", "introvert", "extrovert",
                 "doğuştan", "born leader"]
    all_text = json.dumps(result.to_dict()).lower()
    for term in FORBIDDEN:
        if term in all_text:
            issues.append(
                f"İzin verilmeyen ifade: '{term}'. "
                "Tercih profili kişilik tanısı olamaz."
            )

    if not result.disclaimer.strip():
        issues.append("Sorumluluk reddi beyanı eksik")

    if not result.communication_style.label:
        issues.append("İletişim stili profili eksik")

    for insight in result.recruiter_insights:
        if not insight.lower().startswith("bu aday"):
            issues.append(
                f"Recruiter insight doğru formatta değil: '{insight[:50]}'. "
                "'Bu aday için...' ile başlamalı."
            )

    return issues


# ── Core analysis function ────────────────────────────────────────────────────

def _compute_profiles_deterministic(answers: dict) -> dict:
    """
    Rule-based preference profile computation from questionnaire answers.

    No LLM dependency.  Uses answer patterns to derive five profiles and
    recruiter insights deterministically.  Used as primary path when LLM is
    unavailable and as fallback when LLM output cannot be parsed.

    Returns a dict matching the structure expected by _parse_profiles /
    _apply_deterministic_profiles.
    """
    def ch(qid: str, default: str = "a") -> str:
        return str(answers.get(qid, default)).lower().strip()

    def li(qid: str, default: int = 3) -> int:
        try:
            return max(1, min(5, int(float(str(answers.get(qid, default))))))
        except (ValueError, TypeError):
            return default

    # ── Section A: Communication (0 = structured/written → 1 = verbal/spontaneous)
    a = [
        1 if ch("A1") == "b" else 0,
        (li("A2") - 1) / 4,
        0 if ch("A3") == "a" else 1,
        (li("A4") - 1) / 4,
        1 if ch("A5") == "b" else 0,
    ]
    comm = sum(a) / len(a)
    if comm < 0.35:
        comm_lbl  = "Yapılandırılmış İletişimci"
        comm_desc = ("Bilgiyi iletmeden önce yapılandırmayı tercih eder. "
                     "Yazılı iletişimde güçlüdür; geri bildirimlerde doğrudan ve açıktır.")
    elif comm < 0.65:
        comm_lbl  = "Dengeli İletişimci"
        comm_desc = ("Bağlama göre yazılı ve sözlü iletişimi dengeler. "
                     "Hem dinleyici hem konuşmacı rolünde rahat hisseder.")
    else:
        comm_lbl  = "Dinamik Sözlü İletişimci"
        comm_desc = ("Hızlı paylaşım ve anlık geri bildirimle çalışmayı tercih eder. "
                     "Toplantılarda aktif rol alır.")

    # ── Section B: Work Style (0 = planned/specialist → 1 = agile/generalist)
    b = [
        1 if ch("B1") == "b" else 0,
        (li("B2") - 1) / 4,
        1 if ch("B3") == "b" else 0,
        1 if ch("B4") == "b" else 0,
        (li("B5") - 1) / 4,
    ]
    work = sum(b) / len(b)
    if work < 0.35:
        work_lbl  = "Planlı ve Yapılandırılmış Çalışan"
        work_desc = ("Detaylı plan yapar ve plana sadık kalır. "
                     "Sessiz odaklanmış çalışma ortamını ve derin uzmanlığı tercih eder.")
    elif work < 0.65:
        work_lbl  = "Esnek Çalışan"
        work_desc = ("Genel hedefler belirleyerek ilerler. "
                     "Hem bağımsız hem de dinamik ortamlarda verimli çalışabilir.")
    else:
        work_lbl  = "Çevik ve Bağımsız Çalışan"
        work_desc = ("Dinamik ortamlarda hızla adapte olur. "
                     "Paralel işleri yönetebilir; kendi kendine öğrenmeyi tercih eder.")

    # ── Section C: Collaboration (0 = independent → 1 = team-first)
    c = [
        1 if ch("C1") == "b" else 0,
        1 if ch("C2") == "b" else 0,
        (li("C3") - 1) / 4,
        (li("C4") - 1) / 4,
        1 if ch("C5") == "a" else 0,
    ]
    collab = sum(c) / len(c)
    if collab < 0.35:
        collab_lbl  = "Bağımsız Katkı Sağlayan"
        collab_desc = ("Görevlerini bağımsız tamamlayıp ekiple paylaşmayı tercih eder. "
                       "Tarafsız arabulucu rolünde rahat hisseder.")
    elif collab < 0.65:
        collab_lbl  = "Bağlamsal İşbirlikçi"
        collab_desc = ("Duruma göre bağımsız veya ekip içi çalışma arasında geçiş yapar. "
                       "Karar süreçlerinde dengeli bir yaklaşım sergiler.")
    else:
        collab_lbl  = "Takım Odaklı İşbirlikçi"
        collab_desc = ("Ekip başarısını ön planda tutar. "
                       "Konsensüse önem verir ve gönüllü liderlik üstlenebilir.")

    # ── Section D: Leadership (0 = supporter → 1 = proactive leader)
    d1, d5 = ch("D1"), ch("D5")
    d = [
        1.0 if d1 == "a" else (0.5 if d1 == "b" else 0.0),
        (li("D2") - 1) / 4,
        1.0 if ch("D3") == "a" else 0.0,
        (li("D4") - 1) / 4,
        1.0 if d5 == "a" else (0.5 if d5 == "b" else 0.0),
    ]
    lead = sum(d) / len(d)
    if lead < 0.35:
        lead_lbl  = "Destekleyici Katkı Sağlayan"
        lead_desc = ("Liderlik rolünden çok uzman katkı sağlamayı tercih eder. "
                     "Güvenilir bir ekip üyesi olarak değer yaratır.")
    elif lead < 0.65:
        lead_lbl  = "Duruma Bağlı Lider"
        lead_desc = ("Ortam gerektirdiğinde liderlik üstlenir. "
                     "Hem takipçi hem lider rolünde rahat hissedebilir.")
    else:
        lead_lbl  = "Proaktif Lider Eğilimli"
        lead_desc = ("Sorunları erkenden fark edip müdahale eder. "
                     "Vizyon oluşturmak ve başkalarını yönlendirmek güçlü yönlerindendir.")

    # ── Section E: Adaptability (0 = structure-seeking → 1 = change-embracing)
    e3, e5 = ch("E3"), ch("E5")
    e = [
        (li("E1") - 1) / 4,
        1.0 if ch("E2") == "a" else 0.0,
        1.0 if e3 == "a" else (0.5 if e3 == "b" else 0.0),
        (li("E4") - 1) / 4,
        1.0 if e5 == "a" else (0.5 if e5 == "c" else 0.0),
    ]
    adapt = sum(e) / len(e)
    if adapt < 0.35:
        adapt_lbl  = "Yapı ve Netlik Arayan"
        adapt_desc = ("Değişim karşısında netlik arar. "
                      "Yapılandırılmış öğrenmeyi ve açıkça tanımlanmış süreçleri tercih eder.")
    elif adapt < 0.65:
        adapt_lbl  = "Dengeli Uyum Sağlayan"
        adapt_desc = ("Değişime makul ölçüde adapte olur. "
                      "Hatalardan sistematik biçimde öğrenir.")
    else:
        adapt_lbl  = "Çevik Uyum Sağlayan"
        adapt_desc = ("Değişimi heyecan verici bulur. "
                      "Belirsizlik ortamında rahat çalışır ve hızla öğrenir.")

    # ── Deterministic recruiter insights
    insights: list[str] = []
    if comm < 0.35:
        insights.append("Bu aday için yazılı belgeleme veya teknik döküman ağırlıklı görevler uygun olabilir.")
    else:
        insights.append("Bu aday için müşteri etkileşimi veya ekipler arası koordinasyon gerektiren roller değerlendirilebilir.")
    if lead >= 0.6:
        insights.append("Bu aday için orta vadede takım liderliği veya teknik liderlik rolleri değerlendirilebilir.")
    elif lead < 0.4:
        insights.append("Bu aday için bireysel katkı sağlayan (IC) track, yönetim yolundan daha uygun olabilir.")
    if adapt >= 0.6:
        insights.append("Bu aday için hızlı değişen veya belirsizliği yüksek ortamlar avantaj olabilir.")
    if work < 0.35:
        insights.append("Bu aday için önceden tanımlanmış süreçler ve net iş tanımları olan pozisyonlar önerilir.")

    return {
        "communication_style":  {"label": comm_lbl,   "description": comm_desc},
        "work_style":           {"label": work_lbl,    "description": work_desc},
        "collaboration_style":  {"label": collab_lbl,  "description": collab_desc},
        "leadership_tendency":  {"label": lead_lbl,    "description": lead_desc},
        "adaptability":         {"label": adapt_lbl,   "description": adapt_desc},
        "recruiter_insights":   insights,
        "role_alignment_notes": "",
    }


def _apply_deterministic_profiles(result: InventoryResult, answers: dict) -> None:
    """Apply deterministic profile data to an InventoryResult in-place."""
    data = _compute_profiles_deterministic(answers)

    def _pp(key: str) -> "PreferenceProfile":
        d = data.get(key, {})
        return PreferenceProfile(
            label       = str(d.get("label", "")),
            description = str(d.get("description", "")),
        )

    result.communication_style = _pp("communication_style")
    result.work_style           = _pp("work_style")
    result.collaboration_style  = _pp("collaboration_style")
    result.leadership_tendency  = _pp("leadership_tendency")
    result.adaptability         = _pp("adaptability")
    result.recruiter_insights   = [str(s) for s in data.get("recruiter_insights", [])]
    result.role_alignment_notes = str(data.get("role_alignment_notes", ""))


def analyse_responses(
    *,
    answers:         dict,
    candidate_data:  dict,
    completed_by:    str,
    completion_mode: str = "recruiter_proxy",
    job_context:     str = "",
    llm_call_fn:     Any = None,
) -> InventoryResult:
    """
    Analyse questionnaire answers and generate preference profiles.

    Primary path: deterministic rule-based computation (always works, no LLM).
    Optional enhancement: LLM-generated profiles when llm_call_fn is provided
    and returns valid JSON.  Falls back to deterministic on any LLM/parse error.

    Parameters
    ----------
    answers         : { "A1": "a", "A2": 3, ... }
    candidate_data  : ATS candidate record
    completed_by    : recruiter user_id
    completion_mode : self_report | recruiter_proxy | interview_guide
    job_context     : optional role context for alignment notes
    llm_call_fn     : callable(prompt: str) -> str  (optional)
    """
    candidate_id   = candidate_data.get("candidate_id", "")
    candidate_name = candidate_data.get("name", "Aday")
    now            = datetime.now(timezone.utc).isoformat()

    result = InventoryResult(
        response_id     = str(uuid.uuid4()),
        candidate_id    = candidate_id,
        candidate_name  = candidate_name,
        completed_by    = completed_by,
        completion_mode = completion_mode,
        completed_at    = now,
        answers         = answers,
        disclaimer      = INVENTORY_DISCLAIMER,
    )

    # ── Primary: deterministic computation (always available) ─────────────────
    _apply_deterministic_profiles(result, answers)

    # ── Optional: LLM enhancement (override deterministic if JSON parseable) ──
    if llm_call_fn is not None:
        prompt = _build_analysis_prompt(
            candidate_name = candidate_name,
            answers        = answers,
            job_context    = job_context,
        )
        try:
            raw = llm_call_fn(prompt)
            _parse_profiles(result, raw)
            logger.info("personality_inventory LLM profiles applied candidate=%s", candidate_id)
        except Exception as exc:
            logger.warning(
                "personality_inventory LLM parse failed (%s) — keeping deterministic profiles",
                exc,
            )
            # Deterministic profiles already applied above; nothing else to do.

    # ── Supervisor validation ──────────────────────────────────────────────────
    issues = _validate_inventory(result)
    if issues:
        result.supervisor_approved = False
        result.supervisor_issues   = issues
    else:
        result.supervisor_approved = True

    return result


def _parse_profiles(result: InventoryResult, raw: str) -> None:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        text  = "\n".join(lines[1:-1]) if lines[-1].strip() == "```" else "\n".join(lines[1:])

    data = json.loads(text)

    def _pp(key: str) -> PreferenceProfile:
        d = data.get(key, {})
        return PreferenceProfile(
            label       = str(d.get("label", "")),
            description = str(d.get("description", "")),
        )

    result.communication_style = _pp("communication_style")
    result.work_style           = _pp("work_style")
    result.collaboration_style  = _pp("collaboration_style")
    result.leadership_tendency  = _pp("leadership_tendency")
    result.adaptability         = _pp("adaptability")
    result.recruiter_insights   = [str(s) for s in data.get("recruiter_insights", [])]
    result.role_alignment_notes = str(data.get("role_alignment_notes", ""))
