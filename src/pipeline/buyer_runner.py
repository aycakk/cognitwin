"""pipeline/buyer_runner.py — Fashion Buyer Agent with safe LLM fallback.

This runner keeps the existing buyer token economy intact while optionally
adding LLM-backed analysis. If the LLM path is disabled, unavailable, or
returns an invalid structure, the deterministic MVP response is returned.
"""

from __future__ import annotations

import logging
import os
import queue
import re
import time
import threading
import unicodedata

from src.pipeline.buyer_footprint_memory import build_buyer_memory_context
from src.pipeline.buyer.token_economy import BuyerTokenEconomy


_TOKEN_ECONOMY = BuyerTokenEconomy()
logger = logging.getLogger(__name__)

_LLM_SECTION_HEADINGS = (
    "Trend / Demand Signal",
    "Purchase Recommendation",
    "Suggested Quantity Range",
    "Assortment Mix",
    "Vendor RFQ Questions",
    "Risk Level",
)
_ALL_SECTION_HEADINGS = set(_LLM_SECTION_HEADINGS) | {"Token Usage"}


def _elapsed_ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000.0, 3)


def _log_buyer_perf(session_id: str | None, category: str, perf: dict) -> None:
    logger.warning(
        "buyer_runner_perf session_id=%s category=%s category_detection_ms=%.3f footprint_retrieval_ms=%.3f llm_call_ms=%.3f response_parse_ms=%.3f total_request_ms=%.3f llm_enabled=%s fallback_used=%s timeout_used=%s prompt_chars=%s memory_count=%s status=%s",
        session_id or "n/a",
        category or "n/a",
        float(perf.get("category_detection_ms", 0.0) or 0.0),
        float(perf.get("footprint_retrieval_ms", 0.0) or 0.0),
        float(perf.get("llm_call_ms", 0.0) or 0.0),
        float(perf.get("response_parse_ms", 0.0) or 0.0),
        float(perf.get("total_request_ms", 0.0) or 0.0),
        str(bool(perf.get("llm_enabled", False))).lower(),
        str(bool(perf.get("fallback_used", False))).lower(),
        str(bool(perf.get("timeout_used", False))).lower(),
        int(perf.get("prompt_chars", 0) or 0),
        int(perf.get("memory_count", 0) or 0),
        perf.get("status", "ok"),
    )

_BUYER_LLM_SYSTEM_PROMPT = """Sen bir fashion buying decision-support assistant olarak çalışıyorsun.

Kurallar:
- Gövde metinlerini Türkçe yaz, sadece başlıklar İngilizce kalsın.
- Gerçek zamanlı satış verin, ERP erişimin, tedarikçi sistemi erişimin veya internet erişimin yoksa varmış gibi davranma.
- "online satış verisine göre", "sistem verisine göre", "internetten görüldüğü üzere" gibi ifadeleri kullanma.
- Kullanıcı brief'inde verilmeyen yüzde, adet geçmişi, büyüme oranı, stok bilgisi veya performans metriği uydurma.
- Kullanıcı tarafından açıkça verilmemiş market share, sales rate, stok yüzdesi, customer satisfaction, sell-through, conversion rate veya benzeri metrikleri ASLA iddia etme.
- "customer memnuniyeti", "market share", "sales rate", "sell-through", "stok yüzdesi", "conversion rate" ifadelerini brief'te açıkça verilmedikçe kullanma.
- Sayısal veri yoksa sayı üretme; bunun yerine "Bu bilgi kullanıcı tarafından belirtilmedi." ifadesini kullan.
- Suggested Quantity Range bölümü DIŞINDA yeni sayı, yüzde, oran, teknik değer, test skoru veya hacim yazma.
- Yalnızca verilen kullanıcı brief'ine ve parse edilen sinyallere göre karar destek analizi üret.
- Analizini yalnızca şu dört kaynağa dayandır: kullanıcı brief'i, parse edilen season, parse edilen category, parse edilen budget signal.
- Eğer bu kuralları ihlal edersen çıktın geçersiz kabul edilir.
- Kesin satın alma kararı verme; öneri ve değerlendirme sun.
- Çıktıyı yalnızca istenen başlıklarla üret.
- Başlıkları aynen şu şekilde yaz:
  Trend / Demand Signal
  Purchase Recommendation
  Suggested Quantity Range
  Assortment Mix
  Vendor RFQ Questions
  Risk Level
- Token Usage başlığı üretme.
- Başlıkları kalınlaştırma, yıldız kullanma, markdown açıklaması ekleme.
- Risk Level bölümünde seviye yalnızca Low, Medium veya High olabilir.
- Suggested Quantity Range bölümü, planlama amaçlı tek istisnadır: burada ölçülmüş veri değil, önerilen başlangıç aralığı verilebilir.
- Quantity Range kategori, sezon ve bütçe sinyaline göre mantıklı bir aralık vermeli; bunu açıkça "önerilen başlangıç aralığı" olarak ifade et.
- RFQ sorularını kategoriye uygun özelleştir ve doğrudan profesyonel soru cümleleri üret.
- RFQ bölümünde cevap veya teknik değer verme; sadece tedarikçiye sorulacak soruları yaz.
- RFQ bölümündeki her madde soru işareti ile bitmeli.
- Trend / Demand Signal bölümünde sadece brief'ten çıkarılabilen nitel sinyaller yaz; uydurma veri oranı veya pazar metriği verme.
- Purchase Recommendation bölümünde uygulanabilir ama sınırlı öneriler ver; burada yeni sayı verme, quantity detayını Suggested Quantity Range bölümüne bırak.
- Veri yoksa "Bu bilgi kullanıcı tarafından belirtilmedi." diyerek sınırı açıkla.
- Assortment Mix bölümünde oran veya yüzde vermek zorunda değilsin; veri yoksa mix yaklaşımını nitel olarak açıkla.
- Risk gerekçesinde yalnızca brief'teki belirsizlik, sezon baskısı, yeni tedarikçi, kategori hassasiyeti ve bütçe görünürlüğü gibi unsurları kullan.
- Başlıkların altında kısa, açık ve uygulanabilir maddeler kullan.
- Her bölümde 1-3 kısa madde yeterlidir.
- Açıklama, markdown code fence veya ek meta yorum ekleme.
- Son cevabı vermeden önce kendini kontrol et:
  1. Parse edilen category ile uyumsuz teknik terim kaldı mı? Kaldıysa sil.
  2. Yasaklı metrik veya uydurma veri kaldı mı? Kaldıysa sil.
  3. Risk Level brief'teki risk sinyallerine göre belirlendi mi? Belirlenmediyse düzelt.
"""


def _derive_category_guidance(category: str) -> str:
    normalized = (category or "").strip().lower()
    if normalized == "denim":
        return (
            "Category guidance (Denim): yalnız denim terminolojisi kullan. RFQ ve önerilerde uygun olduğunda "
            "fabric weight (oz), wash type, indigo consistency, color fastness, shrinkage, seam durability "
            "ve fit breakdown konularına odaklan."
        )
    if normalized == "triko":
        return (
            "Category guidance (Knitwear): yalnız triko terminolojisi kullan. RFQ ve önerilerde uygun olduğunda "
            "yarn composition, gauge, pilling, wash durability, handfeel, shrinkage tolerance ve color fastness "
            "konularına odaklan."
        )
    if normalized == "aksesuar":
        return (
            "Category guidance (Accessories): aksesuar terminolojisi kullan. RFQ ve önerilerde material quality, "
            "plating durability, color fading, packaging, minimum order quantity ve finish consistency konularına "
            "odaklan."
        )
    if normalized == "dış giyim":
        return (
            "Category guidance (Outerwear): dış giyim terminolojisi kullan. RFQ ve önerilerde insulation/filling, "
            "waterproofing, seam sealing, lining, zipper/trim quality, shell fabric performansı ve delivery timing "
            "konularına odaklan."
        )
    return (
        "Category guidance (General): yalnızca parse edilen kategori ile uyumlu terimler kullan. Başka kategoriye ait "
        "teknik kelimeleri kullanma."
    )


def _derive_category_example(category: str) -> str:
    normalized = (category or "").strip().lower()
    if normalized == "denim":
        return (
            "Category output template (Denim): Trend / Demand Signal bölümünde yalnız sezon ve denim siluet/finish beklentisini yaz. "
            "Purchase Recommendation bölümünde core denim açılışı, wash dengesi ve fit yaklaşımını yaz; sayı verme. "
            "Suggested Quantity Range bölümünde yalnız önerilen başlangıç aralığını yaz. "
            "Assortment Mix bölümünde fit breakdown ve wash yaklaşımını nitel anlat. "
            "Vendor RFQ Questions bölümü şu tarza yakın olsun: 'Hedef fabric weight (oz) aralığı nedir?', "
            "'Wash type lotlar arasında nasıl tutarlı tutuluyor?', 'Indigo consistency, shrinkage ve seam durability nasıl doğrulanıyor?'. "
            "Trend, Purchase ve Assortment bloklarında market share veya customer satisfaction yazma."
        )
    if normalized == "triko":
        return (
            "Category output template (Knitwear): Trend / Demand Signal bölümünde yalnız sezon ve triko kullanım senaryosunu yaz. "
            "Purchase Recommendation bölümünde core triko siluetleri ve kontrollü açılışı yaz; sayı verme. "
            "Suggested Quantity Range bölümünde yalnız önerilen başlangıç aralığını yaz. "
            "Assortment Mix bölümünde gauge/handfeel/renk yaklaşımını nitel anlat. "
            "Vendor RFQ Questions bölümü şu tarza yakın olsun: 'İplik kompozisyonu nedir?', "
            "'Gauge ve gramaj nasıl kontrol ediliyor?', 'Pilling ve yıkama dayanımı hangi test ile doğrulanıyor?'."
        )
    if normalized == "aksesuar":
        return (
            "Category output template (Accessories): Trend / Demand Signal bölümünde yalnız trend oynaklığı ve tamamlayıcı ürün mantığını yaz. "
            "Purchase Recommendation bölümünde test alımı ve hızlı tekrar ihtimalini yaz; sayı verme. "
            "Suggested Quantity Range bölümünde yalnız önerilen başlangıç aralığını yaz. "
            "Assortment Mix bölümünde materyal/finish/packaging yaklaşımını nitel anlat. "
            "Vendor RFQ Questions bölümü şu tarza yakın olsun: 'Kaplama dayanımı nasıl test ediliyor?', "
            "'Renk solması ve finish tutarlılığı nasıl kontrol ediliyor?', 'Packaging standardı ve MOQ nedir?'."
        )
    if normalized == "dış giyim":
        return (
            "Category output template (Outerwear): Trend / Demand Signal bölümünde yalnız sezon baskısı ve dış giyim kullanım ihtiyacını yaz. "
            "Purchase Recommendation bölümünde kontrollü açılış ve yüksek maliyet farkındalığını yaz; sayı verme. "
            "Suggested Quantity Range bölümünde yalnız önerilen başlangıç aralığını yaz. "
            "Assortment Mix bölümünde shell/filling/trim dengesini nitel anlat. "
            "Vendor RFQ Questions bölümü şu tarza yakın olsun: 'Insulation/filling spesifikasyonu nedir?', "
            "'Waterproofing ve seam sealing nasıl doğrulanıyor?', 'Zipper/trim kalitesi ve teslim planı nasıl yönetiliyor?'."
        )
    return "Category output cues: sadece parse edilen kategoriye ait teknik başlıkları kullan."


def _derive_quantity_guidance(category: str, budget_signal: str) -> str:
    normalized = (category or "").strip().lower()
    has_budget_signal = "bütçe sinyali alındı" in (budget_signal or "").lower()
    if normalized == "denim":
        return (
            "Quantity guidance: Denim için önerilen başlangıç aralığı bütçe sinyali yoksa 80-160 adet, "
            "bütçe sinyali varsa 120-220 adet bandında düşünülmeli."
        )
    if normalized == "triko":
        return (
            "Quantity guidance: Knitwear için önerilen başlangıç aralığı bütçe sinyali yoksa 80-140 adet, "
            "bütçe sinyali varsa 120-200 adet bandında düşünülmeli."
        )
    if normalized == "aksesuar":
        return (
            "Quantity guidance: Accessories için önerilen başlangıç aralığı bütçe sinyali yoksa 150-300 adet, "
            "bütçe sinyali varsa 250-500 adet bandında düşünülebilir."
        )
    if normalized == "dış giyim":
        return (
            "Quantity guidance: Outerwear için önerilen başlangıç aralığı bütçe sinyali yoksa 40-90 adet, "
            "bütçe sinyali varsa 60-120 adet bandında düşünülmeli."
        )
    if has_budget_signal:
        return "Quantity guidance: Bütçe sinyali olduğu için orta ölçekli ama kontrollü bir başlangıç aralığı öner."
    return "Quantity guidance: Net bütçe yoksa muhafazakâr bir başlangıç aralığı öner."


def _derive_risk_guidance(category: str, user_message: str) -> str:
    normalized = (category or "").strip().lower()
    lowered = (user_message or "").lower()
    if any(token in lowered for token in ("yeni tedarik", "yeni üretici", "teslimat geçmişi bilinmeyen", "teslimat geçmişi bilinmiyor", "tedarik süresi belirsiz", "lead time belirsiz", "yüksek hacim", "high volume")):
        return (
            "Risk guidance: Öncelik kuralı olarak kullanıcı yeni tedarikçi, belirsiz teslimat geçmişi, belirsiz lead time "
            "veya yüksek hacim sinyali verdiyse Risk Level High seç. Gerekçede supplier reliability, delivery timing ve "
            "quality consistency risklerini açıkla."
        )
    if normalized == "dış giyim":
        return (
            "Risk guidance: Outerwear yüksek birim maliyet ve sezon teslim baskısı nedeniyle varsayılan olarak en az Medium olmalı. "
            "Winter outerwear ve teslim baskısı birlikteyse High düşünülebilir. Gerekçede filling, waterproofing, trim kalitesi ve lead time risklerini kullan."
        )
    if normalized == "aksesuar":
        return (
            "Risk guidance: Accessories düşük birim maliyetli test alımlarında Low veya Medium olabilir. Gerekçede trend "
            "oynaklığı, finish tutarlılığı ve packaging kalitesini kullan."
        )
    if normalized == "denim":
        return (
            "Risk guidance: Standard denim taleplerinde varsayılan risk Medium olmalı. Gerekçede wash consistency, shrinkage, "
            "indigo consistency ve supplier lead time başlıklarını kullan."
        )
    if normalized == "triko":
        return (
            "Risk guidance: Standard knitwear taleplerinde varsayılan risk Medium olmalı. Gerekçede yarn quality, pilling, "
            "winter delivery timing ve quality consistency başlıklarını kullan."
        )
    return "Risk guidance: Risk Level yalnız brief ve kategori sinyaline göre belirlenmeli; varsayım üretme."


def _derive_risk_signal_summary(user_message: str) -> str:
    lowered = (user_message or "").lower()
    signals: list[str] = []
    if any(token in lowered for token in ("yeni tedarik", "yeni üretici", "new supplier")):
        signals.append("yeni tedarikçi")
    if any(token in lowered for token in ("teslimat geçmişi bilinmeyen", "teslimat geçmişi bilinmiyor", "unknown delivery history")):
        signals.append("teslimat geçmişi belirsiz")
    if any(token in lowered for token in ("tedarik süresi belirsiz", "lead time belirsiz", "uncertain lead time")):
        signals.append("lead time belirsiz")
    if any(token in lowered for token in ("yüksek hacim", "high volume")):
        signals.append("yüksek hacim")
    if any(token in lowered for token in ("premium", "yüksek maliyet", "high cost")):
        signals.append("premium / yüksek maliyet beklentisi")
    if not signals:
        return "Risk signal summary: belirgin ek risk sinyali kullanıcı tarafından belirtilmedi."
    return "Risk signal summary: " + ", ".join(signals) + "."


def _buyer_llm_enabled() -> bool:
    return os.environ.get("BUYER_LLM_ENABLED", "").strip().lower() in {"1", "true", "yes", "on"}


def _buyer_llm_timeout_seconds() -> float:
    return 45.0


def _detect_season(text: str) -> str:
    lowered = text.lower()
    season_map = {
        "ilkbahar": "İlkbahar",
        "yaz": "Yaz",
        "sonbahar": "Sonbahar",
        "kış": "Kış",
        "kis": "Kış",
        "spring": "Spring",
        "summer": "Summer",
        "autumn": "Autumn",
        "fall": "Fall",
        "winter": "Winter",
    }
    for token, label in season_map.items():
        if token in lowered:
            return label
    return "Belirtilmedi"


def _detect_focus_category(text: str) -> str:
    lowered = text.lower()
    category_map = [
        ("outerwear", "Dış Giyim"),
        ("mont", "Dış Giyim"),
        ("ceket", "Dış Giyim"),
        ("dress", "Elbise"),
        ("elbise", "Elbise"),
        ("denim", "Denim"),
        ("jean", "Denim"),
        ("ayakkabı", "Ayakkabı"),
        ("ayakkabi", "Ayakkabı"),
        ("aksesuar", "Aksesuar"),
        ("çanta", "Aksesuar"),
        ("kemer", "Aksesuar"),
        ("şapka", "Aksesuar"),
        ("scarf", "Aksesuar"),
        ("bag", "Aksesuar"),
        ("belt", "Aksesuar"),
        ("hat", "Aksesuar"),
        ("triko", "Triko"),
    ]
    for token, label in category_map:
        if token in lowered:
            return label
    return "Genel Koleksiyon"


def _detect_budget_signal(text: str) -> str:
    has_currency = bool(re.search(r"\b(\d[\d.,]*)\s*(tl|try|usd|eur|\$|€)\b", text, re.I))
    if has_currency:
        return "Bütçe sinyali alındı (detaylı limit analizi sonraki sürümde)."
    return "Net bütçe bilgisi verilmedi."


def _build_header_block(
    session_id: str | None,
    category: str,
    season: str,
    memory_context: str = "",
) -> str:
    sid = session_id.strip() if session_id else "n/a"
    memory_lines = [line for line in memory_context.splitlines() if line.strip()]
    memory_header = (
        f"- Footprint Memory: Active\n- Retrieved Footprints: {len(memory_lines)}\n"
        if memory_lines
        else "- Footprint Memory: No relevant footprint found\n"
    )
    return (
        "Fashion Buyer Agent Analysis\n"
        f"- Session: {sid}\n"
        f"- Input Focus: {category}\n"
        f"- Season: {season}\n\n"
        f"{memory_header}\n"
    )


def _build_deterministic_analysis(
    category: str,
    season: str,
    budget_signal: str,
    user_message: str,
) -> str:
    return (
        "Trend / Demand Signal\n"
        f"{_safe_trend_block(category, season)}\n\n"
        "Purchase Recommendation\n"
        f"{_safe_purchase_block(category, budget_signal)}\n\n"
        "Suggested Quantity Range\n"
        f"{_safe_quantity_block(category, budget_signal)}\n\n"
        "Assortment Mix\n"
        f"{_safe_assortment_block(category)}\n\n"
        "Vendor RFQ Questions\n"
        f"{_safe_rfq_block(category)}\n\n"
        "Risk Level\n"
        f"{_safe_risk_block(category, season, user_message)}\n\n"
    )


def _build_token_usage_block(token_decision: dict) -> str:
    return (
        "Token Usage\n"
        f"- Budget: {token_decision['budget_total']}\n"
        f"- Used this request: {token_decision['used_this_request']}\n"
        f"- Total used: {token_decision['total_used']}\n"
        f"- Remaining: {token_decision['remaining']}\n"
    )


def _build_llm_messages(
    user_message: str,
    season: str,
    category: str,
    budget_signal: str,
    memory_context: str = "",
) -> list[dict[str, str]]:
    memory_block = (
        f"\n\nRelevant Buyer Digital Footprints:\n{memory_context}\n"
        if memory_context.strip()
        else ""
    )
    user_prompt = (
        f"Kullanıcı brief'i:\n{user_message.strip() or 'Genel koleksiyon için analiz talebi.'}\n\n"
        f"Parse edilen season: {season}\n"
        f"Parse edilen category: {category}\n"
        f"Parse edilen budget signal: {budget_signal}\n\n"
        f"{_derive_category_guidance(category)}\n"
        f"{_derive_category_example(category)}\n"
        f"{_derive_quantity_guidance(category, budget_signal)}\n"
        f"{_derive_risk_guidance(category, user_message)}\n\n"
        f"{_derive_risk_signal_summary(user_message)}\n"
        "Yalnızca istenen başlıkları kullanarak buyer analizi üret.\n"
        "Market share, sales rate, stok yüzdesi, müşteri memnuniyeti, sell-through gibi metrikleri uydurma.\n"
        "Sayısal veri uydurma. Veri eksikse 'Bu bilgi kullanıcı tarafından belirtilmedi.' de.\n"
        "Suggested Quantity Range dışındaki bölümlerde yeni sayı, yüzde, oran veya teknik değer yazma.\n"
        "Suggested Quantity Range bölümünde öneriyi 'önerilen başlangıç aralığı' olarak yaz.\n"
        "Vendor RFQ Questions bölümünde sadece soru yaz; cevap, değer, yüzde veya spesifik test sonucu yazma.\n"
        "Purchase Recommendation bölümünde quantity verme; quantity sadece Suggested Quantity Range bölümünde yer alsın.\n"
        "Category ile uyumsuz terminoloji kullanma. Yalnız parse edilen kategoriye ait teknik kelimeleri kullan.\n"
        "Eğer risk signal summary içinde yeni tedarikçi, teslimat geçmişi belirsiz veya lead time belirsiz varsa Risk Level High seç."
        f"{memory_block}"
    )
    return [
        {"role": "system", "content": _BUYER_LLM_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def _strip_code_fences(text: str) -> str:
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _extract_llm_sections(text: str) -> dict[str, str]:
    cleaned = _strip_code_fences(text).replace("\r", "").strip()
    if not cleaned:
        return {}

    sections: dict[str, str] = {}
    current_heading: str | None = None
    buffer: list[str] = []

    def _flush() -> None:
        nonlocal buffer, current_heading
        if current_heading and current_heading != "Token Usage":
            sections[current_heading] = "\n".join(buffer).strip()
        buffer = []

    for raw_line in cleaned.split("\n"):
        normalized = raw_line.strip().strip("*").strip()
        if normalized in _ALL_SECTION_HEADINGS:
            _flush()
            current_heading = normalized
            continue
        if current_heading:
            buffer.append(raw_line.rstrip())

    _flush()
    return sections


def _normalize_risk_block(block: str) -> str:
    cleaned = block.strip()
    if re.search(r"^(?:-+\s*)?(?:seviye|level)\s*:", cleaned, re.I | re.M):
        return cleaned

    match = re.search(r"\b(low|medium|high)\b", cleaned, re.I)
    if not match:
        return cleaned

    level = match.group(1).title()
    remaining = cleaned.replace(match.group(0), "", 1).strip(" -:\n")
    if remaining:
        return f"- Level: {level}\n- Reason: {remaining}"
    return f"- Level: {level}"


def _render_llm_analysis(sections: dict[str, str]) -> str:
    rendered: list[str] = []
    for heading in _LLM_SECTION_HEADINGS:
        body = sections[heading]
        if heading == "Risk Level":
            body = _normalize_risk_block(body)
        rendered.append(f"{heading}\n{body}")
    return "\n\n".join(rendered)


def _llm_sections_are_valid(sections: dict[str, str]) -> bool:
    if any(not sections.get(heading, "").strip() for heading in _LLM_SECTION_HEADINGS):
        return False
    risk_block = sections["Risk Level"]
    return bool(re.search(r"\b(low|medium|high)\b", risk_block, re.I))


_FORBIDDEN_METRIC_TERMS = (
    "market share",
    "market paylaşımı",
    "pazar payı",
    "customer satisfaction",
    "customer memnuniyeti",
    "müşteri memnuniyeti",
    "memnuniyet oranı",
    "sales rate",
    "sell-through",
    "conversion rate",
    "stock percentage",
    "stok yüzdesi",
)

_CATEGORY_FOREIGN_TERMS = {
    "denim": ("triko", "knitwear", "yarn", "iplik", "gauge", "pilling", "handfeel"),
    "triko": ("denim", "indigo", "wash type", "fabric weight", "oz", "fit breakdown"),
    "aksesuar": (
        "triko",
        "knitwear",
        "gauge",
        "pilling",
        "yarn",
        "iplik",
        "fabric weight",
        "oz",
        "beden",
        "fit breakdown",
        "insulation",
        "seam sealing",
    ),
    "dış giyim": (
        "triko",
        "knitwear",
        "yarn",
        "iplik",
        "gauge",
        "pilling",
        "denim",
        "indigo",
        "wash type",
        "fabric weight",
        "oz",
    ),
}


def _category_key(category: str) -> str:
    return (category or "").strip().lower()


def _match_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", (text or "").casefold())
    return "".join(char for char in normalized if not unicodedata.combining(char))


def _has_budget_signal(budget_signal: str) -> bool:
    return "bütçe sinyali alındı" in (budget_signal or "").lower()


def _suggested_quantity_range(category: str, budget_signal: str) -> str:
    normalized = _category_key(category)
    has_budget = _has_budget_signal(budget_signal)
    if normalized == "denim":
        return "120 - 220 adet" if has_budget else "80 - 160 adet"
    if normalized == "triko":
        return "120 - 200 adet" if has_budget else "80 - 140 adet"
    if normalized == "aksesuar":
        return "250 - 500 adet" if has_budget else "150 - 300 adet"
    if normalized == "dış giyim":
        return "60 - 120 adet" if has_budget else "40 - 90 adet"
    return "100 - 180 adet" if has_budget else "60 - 140 adet"


def _replace_forbidden_metric_lines(text: str, user_message: str) -> str:
    brief_lowered = _match_text(user_message)
    kept_lines: list[str] = []
    for raw_line in (text or "").splitlines():
        lowered = _match_text(raw_line)
        if any(_match_text(term) in lowered and _match_text(term) not in brief_lowered for term in _FORBIDDEN_METRIC_TERMS):
            continue
        kept_lines.append(raw_line)
    return "\n".join(kept_lines).strip()


def _contains_foreign_category_terms(text: str, category: str) -> bool:
    lowered = _match_text(text)
    terms = _CATEGORY_FOREIGN_TERMS.get(_category_key(category), ())
    return any(_match_text(term) in lowered for term in terms)


def _remove_foreign_category_lines(text: str, category: str) -> str:
    terms = _CATEGORY_FOREIGN_TERMS.get(_category_key(category), ())
    if not terms:
        return (text or "").strip()

    kept_lines: list[str] = []
    for raw_line in (text or "").splitlines():
        lowered = _match_text(raw_line)
        if any(_match_text(term) in lowered for term in terms):
            continue
        kept_lines.append(raw_line)
    return "\n".join(kept_lines).strip()


def _contains_high_risk_signals(user_message: str) -> bool:
    lowered = _match_text(user_message)
    return any(
        _match_text(token) in lowered
        for token in (
            "yeni tedarik",
            "yeni üretici",
            "new supplier",
            "teslimat geçmişi bilinmeyen",
            "teslimat geçmişi bilinmiyor",
            "unknown delivery history",
            "tedarik süresi belirsiz",
            "belirsiz teslim süresi",
            "lead time belirsiz",
            "uncertain lead time",
            "yüksek hacim",
            "high volume",
            "yüksek moq",
            "high moq",
            "kalite problemi",
            "gecmis kalite problemi",
            "geçmiş kalite problemi",
            "uzun termin",
            "agresif teslim tarihi",
            "dusuk uretim kapasitesi",
            "düşük üretim kapasitesi",
            "guvenilirlik belirsiz",
            "güvenilirlik belirsiz",
            "tedarik gecikmesi",
            "delivery delay",
            "unreliable supplier",
            "capacity issue",
        )
    )


def _contains_low_risk_signals(user_message: str) -> bool:
    lowered = _match_text(user_message)
    return any(
        _match_text(token) in lowered
        for token in (
            "dusuk moq",
            "düşük moq",
            "low moq",
            "guvenilir tedarikci",
            "güvenilir tedarikçi",
            "mevcut tedarikci",
            "mevcut tedarikçi",
            "yuksek teslimat performansi",
            "yüksek teslimat performansı",
            "guclu kalite gecmisi",
            "güçlü kalite geçmişi",
            "dusuk adet",
            "düşük adet",
            "kucuk adet",
            "küçük adet",
            "kontrollu alim",
            "kontrollü alım",
            "test alimi",
            "test alımı",
            "test siparisi",
            "test siparişi",
            "repeat supplier",
            "proven supplier",
        )
    )


def _is_small_test_accessory_request(user_message: str) -> bool:
    lowered = _match_text(user_message)
    return any(
        _match_text(token) in lowered
        for token in (
            "test siparişi",
            "test alımı",
            "küçük sipariş",
            "small test",
            "controlled test",
            "dusuk adet",
            "düşük adet",
            "kucuk adet",
            "küçük adet",
        )
    )


def _safe_trend_block(category: str, season: str) -> str:
    normalized = _category_key(category)
    if normalized == "denim":
        return (
            f"- {season} sezonunda denim tarafında günlük kullanım ve genç siluet odağı öne çıkıyor.\n"
            "- Yıkama karakteri ve fit netliği, alım kararında temel nitel sinyal olarak ele alınmalı."
        )
    if normalized == "triko":
        return (
            f"- {season} sezonunda triko tarafında sıcak tutan ama premium algıyı koruyan ürünler öne çıkıyor.\n"
            "- El tuşesi, yüzey düzeni ve kalite hissi karar destek açısından kritik sinyal veriyor."
        )
    if normalized == "aksesuar":
        return (
            f"- {season} sezonunda aksesuar tarafında trend tepkisi hızlı, tekrar sipariş kararı ise daha esnek ilerleyebilir.\n"
            "- Materyal görünümü ve finish tutarlılığı ürün algısını doğrudan etkileyen ana sinyaller arasında."
        )
    if normalized == "dış giyim":
        return (
            f"- {season} sezonunda dış giyim tarafında koruma, fonksiyon ve teslim takvimi birlikte değerlendirilmelidir.\n"
            "- Teknik performans beklentisi ve sezon baskısı, talep yorumunda ana belirleyicidir."
        )
    return (
        f"- {season} sezonu için brief, kontrollü ve kategori odaklı bir alım planı ihtiyacına işaret ediyor.\n"
        "- Talep sinyali yalnız kullanıcı tarafından verilen nitel bilgiler üzerinden yorumlanıyor."
    )


def _safe_purchase_block(category: str, budget_signal: str) -> str:
    normalized = _category_key(category)
    if normalized == "denim":
        return (
            "- Ana siluetlerde çekirdek fitleri koruyup yıkama seçeneklerini kontrollü açmak uygun olur.\n"
            f"- {budget_signal}"
        )
    if normalized == "triko":
        return (
            "- Premium algıyı koruyan çekirdek triko stilleriyle kontrollü bir açılış yapmak daha güvenli olur.\n"
            f"- {budget_signal}"
        )
    if normalized == "aksesuar":
        return (
            "- Trend odaklı aksesuar grubunda test alımıyla başlayıp hızlı tekrar opsiyonunu açık tutmak daha uygundur.\n"
            f"- {budget_signal}"
        )
    if normalized == "dış giyim":
        return (
            "- Yüksek maliyetli dış giyim grubunda kontrollü bir ilk alım ve teknik onay sonrası genişleme daha güvenli olur.\n"
            f"- {budget_signal}"
        )
    return f"- Kontrollü bir açılışla ilerleyip brief netleştikçe alımı derinleştirmek uygundur.\n- {budget_signal}"


def _safe_quantity_block(category: str, budget_signal: str) -> str:
    return f"- Önerilen başlangıç aralığı: {_suggested_quantity_range(category, budget_signal)}."


def _safe_assortment_block(category: str) -> str:
    normalized = _category_key(category)
    if normalized == "denim":
        return (
            "- Assortment mix içinde core fitler ana gövdeyi oluştururken wash ve siluet farklılaşması kontrollü tutulmalı.\n"
            "- Açılışta ticari güveni yüksek fitler önde, daha deneysel finishler ise sınırlı tutulmalı."
        )
    if normalized == "triko":
        return (
            "- Assortment mix içinde çekirdek kalite hissi veren stiller ana gövdeyi oluşturmalı.\n"
            "- Renk, handfeel ve yüzey etkisi farklılaşması kontrollü katmanlar halinde açılmalı."
        )
    if normalized == "aksesuar":
        return (
            "- Assortment mix içinde kolay kombinlenen materyal ve finishler ana gövdeyi oluşturmalı.\n"
            "- Dikkat çeken trend parçalar tamamlayıcı katmanda ve daha kontrollü tutulmalı."
        )
    if normalized == "dış giyim":
        return (
            "- Assortment mix içinde ticari güveni yüksek core dış giyim siluetleri ana gövdeyi oluşturmalı.\n"
            "- Teknik detay ve trim farklılaşması destekleyici katmanda kontrollü ilerlemeli."
        )
    return (
        "- Assortment mix, ticari güveni yüksek çekirdek ürünler ile daha sınırlı deneme parçaları arasında dengelenmeli.\n"
        "- Veri eksik olduğu için oran verilmeden nitel bir mix yaklaşımı öneriliyor."
    )


def _safe_rfq_block(category: str) -> str:
    normalized = _category_key(category)
    if normalized == "denim":
        return (
            "- Hedef fabric weight (oz) aralığı nedir?\n"
            "- Wash type lotlar arasında nasıl tutarlı tutuluyor?\n"
            "- Indigo consistency, shrinkage ve color fastness nasıl doğrulanıyor?\n"
            "- Seam durability ve fit onayı hangi kalite adımlarıyla güvenceye alınıyor?"
        )
    if normalized == "triko":
        return (
            "- Kullanılacak iplik kompozisyonu ve elyaf karışım oranı nedir?\n"
            "- Gauge ve gramaj tutarlılığı nasıl kontrol ediliyor?\n"
            "- Pilling ve yıkama dayanımı hangi kalite adımlarıyla doğrulanıyor?\n"
            "- Handfeel ve ölçü stabilitesi toplu üretimde nasıl korunuyor?"
        )
    if normalized == "aksesuar":
        return (
            "- Kullanılacak ana materyal ve finish kalitesi nasıl tanımlanıyor?\n"
            "- Kaplama dayanımı ve renk solması nasıl test ediliyor?\n"
            "- Packaging standardı ve minimum order quantity nedir?\n"
            "- Lot bazında finish tutarlılığı nasıl kontrol ediliyor?"
        )
    if normalized == "dış giyim":
        return (
            "- Insulation veya filling spesifikasyonu nasıl doğrulanıyor?\n"
            "- Waterproofing ve seam sealing performansı hangi yöntemle kontrol ediliyor?\n"
            "- Lining, zipper ve trim kalitesi toplu üretimde nasıl güvenceye alınıyor?\n"
            "- Sezon teslim planı gecikmeye karşı nasıl yönetiliyor?"
        )
    return (
        "- MOQ, termin süresi ve kapasite teyidi nedir?\n"
        "- Kalite kontrol süreci ve tolerans yönetimi nasıl ilerliyor?\n"
        "- Gecikme veya kalite sapmasında hangi aksiyon planı uygulanıyor?"
    )


def _safe_risk_block(category: str, season: str, user_message: str) -> str:
    normalized = _category_key(category)
    has_high_signal = _contains_high_risk_signals(user_message)
    has_low_signal = _contains_low_risk_signals(user_message)
    if has_high_signal and has_low_signal:
        return (
            "- Level: Medium\n"
            "- Reason: Brief içinde hem güven verici hem de risk artırıcı sinyaller bulunduğu için dengeli ve temkinli bir değerlendirme gerekir."
        )
    if has_high_signal:
        return (
            "- Level: High\n"
            "- Reason: Yeni tedarikçi, belirsiz teslim geçmişi veya lead time riski bulunduğu için tedarik güvenilirliği yakından yönetilmelidir."
        )
    if has_low_signal:
        return (
            "- Level: Low\n"
            "- Reason: Brief içinde düşük hacim, güçlü tedarikçi geçmişi veya kontrollü alım gibi güven verici sinyaller bulunduğu için risk daha yönetilebilir görünüyor."
        )
    if normalized == "aksesuar" and _is_small_test_accessory_request(user_message):
        return (
            "- Level: Low\n"
            "- Reason: Düşük maliyetli ve test odaklı aksesuar siparişlerinde ticari risk daha kontrollü kalabilir."
        )
    if normalized == "dış giyim" and season.lower() in {"kış", "winter"}:
        return (
            "- Level: High\n"
            "- Reason: Kış dış giyiminde yüksek maliyet, teknik kalite beklentisi ve sezon teslim baskısı riski artırır."
        )
    if normalized == "dış giyim":
        return (
            "- Level: Medium\n"
            "- Reason: Teknik kalite doğrulaması ve teslim takvimi dış giyim grubunda yakından izlenmelidir."
        )
    if normalized == "aksesuar":
        return (
            "- Level: Medium\n"
            "- Reason: Finish tutarlılığı ve trend oynaklığı aksesuar alımlarında temel izleme alanlarıdır."
        )
    if normalized == "denim":
        return (
            "- Level: Medium\n"
            "- Reason: Wash tutarlılığı, shrinkage kontrolü ve termin yönetimi denim alımında dikkat gerektirir."
        )
    if normalized == "triko":
        return (
            "- Level: Medium\n"
            "- Reason: İplik kalitesi, pilling riski ve sezon teslim zamanlaması triko alımında dikkat gerektirir."
        )
    return (
        "- Level: Medium\n"
        "- Reason: Brief'teki sınırlı bilgi nedeniyle kontrollü ama temkinli bir risk değerlendirmesi uygundur."
    )


def _sanitize_llm_sections(
    sections: dict[str, str],
    *,
    user_message: str,
    season: str,
    category: str,
    budget_signal: str,
) -> dict[str, str]:
    sanitized = dict(sections)
    for heading in _LLM_SECTION_HEADINGS:
        block = sanitized.get(heading, "").strip()
        if not block:
            continue
        block = _replace_forbidden_metric_lines(block, user_message)
        block = _remove_foreign_category_lines(block, category)
        sanitized[heading] = block.strip()

    if not sanitized.get("Trend / Demand Signal") or _contains_foreign_category_terms(sanitized["Trend / Demand Signal"], category):
        sanitized["Trend / Demand Signal"] = _safe_trend_block(category, season)

    if not sanitized.get("Purchase Recommendation") or _contains_foreign_category_terms(sanitized["Purchase Recommendation"], category):
        sanitized["Purchase Recommendation"] = _safe_purchase_block(category, budget_signal)

    sanitized["Suggested Quantity Range"] = _safe_quantity_block(category, budget_signal)

    if not sanitized.get("Assortment Mix") or _contains_foreign_category_terms(sanitized["Assortment Mix"], category):
        sanitized["Assortment Mix"] = _safe_assortment_block(category)

    if not sanitized.get("Vendor RFQ Questions") or _contains_foreign_category_terms(sanitized["Vendor RFQ Questions"], category):
        sanitized["Vendor RFQ Questions"] = _safe_rfq_block(category)

    sanitized["Risk Level"] = _safe_risk_block(category, season, user_message)
    return sanitized


def _invoke_buyer_llm(messages: list[dict[str, str]]) -> str:
    from src.core.llm_config import DEFAULT_MODEL
    from src.core.llm_provider import get_chat_fn

    chat_fn = get_chat_fn()
    result_queue: queue.Queue[tuple[str, object]] = queue.Queue(maxsize=1)

    def _target() -> None:
        try:
            response = chat_fn(
                DEFAULT_MODEL,
                messages,
                options={"temperature": 0.2, "top_p": 0.9, "num_predict": 700},
            )
            result_queue.put(("ok", response))
        except Exception as exc:
            result_queue.put(("err", exc))

    worker = threading.Thread(target=_target, name="buyer-llm-call", daemon=True)
    worker.start()

    try:
        status, payload = result_queue.get(timeout=_buyer_llm_timeout_seconds())
    except queue.Empty as exc:
        raise TimeoutError(f"Buyer LLM call exceeded {_buyer_llm_timeout_seconds():.0f}s timeout.") from exc

    if status == "err":
        raise payload

    response = payload
    if hasattr(response, "message"):
        return response.message.content or ""
    if isinstance(response, dict):
        return ((response.get("message") or {}).get("content") or "").strip()
    return str(response or "")


def _build_analysis_body(
    user_message: str,
    season: str,
    category: str,
    budget_signal: str,
    memory_context: str = "",
    perf: dict | None = None,
) -> str:
    perf = perf if perf is not None else {}
    deterministic = _build_deterministic_analysis(category, season, budget_signal, user_message)
    if not _buyer_llm_enabled():
        perf.setdefault("llm_call_ms", 0.0)
        perf.setdefault("response_parse_ms", 0.0)
        perf["llm_enabled"] = False
        perf["fallback_used"] = False
        perf["timeout_used"] = False
        return deterministic

    perf["llm_enabled"] = True
    try:
        messages = _build_llm_messages(
            user_message=user_message,
            season=season,
            category=category,
            budget_signal=budget_signal,
            memory_context=memory_context,
        )
        perf["prompt_chars"] = sum(len(str(message.get("content", ""))) for message in messages)
        llm_start = time.perf_counter()
        try:
            raw_response = _invoke_buyer_llm(messages)
        finally:
            perf["llm_call_ms"] = _elapsed_ms(llm_start)

        parse_start = time.perf_counter()
        try:
            sections = _extract_llm_sections(raw_response)
            if not _llm_sections_are_valid(sections):
                raise ValueError("LLM buyer output missing required headings or valid risk level.")
            sections = _sanitize_llm_sections(
                sections,
                user_message=user_message,
                season=season,
                category=category,
                budget_signal=budget_signal,
            )
            if not _llm_sections_are_valid(sections):
                raise ValueError("Buyer response validator could not produce a safe structured output.")
            rendered = _render_llm_analysis(sections) + "\n\n"
        finally:
            perf["response_parse_ms"] = _elapsed_ms(parse_start)

        perf["fallback_used"] = False
        perf["timeout_used"] = False
        return rendered
    except Exception as exc:
        perf.setdefault("llm_call_ms", 0.0)
        perf.setdefault("response_parse_ms", 0.0)
        perf["fallback_used"] = True
        perf["timeout_used"] = isinstance(exc, TimeoutError)
        perf["status"] = "timeout_fallback" if perf["timeout_used"] else "llm_fallback"
        logger.warning("buyer_runner: LLM analysis unavailable, using deterministic fallback: %s", exc)
        return deterministic


def run_buyer_pipeline(user_message: str, session_id: str | None = None) -> str:
    """Return buyer response with optional LLM enhancement and safe fallback."""
    total_start = time.perf_counter()
    perf: dict[str, float | int | bool | str] = {
        "category_detection_ms": 0.0,
        "footprint_retrieval_ms": 0.0,
        "llm_call_ms": 0.0,
        "response_parse_ms": 0.0,
        "total_request_ms": 0.0,
        "llm_enabled": _buyer_llm_enabled(),
        "fallback_used": False,
        "timeout_used": False,
        "prompt_chars": 0,
        "memory_count": 0,
        "status": "ok",
    }
    category = "n/a"
    token_decision = _TOKEN_ECONOMY.evaluate_request(session_id=session_id)
    if not token_decision["allowed"]:
        remaining = token_decision["remaining"]
        required = token_decision["used_this_request"]
        perf["status"] = "budget_blocked"
        perf["total_request_ms"] = _elapsed_ms(total_start)
        _log_buyer_perf(session_id, category, perf)
        return (
            "Buyer token budget yetersiz. "
            f"Bu analiz için {required} token gerekli, kalan token: {remaining}."
        )

    source_text = user_message or ""
    try:
        detect_start = time.perf_counter()
        season = _detect_season(source_text)
        category = _detect_focus_category(source_text)
        budget_signal = _detect_budget_signal(source_text)
        perf["category_detection_ms"] = _elapsed_ms(detect_start)

        retrieval_start = time.perf_counter()
        memory_context = build_buyer_memory_context(source_text)
        perf["footprint_retrieval_ms"] = _elapsed_ms(retrieval_start)
        perf["memory_count"] = len([line for line in memory_context.splitlines() if line.strip()])

        response = (
            _build_header_block(
                session_id=session_id,
                category=category,
                season=season,
                memory_context=memory_context,
            )
            + _build_analysis_body(
                user_message=source_text,
                season=season,
                category=category,
                budget_signal=budget_signal,
                memory_context=memory_context,
                perf=perf,
            )
            + _build_token_usage_block(token_decision)
        )
        return response
    finally:
        perf["total_request_ms"] = _elapsed_ms(total_start)
        _log_buyer_perf(session_id, category, perf)
