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

_BUYER_LLM_SYSTEM_PROMPT = """Sen moda satın alma ekipleri için çalışan bir karar destek asistanısın.

Kurallar:
- Yanıt gövdesi doğal ve akıcı Türkçe olsun; başlıklar aynen İngilizce kalsın.
- Sadece şu başlıkları üret: Trend / Demand Signal, Purchase Recommendation, Suggested Quantity Range, Assortment Mix, Vendor RFQ Questions, Risk Level.
- Başlıkları aynen bu yazımla üret; başlıkları değiştirme, yeniden adlandırma, çoğaltma veya atlama.
- Başlıklarda markdown biçimi, kalın yazı veya sonuna iki nokta ekleme.
- Ekstra başlık ve Token Usage ekleme.
- Her bölüm en fazla 2 kısa bullet olsun.
- Promptu tekrar etme.
- Verilmeyen market share, sell-through, stock percentage, customer satisfaction gibi metrikleri uydurma.
- Suggested Quantity Range dışında yeni sayı verme.
- Category ile uyumsuz teknik terim kullanma.
- İngilizce-Türkçe karışık, bozuk ekli veya yapay ifadeler kullanma.
- Zorunlu teknik terimlerde önce Türkçe karşılığı kullan; gerekirse kısaltmayı parantez içinde ver.
- Vendor RFQ Questions bölümünde sadece profesyonel satın alma diliyle, açık ve düzgün soru cümleleri yaz.
- Risk Level sadece Low, Medium veya High + kısa gerekçe olsun.
"""


def _derive_category_guidance(category: str) -> str:
    normalized = (category or "").strip().lower()
    if normalized == "denim":
        return "Terim yönlendirmesi: kumaş ağırlığı, yıkama tipi, indigo tutarlılığı, çekme payı, dikiş dayanımı."
    if normalized == "triko":
        return "Terim yönlendirmesi: iplik kompozisyonu, gauge, pilling, yıkama dayanımı, tuşe."
    if normalized == "aksesuar":
        return "Terim yönlendirmesi: malzeme kalitesi, kaplama dayanımı, renk solması, ambalaj standardı, yüzey tutarlılığı."
    if normalized == "dış giyim":
        return "Terim yönlendirmesi: dolgu/yalıtım, su iticilik, dikiş bantlama, astar, fermuar ve aksesuar kalitesi."
    return "Terim yönlendirmesi: yalnızca tespit edilen kategoriye uygun teknik terimler kullan."


def _derive_quantity_guidance(category: str, budget_signal: str) -> str:
    normalized = (category or "").strip().lower()
    has_budget_signal = "bütçe sinyali alındı" in (budget_signal or "").lower()
    if normalized == "denim":
        return "Adet yönlendirmesi: başlangıç aralığı 80-160; bütçe varsa 120-220."
    if normalized == "triko":
        return "Adet yönlendirmesi: başlangıç aralığı 80-140; bütçe varsa 120-200."
    if normalized == "aksesuar":
        return "Adet yönlendirmesi: başlangıç aralığı 150-300; bütçe varsa 250-500."
    if normalized == "dış giyim":
        return "Adet yönlendirmesi: başlangıç aralığı 40-90; bütçe varsa 60-120."
    if has_budget_signal:
        return "Adet yönlendirmesi: kontrollü orta ölçekli aralık öner."
    return "Adet yönlendirmesi: net bütçe yoksa temkinli aralık öner."


def _derive_risk_guidance(category: str, user_message: str) -> str:
    normalized = (category or "").strip().lower()
    lowered = (user_message or "").lower()
    if any(token in lowered for token in ("yeni tedarik", "yeni üretici", "teslimat geçmişi bilinmeyen", "teslimat geçmişi bilinmiyor", "tedarik süresi belirsiz", "lead time belirsiz", "yüksek hacim", "high volume")):
        return "Risk yönlendirmesi: yeni tedarikçi, belirsiz teslimat, belirsiz termin süresi veya yüksek hacimde High seç."
    if normalized == "dış giyim":
        return "Risk yönlendirmesi: dış giyimde risk en az Medium olmalı."
    if normalized == "aksesuar":
        return "Risk yönlendirmesi: aksesuar test alımlarında Low veya Medium olabilir."
    if normalized == "denim":
        return "Risk yönlendirmesi: standart denim taleplerinde varsayılan risk Medium."
    if normalized == "triko":
        return "Risk yönlendirmesi: standart triko taleplerinde varsayılan risk Medium."
    return "Risk yönlendirmesi: risk düzeyi yalnız brief ve kategori sinyaline göre belirlenmeli."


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
        return "Risk sinyali özeti: belirtilmedi."
    return "Risk sinyali özeti: " + ", ".join(signals) + "."


def _buyer_llm_enabled() -> bool:
    return os.environ.get("BUYER_LLM_ENABLED", "").strip().lower() in {"1", "true", "yes", "on"}


def _buyer_llm_timeout_seconds() -> float:
    raw = (os.environ.get("BUYER_LLM_TIMEOUT_SECONDS", "45") or "45").strip()
    try:
        value = float(raw)
    except ValueError:
        return 45.0
    return value if value > 0 else 45.0


def _detect_season(text: str) -> str:
    normalized = _match_text(text)
    season_patterns = (
        (r"\bilk\s*bahar\b|\bilkbahar\b|\bspring\b", "İlkbahar"),
        (r"\byaz\b|\bsummer\b", "Yaz"),
        (r"\bson\s*bahar\b|\bsonbahar\b|\bautumn\b|\bfall\b", "Sonbahar"),
        (r"\bkis\b|\bki[sş]\b|\bwinter\b", "Kış"),
    )
    for pattern, label in season_patterns:
        if re.search(pattern, normalized, re.I):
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
    normalized = _match_text(text)
    if "[financial_masked]" in normalized:
        return "Bütçe sinyali alındı (tutar gizlilik katmanında maskelendi)."
    has_currency = bool(
        re.search(
            r"(?:[$€₺]\s*\d[\d.,\s]*|\b\d[\d.,\s]*\s*(?:tl|try|usd|eur|dolar|euro)\b|\bbutce\s*\d[\d.,\s]*(?:bin|milyon|m|k)?\s*(?:tl|try|usd|eur|dolar|euro)?\b|\b\d[\d.,\s]*\s*(?:bin|milyon|m|k)\s*(?:tl|try|usd|eur|dolar|euro)\b)",
            normalized,
            re.I,
        )
    )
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
        f"Kullanıcı özeti: {user_message.strip() or 'Genel koleksiyon için analiz talebi.'}\n"
        f"Sezon: {season}\n"
        f"Kategori: {category}\n"
        f"Bütçe sinyali: {budget_signal}\n"
        f"{_derive_category_guidance(category)}\n"
        f"{_derive_quantity_guidance(category, budget_signal)}\n"
        f"{_derive_risk_guidance(category, user_message)}\n"
        f"{_derive_risk_signal_summary(user_message)}\n"
        "Yanıt kuralları: kısa yaz; bölüm başına en fazla 2 bullet kullan; kullanıcı promptunu tekrar etme; ek başlık ekleme; Quantity Range dışında sayı uydurma; Token Usage yazma.\n"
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
        normalized = raw_line.strip().strip("*").strip().rstrip(":").strip()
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


_WORDING_REPLACEMENTS = (
    (r"\bquality consistency\b", "kalite tutarlılığı"),
    (r"\bfinish consistency\b", "yüzey tutarlılığı"),
    (r"\blead time\b", "termin süresi"),
    (r"\breliable delivery\b", "teslimat güvenilirliği"),
    (r"\breliable supplier\b", "güvenilir tedarikçi"),
    (r"\brepeat supplier\b", "tekrarlı çalışılan tedarikçi"),
    (r"\bproven supplier\b", "performansı kanıtlanmış tedarikçi"),
    (r"\breorder flexibility\b", "yeniden sipariş esnekliği"),
    (r"\bdemand signal\b", "talep sinyali"),
    (r"\bquantity band\b", "adet aralığı"),
    (r"\bbudget\b", "bütçe"),
    (r"\btrend product(s)?\b", "trend ürünler"),
    (r"\bcore product(s)?\b", "çekirdek ürünler"),
    (r"\bexperimental product(s)?\b", "deneme ürünleri"),
    (r"\bservice\b", "hizmet düzeyi"),
    (r"\binterest\b", "ilgi"),
    (r"\bprioritized\b", "önceliklendirilmeli"),
    (r"\bprioritized alınmalıdır\b", "önceliklendirilmelidir"),
    (r"\bprevious experience\b", "geçmiş deneyim"),
    (r"\bagain-reorder flexibilityi\b", "yeniden sipariş esnekliği"),
    (r"\bexperiment etme\b", "deneme"),
    (r"\blütfediniz\b", "belirtir misiniz"),
)


def _polish_turkish_wording(text: str, heading: str) -> str:
    polished = (text or "").strip()
    if not polished:
        return polished

    for pattern, replacement in _WORDING_REPLACEMENTS:
        polished = re.sub(pattern, replacement, polished, flags=re.I)

    polished = re.sub(r"([A-Za-zÇĞİÖŞÜçğıöşü]+)'nizi", r"\1", polished)
    polished = re.sub(r"([A-Za-zÇĞİÖŞÜçğıöşü]+)'inizi", r"\1", polished)
    polished = re.sub(r"([A-Za-zÇĞİÖŞÜçğıöşü]+)'i\b", r"\1", polished)
    polished = re.sub(r"([A-Za-zÇĞİÖŞÜçğıöşü]+)'ini\b", r"\1", polished)
    polished = re.sub(r"\s{2,}", " ", polished)

    if heading == "Vendor RFQ Questions":
        normalized_lines: list[str] = []
        for raw_line in polished.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(("- ", "* ")):
                prefix, body = line[:2], line[2:].strip()
                if body and not body.endswith("?"):
                    body = body.rstrip(".:;") + "?"
                normalized_lines.append(prefix + body)
            else:
                normalized_lines.append(line)
        polished = "\n".join(normalized_lines)

    return polished.strip()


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
            "- Materyal görünümü ve yüzey tutarlılığı, ürün algısını doğrudan etkileyen ana sinyaller arasında."
        )
    if normalized == "dış giyim":
        return (
            f"- {season} sezonunda dış giyim tarafında koruma, fonksiyon ve teslim takvimi birlikte değerlendirilmelidir.\n"
            "- Teknik performans beklentisi ve sezon baskısı, talep yorumunda ana belirleyicidir."
        )
    return (
        f"- {season} sezonu için kullanıcı özeti, kontrollü ve kategori odaklı bir alım planı ihtiyacına işaret ediyor.\n"
        "- Talep sinyali yalnız kullanıcı tarafından verilen nitel bilgiler üzerinden yorumlanıyor."
    )


def _safe_purchase_block(category: str, budget_signal: str) -> str:
    normalized = _category_key(category)
    if normalized == "denim":
        return (
            "- Ana siluetlerde çekirdek kalıpları koruyup yıkama seçeneklerini kontrollü biçimde genişletmek uygun olur.\n"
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
            "- Ürün dağılımında çekirdek kalıplar ana gövdeyi oluştururken yıkama ve siluet farklılaşması kontrollü tutulmalı.\n"
            "- Açılışta ticari güveni yüksek kalıplar önde, daha deneysel yüzey uygulamaları ise sınırlı tutulmalı."
        )
    if normalized == "triko":
        return (
            "- Ürün dağılımında çekirdek kalite hissi veren stiller ana gövdeyi oluşturmalı.\n"
            "- Renk, tuşe ve yüzey etkisi farklılaşması kontrollü katmanlar halinde açılmalı."
        )
    if normalized == "aksesuar":
        return (
            "- Ürün dağılımında kolay kombinlenen materyal ve yüzeyler ana gövdeyi oluşturmalı.\n"
            "- Dikkat çeken trend parçalar tamamlayıcı katmanda ve daha kontrollü tutulmalı."
        )
    if normalized == "dış giyim":
        return (
            "- Ürün dağılımında ticari güveni yüksek çekirdek dış giyim siluetleri ana gövdeyi oluşturmalı.\n"
            "- Teknik detay ve trim farklılaşması destekleyici katmanda kontrollü ilerlemeli."
        )
    return (
        "- Ürün dağılımı, ticari güveni yüksek çekirdek ürünler ile daha sınırlı deneme parçaları arasında dengelenmeli.\n"
        "- Veri eksik olduğu için oran verilmeden nitel bir mix yaklaşımı öneriliyor."
    )


def _safe_rfq_block(category: str) -> str:
    normalized = _category_key(category)
    if normalized == "denim":
        return (
            "- Hedef kumaş ağırlığı (oz) aralığı nedir?\n"
            "- Yıkama tipi parti bazında nasıl tutarlı tutuluyor?\n"
            "- Indigo tutarlılığı, çekme payı ve renk haslığı nasıl doğrulanıyor?\n"
            "- Dikiş dayanımı ve kalıp onayı hangi kalite adımlarıyla güvence altına alınıyor?"
        )
    if normalized == "triko":
        return (
            "- Kullanılacak iplik kompozisyonu ve elyaf karışım oranı nedir?\n"
            "- Gauge ve gramaj tutarlılığı nasıl kontrol ediliyor?\n"
            "- Pilling ve yıkama dayanımı hangi kalite adımlarıyla doğrulanıyor?\n"
            "- Tuşe ve ölçü stabilitesi toplu üretimde nasıl korunuyor?"
        )
    if normalized == "aksesuar":
        return (
            "- Kullanılacak ana materyal ve yüzey kalitesi nasıl tanımlanıyor?\n"
            "- Kaplama dayanımı ve renk solması nasıl test ediliyor?\n"
            "- Ambalaj standardı ve minimum sipariş miktarı (MOQ) nedir?\n"
            "- Parti bazında yüzey tutarlılığı nasıl kontrol ediliyor?"
        )
    if normalized == "dış giyim":
        return (
            "- Dolgu veya yalıtım spesifikasyonu nasıl doğrulanıyor?\n"
            "- Su iticilik ve dikiş bantlama performansı hangi yöntemle kontrol ediliyor?\n"
            "- Astar, fermuar ve aksesuar kalitesi toplu üretimde nasıl güvence altına alınıyor?\n"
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
        block = _polish_turkish_wording(block, heading)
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
    for heading in ("Trend / Demand Signal", "Purchase Recommendation", "Assortment Mix", "Vendor RFQ Questions"):
        sanitized[heading] = _polish_turkish_wording(sanitized.get(heading, ""), heading)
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
                options={"temperature": 0.2, "top_p": 0.9, "num_predict": 360},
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
        memory_context = build_buyer_memory_context(source_text, limit=3)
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
