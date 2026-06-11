from __future__ import annotations

import time

import src.pipeline.buyer_runner as buyer_runner
import src.core.llm_provider as llm_provider


def _allowed_decision() -> dict:
    return {
        "allowed": True,
        "budget_total": 500,
        "used_this_request": 29,
        "total_used": 58,
        "remaining": 442,
    }


def test_buyer_runner_uses_deterministic_output_when_llm_flag_disabled(monkeypatch):
    monkeypatch.delenv("BUYER_LLM_ENABLED", raising=False)
    monkeypatch.setattr(
        buyer_runner._TOKEN_ECONOMY,
        "evaluate_request",
        lambda session_id=None: _allowed_decision(),
    )
    monkeypatch.setattr(buyer_runner, "build_buyer_memory_context", lambda query, limit=3: "")
    monkeypatch.setattr(
        buyer_runner,
        "_invoke_buyer_llm",
        lambda messages: (_ for _ in ()).throw(AssertionError("LLM path should stay disabled")),
    )

    response = buyer_runner.run_buyer_pipeline(
        "Kış sezonu için outerwear satın alma planı oluştur. Budget: 50000 USD.",
        session_id="buyer-test",
    )

    assert "- Input Focus: Dış Giyim" in response
    assert "- Season: Kış" in response
    assert "- Footprint Memory: No relevant footprint found" in response
    assert "Önerilen başlangıç aralığı: 60 - 120 adet." in response
    assert "- Budget: 500" in response


def test_buyer_runner_uses_llm_output_when_enabled(monkeypatch):
    monkeypatch.setenv("BUYER_LLM_ENABLED", "true")
    monkeypatch.setattr(
        buyer_runner._TOKEN_ECONOMY,
        "evaluate_request",
        lambda session_id=None: _allowed_decision(),
    )
    monkeypatch.setattr(buyer_runner, "build_buyer_memory_context", lambda query, limit=3: "")

    def _fake_llm(messages):
        prompt = messages[1]["content"]
        assert "Sezon: Kış" in prompt
        assert "Kategori: Dış Giyim" in prompt
        assert "Bütçe sinyali: Bütçe sinyali alındı" in prompt
        assert "Yanıt kuralları:" in prompt
        return (
            "Trend / Demand Signal\n"
            "- Kış sezonunda dış giyim talebi hava koşullarına bağlı olarak güçlenebilir.\n"
            "- Yeni tedarikçiyle kontrollü başlangıç önerilir.\n\n"
            "Purchase Recommendation\n"
            "- Çekirdek mont modellerinde temkinli ama görünür bir açılış alımı planlayın.\n"
            "- Bütçe net olduğu için test ve core ürünleri iki faza bölün.\n\n"
            "Suggested Quantity Range\n"
            "- Başlangıç siparişi: 90 - 140 adet.\n\n"
            "Assortment Mix\n"
            "- Core %55 / Hızlı tekrar %25 / Trend test %20.\n\n"
            "Vendor RFQ Questions\n"
            "1. Dolum, su iticilik ve astar kalite standardı nasıl doğrulanıyor?\n"
            "2. MOQ ve teslimat bölme opsiyonu var mı?\n\n"
            "Risk Level\n"
            "- Seviye: High\n"
            "- Gerekçe: Yeni tedarikçi ve kış sezonu teslim baskısı.\n\n"
            "Token Usage\n"
            "- Budget: 9999\n"
        )

    monkeypatch.setattr(buyer_runner, "_invoke_buyer_llm", _fake_llm)

    response = buyer_runner.run_buyer_pipeline(
        "Kış sezonu için outerwear satın alma planı oluştur. Budget: 50000 USD.",
        session_id="buyer-llm",
    )

    assert "Önerilen başlangıç aralığı: 60 - 120 adet." in response
    assert "- Level: High" in response
    assert "Dolum, su iticilik" in response
    assert "- Budget: 500" in response
    assert "- Budget: 9999" not in response
    assert "- Footprint Memory: No relevant footprint found" in response


def test_buyer_runner_falls_back_when_llm_output_is_unstructured(monkeypatch):
    monkeypatch.setenv("BUYER_LLM_ENABLED", "true")
    monkeypatch.setattr(
        buyer_runner._TOKEN_ECONOMY,
        "evaluate_request",
        lambda session_id=None: _allowed_decision(),
    )
    monkeypatch.setattr(
        buyer_runner,
        "_invoke_buyer_llm",
        lambda messages: "Bu cevap gerekli buyer headinglerini içermiyor.",
    )

    response = buyer_runner.run_buyer_pipeline(
        "Yaz sezonu için denim ürünleri satın alma planı hazırla.",
        session_id="buyer-fallback",
    )

    assert "- Input Focus: Denim" in response
    assert "- Season: Yaz" in response
    assert "Önerilen başlangıç aralığı: 80 - 160 adet." in response
    assert "- Level: Medium" in response


def test_buyer_runner_returns_budget_message_when_session_budget_is_insufficient(monkeypatch):
    monkeypatch.setenv("BUYER_LLM_ENABLED", "true")
    monkeypatch.setattr(
        buyer_runner._TOKEN_ECONOMY,
        "evaluate_request",
        lambda session_id=None: {
            "allowed": False,
            "budget_total": 100,
            "used_this_request": 29,
            "total_used": 87,
            "remaining": 13,
        },
    )
    monkeypatch.setattr(
        buyer_runner,
        "_invoke_buyer_llm",
        lambda messages: (_ for _ in ()).throw(AssertionError("Budget block should short-circuit LLM")),
    )

    response = buyer_runner.run_buyer_pipeline(
        "Genel koleksiyon satın alma planı oluştur.",
        session_id="buyer-budget",
    )

    assert response == "Buyer token budget yetersiz. Bu analiz için 29 token gerekli, kalan token: 13."


def test_buyer_runner_times_out_to_deterministic_fallback(monkeypatch):
    monkeypatch.setenv("BUYER_LLM_ENABLED", "true")
    monkeypatch.setattr(
        buyer_runner._TOKEN_ECONOMY,
        "evaluate_request",
        lambda session_id=None: _allowed_decision(),
    )
    monkeypatch.setattr(buyer_runner, "build_buyer_memory_context", lambda query, limit=3: "- Buyer prefers reliable suppliers over lowest cost.")
    monkeypatch.setattr(buyer_runner, "_buyer_llm_timeout_seconds", lambda: 0.01)

    def _slow_chat_fn(model, messages, **kwargs):
        time.sleep(0.05)
        return {"message": {"content": "Bu cevap geç döndü."}}

    monkeypatch.setattr(llm_provider, "get_chat_fn", lambda: _slow_chat_fn)

    response = buyer_runner.run_buyer_pipeline(
        "Kış sezonu için kadın triko koleksiyonu satın alma planı oluştur.",
        session_id="buyer-timeout",
    )

    assert "- Input Focus: Triko" in response
    assert "- Footprint Memory: Active" in response
    assert "- Retrieved Footprints: 1" in response
    assert "Önerilen başlangıç aralığı: 80 - 140 adet." in response


def test_buyer_runner_timeout_reads_env(monkeypatch):
    monkeypatch.setenv("BUYER_LLM_TIMEOUT_SECONDS", "90")
    assert buyer_runner._buyer_llm_timeout_seconds() == 90.0


def test_buyer_runner_timeout_invalid_env_falls_back(monkeypatch):
    monkeypatch.setenv("BUYER_LLM_TIMEOUT_SECONDS", "oops")
    assert buyer_runner._buyer_llm_timeout_seconds() == 45.0


def test_buyer_runner_limits_memory_context_to_three(monkeypatch):
    monkeypatch.setenv("BUYER_LLM_ENABLED", "true")
    monkeypatch.setattr(
        buyer_runner._TOKEN_ECONOMY,
        "evaluate_request",
        lambda session_id=None: _allowed_decision(),
    )
    captured: dict[str, object] = {}

    def _fake_memory(query, limit=5):
        captured["query"] = query
        captured["limit"] = limit
        return "- one\n- two\n- three"

    monkeypatch.setattr(buyer_runner, "build_buyer_memory_context", _fake_memory)
    monkeypatch.setattr(
        buyer_runner,
        "_invoke_buyer_llm",
        lambda messages: (
            "Trend / Demand Signal\n"
            "- Denim talebi kontrollü ilerliyor.\n\n"
            "Purchase Recommendation\n"
            "- Kontrollü açılış önerilir.\n\n"
            "Suggested Quantity Range\n"
            "- Önerilen başlangıç aralığı: 80 - 160 adet.\n\n"
            "Assortment Mix\n"
            "- Core fitler önde tutulmalı.\n\n"
            "Vendor RFQ Questions\n"
            "- Wash type lotlar arasında nasıl tutarlı tutuluyor?\n\n"
            "Risk Level\n"
            "- Level: Medium\n"
            "- Reason: Wash tutarlılığı izlenmelidir.\n"
        ),
    )

    buyer_runner.run_buyer_pipeline(
        "Sonbahar sezonu için denim satın alma planı oluştur.",
        session_id="buyer-memory-limit",
    )

    assert captured["limit"] == 3


def test_buyer_runner_polishes_mixed_language_output(monkeypatch):
    monkeypatch.setenv("BUYER_LLM_ENABLED", "true")
    monkeypatch.setattr(
        buyer_runner._TOKEN_ECONOMY,
        "evaluate_request",
        lambda session_id=None: _allowed_decision(),
    )
    monkeypatch.setattr(buyer_runner, "build_buyer_memory_context", lambda query, limit=3: "")
    monkeypatch.setattr(
        buyer_runner,
        "_invoke_buyer_llm",
        lambda messages: (
            "Trend / Demand Signal\n"
            "- Denim tarafında demand signal güçlü görünüyor.\n\n"
            "Purchase Recommendation\n"
            "- Core products ile kontrollü başlangıç önerilir.\n\n"
            "Suggested Quantity Range\n"
            "- Başlangıç siparişi: 80 - 160 adet.\n\n"
            "Assortment Mix\n"
            "- Trend products ve experimental products dengeli tutulmalı.\n\n"
            "Vendor RFQ Questions\n"
            "- quality consistency'nizi nasıl doğruluyorsunuz.\n"
            "- reorder flexibility hakkında bilgi verin.\n\n"
            "Risk Level\n"
            "- Level: Medium\n"
            "- Reason: Wash tutarlılığı izlenmelidir.\n"
        ),
    )

    response = buyer_runner.run_buyer_pipeline(
        "Sonbahar sezonu için denim satın alma planı oluştur.",
        session_id="buyer-wording",
    )

    assert "denim tarafında demand signal" not in response.casefold()
    assert "core products" not in response.casefold()
    assert "trend products" not in response.casefold()
    assert "quality consistency'nizi" not in response.casefold()
    assert "reorder flexibility" not in response.casefold()
    assert "kalite tutarlılığı" in response.casefold()
    assert "yeniden sipariş esnekliği" in response.casefold()
    assert "?" in response


def test_buyer_runner_detects_accessory_aliases():
    assert buyer_runner._detect_focus_category("Küçük çanta ve kemer koleksiyonu planla.") == "Aksesuar"
    assert buyer_runner._detect_focus_category("Summer hat and scarf assortment hazırla.") == "Aksesuar"


def test_buyer_runner_detects_season_variants_in_turkish_labels():
    assert buyer_runner._detect_season("ilkbahar sezonu için plan oluştur") == "İlkbahar"
    assert buyer_runner._detect_season("ilk bahar koleksiyonu satın alma planı") == "İlkbahar"
    assert buyer_runner._detect_season("spring collection buying plan") == "İlkbahar"
    assert buyer_runner._detect_season("autumn denim buying plan") == "Sonbahar"
    assert buyer_runner._detect_season("winter outerwear satın alma planı") == "Kış"


def test_buyer_runner_detects_budget_signal_variants():
    assert "Bütçe sinyali alındı" in buyer_runner._detect_budget_signal("Bütçe 500.000 TL")
    assert "Bütçe sinyali alındı" in buyer_runner._detect_budget_signal("Bütçe 500000 TL")
    assert "Bütçe sinyali alındı" in buyer_runner._detect_budget_signal("₺500.000 ile satın alma planı oluştur")
    assert "Bütçe sinyali alındı" in buyer_runner._detect_budget_signal("bütçe 500 bin TL")
    assert "Bütçe sinyali alındı" in buyer_runner._detect_budget_signal("Budget 50,000 USD")
    assert "Bütçe sinyali alındı" in buyer_runner._detect_budget_signal("Bütçe [FINANCIAL_MASKED].")


def test_buyer_runner_pipeline_uses_detected_season_and_budget_variants(monkeypatch):
    monkeypatch.delenv("BUYER_LLM_ENABLED", raising=False)
    monkeypatch.setattr(
        buyer_runner._TOKEN_ECONOMY,
        "evaluate_request",
        lambda session_id=None: _allowed_decision(),
    )
    monkeypatch.setattr(buyer_runner, "build_buyer_memory_context", lambda query, limit=3: "")

    response = buyer_runner.run_buyer_pipeline(
        "Spring denim koleksiyonu için bütçe 500 bin TL ile satın alma planı oluştur.",
        session_id="buyer-parse-variants",
    )

    assert "- Season: İlkbahar" in response
    assert "Net bütçe bilgisi verilmedi." not in response


def test_buyer_runner_fallback_preserves_masked_budget_signal(monkeypatch):
    monkeypatch.setenv("BUYER_LLM_ENABLED", "true")
    monkeypatch.setattr(
        buyer_runner._TOKEN_ECONOMY,
        "evaluate_request",
        lambda session_id=None: _allowed_decision(),
    )
    monkeypatch.setattr(buyer_runner, "build_buyer_memory_context", lambda query, limit=3: "")
    monkeypatch.setattr(
        buyer_runner,
        "_invoke_buyer_llm",
        lambda messages: "Bu cevap gerekli buyer headinglerini içermiyor.",
    )

    response = buyer_runner.run_buyer_pipeline(
        "2026 İlkbahar sezonu için kadın aksesuar koleksiyonu planlıyorum. Bütçe [FINANCIAL_MASKED]. Mevcut tedarikçi ile devam edeceğim.",
        session_id="buyer-budget-fallback",
    )

    assert "- Input Focus: Aksesuar" in response
    assert "- Season: İlkbahar" in response
    assert "Net bütçe bilgisi verilmedi." not in response
    assert "Bütçe sinyali alındı" in response


def test_buyer_runner_expands_low_medium_high_risk_keywords():
    low_block = buyer_runner._safe_risk_block(
        "Aksesuar",
        "Yaz",
        "Düşük adetli aksesuar alımı planla. Güvenilir mevcut tedarikçi kullanılacak. Teslimat performansı yüksek. MOQ düşük. Kalite geçmişi güçlü.",
    )
    high_block = buyer_runner._safe_risk_block(
        "Dış Giyim",
        "Kış",
        "Yüksek MOQ, belirsiz teslim süresi, geçmiş kalite problemleri ve düşük üretim kapasitesi olan yeni bir tedarikçiden kış outerwear alımı planla.",
    )
    medium_block = buyer_runner._safe_risk_block(
        "Denim",
        "Sonbahar",
        "Orta bütçeli denim koleksiyonu için kontrollü satın alma planı oluştur.",
    )

    assert "- Level: Low" in low_block
    assert "- Level: High" in high_block
    assert "- Level: Medium" in medium_block
