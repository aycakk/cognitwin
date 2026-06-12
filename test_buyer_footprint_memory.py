from __future__ import annotations

import builtins
import importlib

import seed_buyer_footprints
import src.pipeline.buyer_footprint_memory as buyer_memory
import src.pipeline.buyer_runner as buyer_runner


def _allowed_decision() -> dict:
    return {
        "allowed": True,
        "budget_total": 2000,
        "used_this_request": 29,
        "total_used": 58,
        "remaining": 1942,
    }


class _FakeCollection:
    def __init__(self) -> None:
        self.rows: list[dict] = []

    def add(self, documents, metadatas=None, ids=None, embeddings=None):
        for index, document in enumerate(documents):
            self.rows.append(
                {
                    "id": ids[index] if ids else f"id-{len(self.rows) + index}",
                    "document": document,
                    "metadata": (metadatas or [{}])[index] if metadatas else {},
                }
            )

    def upsert(self, documents, metadatas=None, ids=None, embeddings=None):
        for index, document in enumerate(documents):
            item_id = ids[index] if ids else f"id-{len(self.rows) + index}"
            metadata = (metadatas or [{}])[index] if metadatas else {}
            existing = next((row for row in self.rows if row["id"] == item_id), None)
            if existing:
                existing["document"] = document
                existing["metadata"] = metadata
            else:
                self.rows.append({"id": item_id, "document": document, "metadata": metadata})

    def count(self) -> int:
        return len(self.rows)

    def query(self, query_texts=None, query_embeddings=None, n_results=5, include=None):
        documents = [row["document"] for row in self.rows][:n_results]
        metadatas = [row["metadata"] for row in self.rows][:n_results]
        distances = [0.11 + index for index, _ in enumerate(documents)]
        return {
            "documents": [documents],
            "metadatas": [metadatas],
            "distances": [distances],
        }

    def get(self, where=None, include=None):
        rows = self.rows
        if where:
            rows = [row for row in rows if all(row["metadata"].get(key) == value for key, value in where.items())]
        return {
            "ids": [row["id"] for row in rows],
            "documents": [row["document"] for row in rows],
            "metadatas": [row["metadata"] for row in rows],
        }

    def delete(self, ids=None):
        ids = set(ids or [])
        self.rows = [row for row in self.rows if row["id"] not in ids]


def test_buyer_footprint_memory_module_imports():
    assert hasattr(buyer_memory, "init_buyer_memory")
    assert hasattr(buyer_memory, "add_buyer_footprint")
    assert hasattr(buyer_memory, "search_buyer_footprints")
    assert hasattr(buyer_memory, "build_buyer_memory_context")


def test_buyer_memory_defaults_to_v2_collection(monkeypatch):
    monkeypatch.delenv("BUYER_MEMORY_COLLECTION", raising=False)
    reloaded = importlib.reload(buyer_memory)
    assert reloaded._COLLECTION_NAME == "buyer_memory_v2"


def test_buyer_embedding_model_falls_back_to_default_embedder(monkeypatch):
    calls: list[str] = []

    class _BrokenClient:
        def __init__(self, host=None):
            self.host = host

        def embeddings(self, model=None, prompt=None):
            calls.append(model)
            raise RuntimeError("model unavailable")

    class _FakeOllamaModule:
        Client = _BrokenClient

    monkeypatch.setenv("BUYER_EMBEDDING_MODEL", "nomic-embed-text")
    monkeypatch.setitem(__import__("sys").modules, "ollama", _FakeOllamaModule())
    monkeypatch.setattr(
        "src.database.chroma_manager._embed_with_ollama",
        lambda texts: [[0.1, 0.2, 0.3] for _ in texts],
    )

    vectors = buyer_memory._embed_texts(["denim query"])

    assert calls == ["nomic-embed-text"]
    assert vectors == [[0.1, 0.2, 0.3]]


def test_build_buyer_memory_context_returns_string(monkeypatch):
    fake_collection = _FakeCollection()
    fake_collection.rows = [
        {
            "id": "general-moq",
            "document": "Buyer avoids high MOQ vendors for seasonal capsule collections.",
            "metadata": {"category": "general", "priority": 4},
        },
        {
            "id": "general-qty",
            "document": "Buyer increases quantity only when demand signal and vendor reliability are both strong.",
            "metadata": {"category": "general", "priority": 3},
        },
    ]

    monkeypatch.setattr(buyer_memory, "init_buyer_memory", lambda: fake_collection)
    monkeypatch.setattr(buyer_memory, "_embed_texts", lambda texts: None)

    context = buyer_memory.build_buyer_memory_context("capsule collection supplier brief")

    assert isinstance(context, str)
    assert "high MOQ" in context
    assert "vendor reliability" in context


def test_build_buyer_memory_context_honors_limit(monkeypatch):
    fake_collection = _FakeCollection()
    fake_collection.rows = [
        {"id": "1", "document": "one", "metadata": {"category": "general", "priority": 5}},
        {"id": "2", "document": "two", "metadata": {"category": "general", "priority": 4}},
        {"id": "3", "document": "three", "metadata": {"category": "general", "priority": 3}},
        {"id": "4", "document": "four", "metadata": {"category": "general", "priority": 2}},
    ]

    monkeypatch.setattr(buyer_memory, "init_buyer_memory", lambda: fake_collection)
    monkeypatch.setattr(buyer_memory, "_embed_texts", lambda texts: None)

    context = buyer_memory.build_buyer_memory_context("general brief", limit=3)

    assert context.splitlines() == ["- one", "- two", "- three"]


def test_build_buyer_memory_context_returns_empty_string_when_chromadb_missing(monkeypatch):
    original_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "chromadb":
            raise ImportError("chromadb missing for test")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    monkeypatch.setattr(buyer_memory, "_COLLECTION", None)
    monkeypatch.setattr(buyer_memory, "_INIT_FAILED", False)

    assert buyer_memory.build_buyer_memory_context("outerwear planning") == ""


def test_seed_buyer_footprints_runs(monkeypatch):
    inserted: list[tuple[str, dict | None]] = []
    fake_collection = _FakeCollection()

    def fake_add(text, metadata=None):
        inserted.append((text, metadata))
        return True

    monkeypatch.setattr(seed_buyer_footprints, "init_buyer_memory", lambda: fake_collection)
    monkeypatch.setattr(seed_buyer_footprints, "add_buyer_footprint", fake_add)

    inserted_count = seed_buyer_footprints.main()

    assert inserted_count == len(seed_buyer_footprints.SEED_FOOTPRINTS)
    assert inserted[0][0] == seed_buyer_footprints.SEED_FOOTPRINTS[0]["text"]
    assert inserted[0][1]["category"] == "general"
    assert inserted[0][1]["doc_id"] == seed_buyer_footprints.SEED_FOOTPRINTS[0]["doc_id"]


def test_seed_cleanup_avoids_legacy_duplicates(monkeypatch):
    fake_collection = _FakeCollection()
    fake_collection.rows = [
        {
            "id": "legacy-random-id",
            "document": seed_buyer_footprints.SEED_FOOTPRINTS[0]["text"],
            "metadata": {"source": "buyer_seed"},
        },
        {
            "id": seed_buyer_footprints.SEED_FOOTPRINTS[0]["doc_id"],
            "document": seed_buyer_footprints.SEED_FOOTPRINTS[0]["text"],
            "metadata": {"source": "buyer_seed"},
        },
    ]

    monkeypatch.setattr(seed_buyer_footprints, "init_buyer_memory", lambda: fake_collection)

    seed_buyer_footprints._cleanup_legacy_seed_duplicates()

    remaining_ids = [row["id"] for row in fake_collection.rows]
    assert "legacy-random-id" not in remaining_ids
    assert seed_buyer_footprints.SEED_FOOTPRINTS[0]["doc_id"] in remaining_ids


def test_buyer_runner_injects_memory_context_before_llm(monkeypatch):
    monkeypatch.setenv("BUYER_LLM_ENABLED", "true")
    monkeypatch.setattr(
        buyer_runner._TOKEN_ECONOMY,
        "evaluate_request",
        lambda session_id=None: _allowed_decision(),
    )
    monkeypatch.setattr(
        buyer_runner,
        "build_buyer_memory_context",
        lambda query, limit=3: "- Buyer prefers reliable suppliers over lowest cost.\n- Buyer reduces order quantity when market demand is uncertain.",
    )

    captured: dict[str, str] = {}

    def fake_llm(messages):
        captured["prompt"] = messages[1]["content"]
        return (
            "Trend / Demand Signal\n"
            "- Kış sezonunda triko tarafında kontrollü alım yaklaşımı öne çıkıyor.\n\n"
            "Purchase Recommendation\n"
            "- Güvenilir tedarikçi ve kontrollü başlangıç alımı tercih edilmelidir.\n\n"
            "Suggested Quantity Range\n"
            "- Önerilen başlangıç aralığı: 120 - 200 adet.\n\n"
            "Assortment Mix\n"
            "- Çekirdek kalite hissi veren stiller ana gövdeyi oluşturmalıdır.\n\n"
            "Vendor RFQ Questions\n"
            "- İplik kompozisyonu nasıl doğrulanıyor?\n"
            "- Pilling ve yıkama dayanımı hangi kalite adımlarıyla kontrol ediliyor?\n\n"
            "Risk Level\n"
            "- Level: Medium\n"
            "- Reason: Tedarik güvenilirliği ve kalite tutarlılığı birlikte izlenmelidir.\n"
        )

    monkeypatch.setattr(buyer_runner, "_invoke_buyer_llm", fake_llm)

    response = buyer_runner.run_buyer_pipeline(
        "Kış sezonu için premium kadın triko koleksiyonu satın alma planı oluştur.",
        session_id="buyer-memory",
    )

    assert "Relevant Buyer Digital Footprints:" in captured["prompt"]
    assert "reliable suppliers over lowest cost" in captured["prompt"]
    assert "- Footprint Memory: Active" in response
    assert "- Retrieved Footprints: 2" in response


def test_buyer_runner_still_works_without_memory(monkeypatch):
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
        lambda messages: (_ for _ in ()).throw(AssertionError("LLM path should remain disabled")),
    )

    response = buyer_runner.run_buyer_pipeline(
        "Yaz sezonu için denim ürünleri satın alma planı hazırla.",
        session_id="buyer-no-memory",
    )

    assert "- Input Focus: Denim" in response
    assert "- Season: Yaz" in response
    assert "Önerilen başlangıç aralığı: 80 - 160 adet." in response


def test_denim_query_reranks_category_relevant_footprints(monkeypatch):
    fake_collection = _FakeCollection()
    fake_collection.rows = [
        {
            "id": "outerwear-risk",
            "document": "Buyer considers delivery delays as High risk for outerwear and knitwear.",
            "metadata": {"category": "outerwear", "priority": 2, "source": "buyer_seed", "type": "risk_rule"},
        },
        {
            "id": "general-reliable",
            "document": "Buyer prefers reliable suppliers over lowest cost.",
            "metadata": {"category": "general", "priority": 4, "source": "buyer_seed", "type": "vendor_preference"},
        },
        {
            "id": "denim-qty",
            "document": "Buyer prefers medium washes and controlled quantities in denim for mid-market brands.",
            "metadata": {"category": "denim", "priority": 5, "source": "buyer_seed", "type": "quantity_rule"},
        },
        {
            "id": "general-assortment",
            "document": "Buyer usually keeps 50% of assortment in core products, 30% in trend products, and 20% in experimental products.",
            "metadata": {"category": "general", "priority": 5, "source": "buyer_seed", "type": "assortment_strategy"},
        },
        {
            "id": "general-moq",
            "document": "Buyer avoids high MOQ vendors for seasonal capsule collections.",
            "metadata": {"category": "general", "priority": 4, "source": "buyer_seed", "type": "vendor_preference"},
        },
        {
            "id": "general-rfq",
            "document": "Buyer asks RFQ questions about MOQ, lead time, quality consistency, defect rate, and reorder flexibility.",
            "metadata": {"category": "general", "priority": 4, "source": "buyer_seed", "type": "rfq_rule"},
        },
        {
            "id": "general-risk",
            "document": "Buyer treats inconsistent sizing as Medium to High risk depending on category.",
            "metadata": {"category": "general", "priority": 2, "source": "buyer_seed", "type": "risk_rule"},
        },
    ]

    monkeypatch.setattr(buyer_memory, "init_buyer_memory", lambda: fake_collection)
    monkeypatch.setattr(buyer_memory, "_embed_texts", lambda texts: None)

    results = buyer_memory.search_buyer_footprints(
        "Sonbahar sezonu için genç kadın denim koleksiyonu satın alma planı oluştur.",
        limit=5,
    )
    top_texts = [item["text"] for item in results]

    assert "Buyer prefers medium washes and controlled quantities in denim for mid-market brands." in top_texts[:3]
    assert "Buyer usually keeps 50% of assortment in core products, 30% in trend products, and 20% in experimental products." in top_texts
    assert "Buyer avoids high MOQ vendors for seasonal capsule collections." in top_texts
    assert "Buyer asks RFQ questions about MOQ, lead time, quality consistency, defect rate, and reorder flexibility." in top_texts
    assert "Buyer prefers reliable suppliers over lowest cost." in top_texts
    assert "Buyer considers delivery delays as High risk for outerwear and knitwear." not in top_texts[:3]
