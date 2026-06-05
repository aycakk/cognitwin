import logging
import os
import json
import uuid
import chromadb
from datetime import datetime
from typing import Optional

logger = logging.getLogger(__name__)

# Chroma telemetry kapat (Terminal kirliliğini engeller)
os.environ["ANONYMIZED_TELEMETRY"] = "False"
os.environ["CHROMA_TELEMETRY"] = "False"

# ---------------------------------------------------------------------------
# Namespace → collection name map.
# "academic" keeps the historical name for backward compatibility so that
# existing ChromaDB data on disk is found without migration.
# ---------------------------------------------------------------------------
NAMESPACE_MAP: dict[str, str] = {
    "academic":               "academic_memory",               # student path — original collection name
    "developer":              "developer_memory",              # developer path — isolated from student data
    "agile":                  "agile_memory",                  # future scrum/agile documents
    "persona_student":        "persona_student_memory",        # per-student personal footprints (user_hash filtered)
    "persona_product_owner":  "persona_product_owner_memory",  # Personal PO Agent footprints (user_hash filtered)
}

# ---------------------------------------------------------------------------
# Namespaces that use Ollama for embeddings.
#
# ChromaDB's DefaultEmbeddingFunction downloads an ONNX sentence-transformer
# model from HuggingFace on first use.  In Docker that download fails (DNS
# blocked / no internet) with "Name or service not known" or a read timeout.
#
# For the persona_student namespace we pre-compute embeddings via the local
# Ollama service (already running inside Docker) and pass them explicitly to
# both .add() and .query() so ChromaDB never touches its default embedder.
# ---------------------------------------------------------------------------
_OLLAMA_NAMESPACES: frozenset[str] = frozenset({"persona_student", "persona_product_owner"})

# Ollama host is injected via the OLLAMA_HOST env var in docker-compose.yml.
# Falls back to localhost for local development.
_OLLAMA_HOST: str = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
_OLLAMA_MODEL: str = os.environ.get("OLLAMA_MODEL", "llama3.2")


def _embed_with_ollama(texts: list[str]) -> Optional[list[list[float]]]:
    """Return Ollama embeddings for *texts*, one vector per text.

    Uses the OLLAMA_HOST and OLLAMA_MODEL env vars (same values the chat
    pipeline uses).  Returns None on any failure so callers can fall back
    or surface a clear error.
    """
    try:
        import ollama as _ollama  # lazy import — not available in test env
        client = _ollama.Client(host=_OLLAMA_HOST)
        vectors: list[list[float]] = []
        for text in texts:
            resp = client.embeddings(model=_OLLAMA_MODEL, prompt=text)
            # ollama 0.4.x returns an object with .embedding or a dict
            if hasattr(resp, "embedding"):
                vectors.append(list(resp.embedding))
            else:
                vectors.append(list(resp["embedding"]))
        return vectors
    except Exception as exc:
        logger.warning(
            "[CHROMA] Ollama embedding failed (host=%r model=%r): %s",
            _OLLAMA_HOST, _OLLAMA_MODEL, exc,
        )
        return None


class ChromaManager:
    """
    CogniTwin - Vektör Veritabanı ve Hafıza Yönetim Merkezi.
    Hem kalıcı veri saklama (Persistence) hem de tutarlılık denetimi (D-07) yapar.

    Namespace support
    -----------------
    Each agent role writes to and reads from its own isolated collection:
      "academic"  → academic_memory   (student path; historical name preserved)
      "developer" → developer_memory  (developer path)
      "agile"     → agile_memory      (scrum / agile path)
      "persona_student" → persona_student_memory
                    (personal footprints; Ollama embeddings; user_hash filtered)

    All legacy call-sites that use add_academic_info() and query_memory()
    continue to work unchanged — they implicitly use the "academic" namespace.
    """

    def __init__(self):
        """
        Veritabanı yolunu projenin ana dizinindeki 'static/chromadb' olarak mühürler.
        Bu sayede proje hangi klasörden çalıştırılırsa çalıştırılsın aynı veriye erişir.
        """
        # Proje kök dizinine erişim (src -> database -> CogniTwin)
        current_file_path = os.path.abspath(__file__)
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(current_file_path)))

        # Veritabanı ve Log yollarını sabitle
        self.db_path = os.path.join(project_root, "static", "chromadb")
        self.log_dir = os.path.join(project_root, "logs")

        # Klasörleri oluştur
        os.makedirs(self.db_path, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)

        # Kalıcı istemciyi başlat
        self.client = chromadb.PersistentClient(path=self.db_path)

        # Legacy single-collection reference (academic/student path).
        # Kept so that existing callers using self.collection directly
        # continue to work without modification.
        self.collection = self.client.get_or_create_collection(name="academic_memory")

        # Multi-namespace collection cache.  Populated lazily on first access.
        self._collections: dict[str, chromadb.Collection] = {
            "academic": self.collection,  # reuse already-created handle
        }

    # -------------------------------------------------------------------------
    # Namespace-aware API (new)
    # -------------------------------------------------------------------------

    def get_collection(self, namespace: str) -> chromadb.Collection:
        """
        Return (and lazily create) the ChromaDB collection for *namespace*.

        Raises KeyError if namespace is not in NAMESPACE_MAP so callers
        catch misconfiguration at call-time rather than at query-time.
        """
        if namespace not in NAMESPACE_MAP:
            raise KeyError(
                f"Unknown ChromaDB namespace {namespace!r}. "
                f"Valid namespaces: {sorted(NAMESPACE_MAP)}"
            )
        if namespace not in self._collections:
            col_name = NAMESPACE_MAP[namespace]
            # All collections are created identically — no embedding_function
            # argument so ChromaDB uses its default.  For _OLLAMA_NAMESPACES
            # we always pass explicit embeddings= / query_embeddings= in the
            # add / query methods, so the default EF is never actually invoked.
            self._collections[namespace] = self.client.get_or_create_collection(
                name=col_name
            )
        return self._collections[namespace]

    def add_with_namespace(
        self,
        text: str,
        namespace: str,
        metadata: Optional[dict] = None,
        doc_id: Optional[str] = None,
    ) -> None:
        """Add *text* to the collection for *namespace*.

        For namespaces in _OLLAMA_NAMESPACES (currently 'persona_student'),
        embeddings are pre-computed via Ollama and passed explicitly so that
        ChromaDB's default ONNX embedder is never invoked.  Raises RuntimeError
        if Ollama embedding fails — the caller (embed_and_store) catches it and
        logs the error in the JSONL audit trail.
        """
        if metadata is None:
            metadata = {}
        if doc_id is None:
            doc_id = str(uuid.uuid4())

        safe_metadata: dict = {}
        for k, v in metadata.items():
            if v is not None and isinstance(v, (str, int, float, bool)):
                # ChromaDB 0.6.3 rejects Python bool values even though bool is
                # a subclass of int.  Convert explicitly before storing.
                safe_metadata[str(k)] = int(v) if isinstance(v, bool) else v
            else:
                safe_metadata[str(k)] = str(v)

        if namespace in _OLLAMA_NAMESPACES:
            vectors = _embed_with_ollama([text])
            if vectors is None:
                raise RuntimeError(
                    f"Ollama embedding unavailable for namespace={namespace!r}. "
                    f"Check that Ollama is running at {_OLLAMA_HOST!r}."
                )
            self.get_collection(namespace).add(
                documents=[text],
                embeddings=vectors,   # shape: [[float, ...]]
                metadatas=[safe_metadata],
                ids=[doc_id],
            )
        else:
            self.get_collection(namespace).add(
                documents=[text],
                metadatas=[safe_metadata],
                ids=[doc_id],
            )

    def query_by_namespace(
        self,
        question: str,
        namespace: str,
        n_results: int = 10,
        where: Optional[dict] = None,
        include_distances: bool = False,
    ) -> "list[str] | list[tuple[str, float]]":
        """Query the collection for *namespace* and return matching documents.

        For namespaces in _OLLAMA_NAMESPACES the query embedding is computed
        via Ollama and passed as query_embeddings= so ChromaDB never calls
        its default embedder.  Falls back to query_texts= if Ollama is
        temporarily unavailable (best-effort; will likely return no results
        for a collection seeded with Ollama vectors).

        *where* is an optional ChromaDB metadata filter dict, e.g.
        ``{"user_hash": "abc123"}`` to restrict results to one student's
        personal footprints.

        *include_distances* — when True, return ``list[tuple[str, float]]``
        (document, distance) instead of ``list[str]``.  Distance semantics
        depend on the collection's embedding space: lower = more similar.
        Callers can use this for relevance filtering without a second query.
        Existing callers that omit this flag continue to receive ``list[str]``.
        """
        try:
            collection = self.get_collection(namespace)
            total = collection.count()
            if total == 0:
                return []
            # Clamp n_results to actual collection size so ChromaDB doesn't
            # raise when the requested count exceeds the number of stored docs.
            safe_n = min(n_results, total)

            kwargs: dict = {"n_results": safe_n}
            if where:
                kwargs["where"] = where
            if include_distances:
                kwargs["include"] = ["documents", "distances"]

            if namespace in _OLLAMA_NAMESPACES:
                vectors = _embed_with_ollama([question])
                if vectors is not None:
                    kwargs["query_embeddings"] = vectors
                else:
                    # Ollama temporarily down — fall back; may return empty
                    logger.warning(
                        "[CHROMA] Falling back to query_texts for ns=%r "
                        "(Ollama embedding unavailable)",
                        namespace,
                    )
                    kwargs["query_texts"] = [question]
            else:
                kwargs["query_texts"] = [question]

            results = collection.query(**kwargs)
            docs = [d for d in (results.get("documents", [[]])[0] or []) if d is not None]
            if include_distances:
                dists = results.get("distances", [[]])[0] or []
                # Pad with 1.0 if ChromaDB omits distances for any reason
                if len(dists) < len(docs):
                    dists = dists + [1.0] * (len(docs) - len(dists))
                return list(zip(docs, dists))
            return docs
        except Exception as exc:
            logger.warning("[CHROMA] query_by_namespace error (ns=%r): %s", namespace, exc)
            return []

    # -------------------------------------------------------------------------
    # Legacy API (backward compatible — student / academic path)
    # -------------------------------------------------------------------------

    def add_academic_info(self, text, metadata=None, doc_id=None):
        """Akademik bilgiyi temizleyerek hafızaya kaydeder (academic namespace)."""
        self.add_with_namespace(text, namespace="academic", metadata=metadata, doc_id=doc_id)

    def query_memory(self, question, n_results=10):
        """Soruyla ilgili en yakın kayıtları döndürür (academic namespace)."""
        return self.query_by_namespace(question, namespace="academic", n_results=n_results)

    def check_consistency(self, question, n_results=5):
        """
        D-07 Consistency Check: Hafızada çelişkili bilgi olup olmadığını denetler.
        Örn: Aynı ders için iki farklı vize saati varsa True döner.
        """
        results = self.collection.query(query_texts=[question], n_results=n_results)
        docs = results.get("documents", [[]])[0] or []

        if len(docs) <= 1:
            return False, {"reason": "Yetersiz veri", "matches": len(docs)}

        # Küçük harf normalizasyonu ile benzersiz kayıtları bul
        unique_statements = list(dict.fromkeys([d.strip().lower() for d in docs if isinstance(d, str)]))
        has_conflict = len(unique_statements) >= 2

        details = {
            "question": question,
            "matches": len(docs),
            "conflict_detected": has_conflict,
            "unique_count": len(unique_statements),
            "top_docs": docs[:5]
        }

        self._log_to_json(details)
        return has_conflict, details

    def _log_to_json(self, details):
        """Dashboard entegrasyonu için JSON log üretir."""
        log_file = os.path.join(self.log_dir, "consistency_logs.json")
        log_entry = {"timestamp": datetime.now().isoformat(), "details": details}

        logs = []
        if os.path.exists(log_file):
            try:
                with open(log_file, "r", encoding="utf-8") as f:
                    logs = json.load(f)
            except Exception:
                logs = []

        logs.append(log_entry)
        with open(log_file, "w", encoding="utf-8") as f:
            json.dump(logs, f, indent=4, ensure_ascii=False)


# Singleton Instance
db_manager = ChromaManager()

if __name__ == "__main__":
    count = db_manager.collection.count()
    print(f"[CHROMA] Record count (academic): {count}")
    for ns in NAMESPACE_MAP:
        col = db_manager.get_collection(ns)
        print(f"[CHROMA] namespace={ns!r} collection={col.name!r} count={col.count()}")
