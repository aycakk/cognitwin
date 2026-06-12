from __future__ import annotations

import hashlib
import logging
import os
import unicodedata
from pathlib import Path
import re
from typing import Any


logger = logging.getLogger(__name__)

_COLLECTION_NAME = os.environ.get("BUYER_MEMORY_COLLECTION", "buyer_memory_v2")
_COLLECTION = None
_INIT_FAILED = False
_CATEGORY_ALIASES: dict[str, tuple[str, ...]] = {
    "denim": ("denim", "jean", "jeans"),
    "knitwear": ("knitwear", "triko", "knit"),
    "outerwear": ("outerwear", "coat", "jacket", "parka", "mont", "ceket", "kaban"),
    "accessories": ("accessories", "accessory", "bag", "belt", "hat", "scarf", "aksesuar", "canta", "çanta", "kemer", "sapka", "şapka", "atki", "atkı"),
}


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _normalize_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", (text or "").casefold())
    collapsed = "".join(char for char in normalized if not unicodedata.combining(char))
    return re.sub(r"\s+", " ", collapsed).strip()


def _fallback_chroma_path() -> str:
    project_root = _project_root()
    existing_project_path = project_root / "static" / "chromadb"
    if existing_project_path.exists():
        return str(existing_project_path)
    return str(project_root / "data" / "chroma")


def _resolve_chroma_path() -> str:
    try:
        from src.database.chroma_manager import db_manager

        db_path = getattr(db_manager, "db_path", "")
        if db_path:
            return str(db_path)
    except Exception as exc:
        logger.debug("buyer_footprint_memory: existing Chroma path unavailable: %s", exc)
    return _fallback_chroma_path()


def _embed_texts(texts: list[str]) -> list[list[float]] | None:
    embedding_model = os.environ.get("BUYER_EMBEDDING_MODEL", "nomic-embed-text").strip() or "nomic-embed-text"
    try:
        import ollama as _ollama
        from src.database.chroma_manager import _OLLAMA_HOST

        client = _ollama.Client(host=_OLLAMA_HOST)
        vectors: list[list[float]] = []
        for text in texts:
            resp = client.embeddings(model=embedding_model, prompt=text)
            if hasattr(resp, "embedding"):
                vectors.append(list(resp.embedding))
            else:
                vectors.append(list(resp["embedding"]))
        return vectors
    except Exception as exc:
        logger.warning(
            "buyer_footprint_memory: buyer embedding model %r unavailable, falling back to default Ollama embedding: %s",
            embedding_model,
            exc,
        )
        try:
            from src.database.chroma_manager import _embed_with_ollama

            return _embed_with_ollama(texts)
        except Exception as fallback_exc:
            logger.debug("buyer_footprint_memory: Ollama embedding helper unavailable: %s", fallback_exc)
            return None


def _sanitize_metadata(metadata: dict[str, Any] | None) -> dict[str, str | int | float | bool]:
    safe_metadata: dict[str, str | int | float | bool] = {}
    for key, value in (metadata or {}).items():
        if value is None:
            continue
        if isinstance(value, bool):
            safe_metadata[str(key)] = int(value)
        elif isinstance(value, (str, int, float)):
            safe_metadata[str(key)] = value
        else:
            safe_metadata[str(key)] = str(value)
    return safe_metadata


def _coerce_priority(metadata: dict[str, Any] | None) -> int:
    try:
        return max(1, min(5, int((metadata or {}).get("priority", 3))))
    except Exception:
        return 3


def _detect_query_category(query: str) -> str:
    normalized = _normalize_text(query)
    for category, aliases in _CATEGORY_ALIASES.items():
        if any(alias in normalized for alias in aliases):
            return category
    return "general"


def _match_record_category(text: str, metadata: dict[str, Any] | None, query_category: str) -> bool:
    if query_category == "general":
        return (metadata or {}).get("category") == "general"
    metadata_category = str((metadata or {}).get("category", "")).strip().lower()
    if metadata_category == query_category:
        return True
    aliases = _CATEGORY_ALIASES.get(query_category, ())
    normalized = _normalize_text(text)
    return any(alias in normalized for alias in aliases)


def _is_general_record(metadata: dict[str, Any] | None) -> bool:
    return str((metadata or {}).get("category", "")).strip().lower() == "general"


def _match_bucket(match: dict[str, Any], query_category: str) -> int:
    metadata = match.get("metadata") or {}
    text = match.get("text") or ""
    if _match_record_category(text, metadata, query_category):
        return 0
    if _is_general_record(metadata):
        return 1
    return 2


def _distance_value(match: dict[str, Any]) -> float:
    try:
        return float(match.get("distance"))
    except Exception:
        return float("inf")


def _sort_matches(matches: list[dict[str, Any]], query_category: str, limit: int) -> list[dict[str, Any]]:
    ordered = sorted(
        matches,
        key=lambda match: (
            _match_bucket(match, query_category),
            -_coerce_priority(match.get("metadata")),
            _distance_value(match),
        ),
    )
    same_category = [match for match in ordered if _match_bucket(match, query_category) == 0]
    general = [match for match in ordered if _match_bucket(match, query_category) == 1]
    other = [match for match in ordered if _match_bucket(match, query_category) == 2]
    return (same_category + general + other)[:limit]


def _build_payload_id(text: str, metadata: dict[str, Any] | None = None) -> str:
    metadata = metadata or {}
    explicit = str(metadata.get("doc_id", "")).strip()
    if explicit:
        return explicit
    return "buyer-footprint-" + hashlib.sha1((text or "").strip().encode("utf-8")).hexdigest()[:20]


def init_buyer_memory():
    global _COLLECTION, _INIT_FAILED
    if _COLLECTION is not None:
        return _COLLECTION
    if _INIT_FAILED:
        return None

    try:
        import chromadb
    except Exception as exc:
        _INIT_FAILED = True
        logger.warning("buyer_footprint_memory: chromadb import unavailable: %s", exc)
        return None

    try:
        chroma_path = _resolve_chroma_path()
        os.makedirs(chroma_path, exist_ok=True)
        client = chromadb.PersistentClient(path=chroma_path)
        _COLLECTION = client.get_or_create_collection(name=_COLLECTION_NAME)
        return _COLLECTION
    except Exception as exc:
        _INIT_FAILED = True
        logger.warning("buyer_footprint_memory: collection init failed: %s", exc)
        return None


def add_buyer_footprint(text: str, metadata: dict | None = None):
    cleaned = (text or "").strip()
    if not cleaned:
        return False

    collection = init_buyer_memory()
    if collection is None:
        return False

    safe_metadata = _sanitize_metadata(metadata)
    payload_id = _build_payload_id(cleaned, safe_metadata)
    safe_metadata.setdefault("doc_id", payload_id)
    try:
        embeddings = _embed_texts([cleaned])
        writer = collection.upsert if hasattr(collection, "upsert") else collection.add
        if embeddings:
            writer(
                documents=[cleaned],
                embeddings=embeddings,
                metadatas=[safe_metadata],
                ids=[payload_id],
            )
        else:
            writer(
                documents=[cleaned],
                metadatas=[safe_metadata],
                ids=[payload_id],
            )
        return True
    except Exception as exc:
        logger.warning("buyer_footprint_memory: add failed: %s", exc)
        return False


def search_buyer_footprints(query: str, limit: int = 5) -> list:
    cleaned = (query or "").strip()
    if not cleaned:
        return []
    query_category = _detect_query_category(cleaned)

    collection = init_buyer_memory()
    if collection is None:
        return []

    try:
        total = collection.count()
        if total <= 0:
            return []
        safe_limit = max(1, min(int(limit or 5), total))
        fetch_limit = total
    except Exception:
        safe_limit = max(1, int(limit or 5))
        fetch_limit = safe_limit

    try:
        embeddings = _embed_texts([cleaned])
        kwargs: dict[str, Any] = {
            "n_results": fetch_limit,
            "include": ["documents", "metadatas", "distances"],
        }
        if embeddings:
            result = collection.query(query_embeddings=embeddings, **kwargs)
        else:
            result = collection.query(query_texts=[cleaned], **kwargs)
    except Exception as exc:
        logger.warning("buyer_footprint_memory: search failed: %s", exc)
        return []

    documents = (result.get("documents") or [[]])[0]
    metadatas = (result.get("metadatas") or [[]])[0]
    distances = (result.get("distances") or [[]])[0]

    matches: list[dict[str, Any]] = []
    for index, document in enumerate(documents):
        text = (document or "").strip()
        if not text:
            continue
        matches.append(
            {
                "text": text,
                "metadata": metadatas[index] if index < len(metadatas) else {},
                "distance": distances[index] if index < len(distances) else None,
            }
        )
    return _sort_matches(matches, query_category, safe_limit)


def build_buyer_memory_context(query: str, limit: int = 5) -> str:
    matches = search_buyer_footprints(query, limit=limit)
    if not matches:
        return ""

    lines: list[str] = []
    for match in matches:
        text = (match.get("text") or "").strip()
        if text:
            lines.append(f"- {text}")
    return "\n".join(lines)
