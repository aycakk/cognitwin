"""ingestion/footprint_embedder.py — embed and store student footprint chunks.

Stores chunks in the "persona_student" ChromaDB namespace with per-student
metadata so queries can be filtered by user_hash.

Metadata schema per chunk:
    user_hash       : sha256(user_id)[:16] — stable anonymous identifier
    footprint_type  : study_notes | assignment | preference | behavioral
    feedback_score  : int, starts at 0, range [-20, +20]
    hallucination_adjacent : 0 at ingestion (stored as int; 1 set by feedback loop)
    uploaded_at     : ISO date string
"""

from __future__ import annotations

import hashlib
import logging
import uuid
from datetime import date
from typing import Optional

from src.ingestion.persona_log import append_log, now_iso

logger = logging.getLogger(__name__)


def make_user_hash(user_id: str) -> str:
    """Return a 16-char hex string derived from user_id.

    Strips leading/trailing whitespace before hashing so that an ID with
    accidental whitespace (e.g. from a form field) produces the same hash
    as the trimmed version used at query time.
    """
    return hashlib.sha256(user_id.strip().encode("utf-8")).hexdigest()[:16]


def embed_and_store(
    user_hash: str,
    chunks: list[str],
    footprint_type: str,
    extra_metadata: Optional[dict] = None,
) -> int:
    """Embed *chunks* and store them in the persona_student namespace.

    Args:
        user_hash:       Output of make_user_hash(user_id).
        chunks:          Non-empty text chunks from footprint_chunker.chunk().
        footprint_type:  study_notes | assignment | preference | behavioral
        extra_metadata:  Optional extra fields merged into each chunk's metadata.

    Returns:
        Number of chunks successfully stored.
    """
    if not chunks:
        return 0

    error_msg: Optional[str] = None
    stored = 0

    try:
        from src.database.chroma_manager import db_manager
    except Exception as exc:
        logger.error("[EMBED] ChromaManager import failed: %s", exc)
        error_msg = str(exc)
        append_log("footprint_ingestion.jsonl", {
            "timestamp": now_iso(),
            "event": "footprint_ingested",
            "user_hash": user_hash,
            "footprint_type": footprint_type,
            "namespace": "persona_student",
            "chunks_requested": len(chunks),
            "chunks_stored": 0,
            "success": False,
            "error": error_msg,
        })
        return 0

    today = date.today().isoformat()
    base_meta: dict = {
        "user_hash": user_hash,
        "footprint_type": footprint_type,
        "feedback_score": 0,
        # Store as int 0/1 — ChromaDB 0.6.3 rejects Python bool values.
        "hallucination_adjacent": 0,
        "uploaded_at": today,
    }
    if extra_metadata:
        for k, v in extra_metadata.items():
            if k not in base_meta and isinstance(v, (str, int, float, bool)):
                base_meta[k] = v

    for chunk in chunks:
        doc_id = f"persona_{user_hash}_{uuid.uuid4().hex[:12]}"
        try:
            db_manager.add_with_namespace(
                text=chunk,
                namespace="persona_student",
                metadata=base_meta,
                doc_id=doc_id,
            )
            stored += 1
        except Exception as exc:
            logger.warning("[EMBED] Failed to store chunk (type=%s): %s", footprint_type, exc)
            if error_msg is None:
                error_msg = str(exc)

    logger.info(
        "[EMBED] user_hash=%r type=%r chunks_requested=%d chunks_stored=%d",
        user_hash, footprint_type, len(chunks), stored,
    )
    append_log("footprint_ingestion.jsonl", {
        "timestamp": now_iso(),
        "event": "footprint_ingested",
        "user_hash": user_hash,
        "footprint_type": footprint_type,
        "namespace": "persona_student",
        "chunks_requested": len(chunks),
        "chunks_stored": stored,
        "success": stored == len(chunks),
        "error": error_msg,
    })
    return stored


def update_feedback_score(user_hash: str, doc_ids: list[str], delta: int) -> int:
    """Patch the feedback_score metadata on existing ChromaDB documents.

    Does NOT re-embed — metadata-only update via ChromaDB collection.update().
    Clamps the resulting score to [-20, +20] (defined in metadata schema).

    Args:
        user_hash:  Owner of the footprint chunks.
        doc_ids:    List of ChromaDB document IDs to update.
        delta:      Score change (+1 accept, -2 reject).

    Returns:
        Number of documents successfully updated.
    """
    if not doc_ids:
        return 0

    try:
        from src.database.chroma_manager import db_manager
        col = db_manager.get_collection("persona_student")
    except Exception as exc:
        logger.error("[FEEDBACK] ChromaManager unavailable: %s", exc)
        return 0

    updated = 0
    for doc_id in doc_ids:
        try:
            result = col.get(ids=[doc_id], include=["metadatas"])
            if not result["ids"]:
                continue
            meta = dict(result["metadatas"][0])
            old_score = int(meta.get("feedback_score", 0))
            new_score = max(-20, min(20, old_score + delta))
            meta["feedback_score"] = new_score
            col.update(ids=[doc_id], metadatas=[meta])
            updated += 1
        except Exception as exc:
            logger.warning("[FEEDBACK] Failed to update doc_id=%s: %s", doc_id, exc)

    logger.info(
        "[FEEDBACK] user_hash=%r delta=%+d docs_updated=%d/%d",
        user_hash, delta, updated, len(doc_ids),
    )
    return updated


def get_recent_doc_ids(user_hash: str, n: int = 5) -> list[str]:
    """Return the most recently uploaded doc IDs for *user_hash*.

    Used by the feedback endpoint to find which chunks to update when
    no explicit doc_ids are provided (message_id → last-session chunks).
    """
    try:
        from src.database.chroma_manager import db_manager
        col = db_manager.get_collection("persona_student")
        result = col.get(
            where={"user_hash": user_hash},
            include=["metadatas"],
        )
        if not result["ids"]:
            return []
        # Pair ids with uploaded_at, sort descending, return top n
        pairs = list(zip(result["ids"], result["metadatas"]))
        pairs.sort(key=lambda x: x[1].get("uploaded_at", ""), reverse=True)
        return [doc_id for doc_id, _ in pairs[:n]]
    except Exception as exc:
        logger.warning("[FEEDBACK] get_recent_doc_ids failed: %s", exc)
        return []
