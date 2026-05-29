"""ingestion/footprint_chunker.py — split student footprint text into storable chunks.

Chunking strategy per footprint_type:
  study_notes  : paragraph split (double-newline); max_words cap applies
  assignment   : paragraph split
  preference   : sentence split (period/semicolon) — each preference is short
  behavioral   : single chunk per record (already small)

All chunks are stripped and filtered for minimum length (≥ 15 chars).
"""

from __future__ import annotations

import re


_MIN_CHARS = 15
_SENTENCE_SPLIT = re.compile(r"(?<=[.;!?])\s+")
_PARA_SPLIT = re.compile(r"\n\s*\n")


def _split_into_words(text: str) -> list[str]:
    return text.split()


def _chunk_by_paragraphs(text: str, max_words: int) -> list[str]:
    paragraphs = _PARA_SPLIT.split(text)
    chunks: list[str] = []
    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
        words = _split_into_words(para)
        if len(words) <= max_words:
            chunks.append(para)
        else:
            # Slide window over long paragraphs
            for start in range(0, len(words), max_words):
                piece = " ".join(words[start : start + max_words])
                if piece.strip():
                    chunks.append(piece.strip())
    return chunks


def _chunk_by_sentences(text: str) -> list[str]:
    sentences = _SENTENCE_SPLIT.split(text)
    return [s.strip() for s in sentences if s.strip()]


def chunk(content: str, footprint_type: str, max_words: int = 200) -> list[str]:
    """Split *content* into a list of text chunks suitable for embedding.

    Args:
        content:        Raw (PII-masked) text.
        footprint_type: One of study_notes | assignment | preference | behavioral.
        max_words:      Hard cap per chunk for paragraph-split types.

    Returns:
        List of non-empty string chunks, each ≥ _MIN_CHARS characters.
    """
    if not content or not content.strip():
        return []

    if footprint_type == "preference":
        raw = _chunk_by_sentences(content)
    elif footprint_type == "behavioral":
        raw = [content.strip()]
    else:
        # study_notes, assignment, and unknown types
        raw = _chunk_by_paragraphs(content, max_words)

    return [c for c in raw if len(c) >= _MIN_CHARS]
