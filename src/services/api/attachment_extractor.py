"""attachment_extractor.py — Extract plain text from LibreChat file attachments.

LibreChat custom endpoints receive file attachments as base64-encoded data URIs
embedded inside the messages[].content array (OpenAI multimodal format):

  content: [
    {"type": "text",      "text": "Bu CV'yi analiz et"},
    {"type": "image_url", "image_url": {"url": "data:application/pdf;base64,..."}}
  ]

For non-image files (PDF, DOCX), LibreChat uses the same "image_url" wrapper
because that is the only content-part type custom endpoints recognise.

This module is ONLY called for the HR pipeline (model name contains "hr").
All other pipelines are completely unaffected.

Supported formats: PDF, DOCX, DOC, TXT, MD
"""
from __future__ import annotations

import base64
import io
import re
import traceback as _tb

_GITHUB_URL_RE   = re.compile(r"https?://github\.com/\S+",                     re.I)
_LINKEDIN_URL_RE = re.compile(r"https?://(?:www\.)?linkedin\.com/in/\S+",       re.I)


# ── Low-level byte extractors ─────────────────────────────────────────────────

def _extract_pdf(raw: bytes) -> str:
    """Extract text from PDF bytes using a three-library fallback chain.

    Order: pdfplumber (most robust) → PyMuPDF/fitz → pypdf (last resort).
    Returns the first non-empty result; logs each attempt for diagnosis.

    pypdf was the sole extractor before this change and is NOT installed in
    requirements.txt, so every call previously returned "" silently.
    """
    print(f"DEBUG: PDF_BYTES_LEN={len(raw)}", flush=True)

    # ── 1. pdfplumber ─────────────────────────────────────────────
    # Best at complex font encodings, ToUnicode maps, and CID fonts.
    try:
        import pdfplumber
        with pdfplumber.open(io.BytesIO(raw)) as pdf:
            text = "\n".join((page.extract_text() or "") for page in pdf.pages)
        print(f"DEBUG: PDF_EXTRACTOR library='pdfplumber' chars={len(text)}", flush=True)
        if text.strip():
            return text
    except Exception:
        print("=== PDF extraction error (pdfplumber) ===", flush=True)
        _tb.print_exc()

    # ── 2. PyMuPDF (fitz) ─────────────────────────────────────────
    # C-based, ships as a self-contained wheel; very robust on edge cases.
    try:
        import fitz  # PyMuPDF
        doc = fitz.open(stream=raw, filetype="pdf")
        text = "\n".join(page.get_text() for page in doc)
        doc.close()
        print(f"DEBUG: PDF_EXTRACTOR library='fitz' chars={len(text)}", flush=True)
        if text.strip():
            return text
    except Exception:
        print("=== PDF extraction error (fitz/PyMuPDF) ===", flush=True)
        _tb.print_exc()

    # ── 3. pypdf ──────────────────────────────────────────────────
    # Weakest encoding support but useful as a final fallback.
    try:
        import pypdf
        reader = pypdf.PdfReader(io.BytesIO(raw))
        text = "\n".join((p.extract_text() or "") for p in reader.pages)
        print(f"DEBUG: PDF_EXTRACTOR library='pypdf' chars={len(text)}", flush=True)
        if text.strip():
            return text
    except Exception:
        print("=== PDF extraction error (pypdf) ===", flush=True)
        _tb.print_exc()

    print("DEBUG: PDF_TEXT_LAYER_EXTRACTION_FAILED", flush=True)
    return ""


def _extract_docx(raw: bytes) -> str:
    try:
        import docx
        doc = docx.Document(io.BytesIO(raw))
        return "\n".join(p.text for p in doc.paragraphs)
    except Exception:
        print("=== attachment extraction error (docx) ===", flush=True)
        _tb.print_exc()
        return ""


def _extract_txt(raw: bytes) -> str:
    try:
        return raw.decode("utf-8", errors="replace")
    except Exception:
        return ""


# ── Data-URI decoder ──────────────────────────────────────────────────────────

def _decode_data_uri(data_uri: str) -> tuple[str, bytes]:
    """'data:<mime>;base64,<data>' → (mime_type, raw_bytes).  Returns ('', b'') on any failure."""
    if not data_uri.startswith("data:"):
        return "", b""
    try:
        header, encoded = data_uri.split(",", 1)
        mime = header.split(";")[0][5:].lower()   # strip leading "data:"
        raw  = base64.b64decode(encoded.strip())
        return mime, raw
    except Exception:
        print("=== attachment_extractor: data URI decode error ===", flush=True)
        _tb.print_exc()
        return "", b""


# ── Public API ────────────────────────────────────────────────────────────────

def extract_from_data_uri(data_uri: str, filename: str = "") -> tuple[str, dict]:
    """
    Extract text from a base64 data URI.

    Returns:
        (text, meta)  where meta keys are:
          filename, mime_type, format, chars, github_urls, linkedin_urls
        text == "" and meta["format"] == "unsupported" when the file type is
        not recognised.
    """
    mime, raw = _decode_data_uri(data_uri)
    if not raw:
        return "", {}

    ext = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""

    if "pdf" in mime or ext == "pdf":
        text = _extract_pdf(raw)
        fmt  = "pdf"
    elif (
        any(k in mime for k in ("docx", "document", "word", "officedocument"))
        or ext in ("docx", "doc")
    ):
        text = _extract_docx(raw)
        fmt  = "docx"
    elif "text" in mime or ext in ("txt", "md", "markdown", "rst"):
        text = _extract_txt(raw)
        fmt  = "txt"
    else:
        return "", {
            "filename":  filename,
            "mime_type": mime,
            "format":    "unsupported",
            "chars":     0,
        }

    text = text.strip()
    return text, {
        "filename":      filename,
        "mime_type":     mime,
        "format":        fmt,
        "chars":         len(text),
        "github_urls":   _GITHUB_URL_RE.findall(text),
        "linkedin_urls": _LINKEDIN_URL_RE.findall(text),
    }


def extract_from_messages(messages: list[dict], model: str = "") -> tuple[str, dict]:
    """
    Scan the last user message for a file attachment.

    Only runs when the model name contains 'hr' — zero overhead for all other
    pipelines.

    Returns (attachment_text, attachment_meta), both empty if no attachment found.
    """
    if "hr" not in model.lower():
        return "", {}

    for msg in reversed(messages or []):
        if msg.get("role") != "user":
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            return "", {}

        for part in content:
            if not isinstance(part, dict):
                continue
            ptype = part.get("type", "")

            # LibreChat sends both images and non-image files as "image_url" parts
            # for custom endpoints.  Also handle "file" / "document" variants.
            url_container = (
                part.get("image_url")
                or part.get("file")
                or part.get("document")
                or {}
            )
            if not isinstance(url_container, dict):
                url_container = {}

            data_uri = url_container.get("url", "")
            filename  = url_container.get("name", "") or url_container.get("filename", "")

            if not data_uri.startswith("data:"):
                continue

            text, meta = extract_from_data_uri(data_uri, filename)
            if text or meta:
                return text, meta

        return "", {}   # found user message but no file part
    return "", {}
