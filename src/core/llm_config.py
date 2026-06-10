"""core/llm_config.py — lightweight LLM configuration constants.

Kept dependency-free (stdlib only) so any module — including test fixtures
and lazy-import code paths that must not pull in the ollama client — can
import these constants without dragging the full pipeline graph along.

Provider-aware defaults:
    LLM_PROVIDER=ollama      → OLLAMA_MODEL (default: llama3.2)
    LLM_PROVIDER=anthropic   → LLM_MODEL (default: claude-opus-4-8)
    LLM_PROVIDER=openai      → LLM_MODEL (default: gpt-4o-mini)
    LLM_PROVIDER=gemini      → LLM_MODEL (default: gemini-2.0-flash)
"""

from __future__ import annotations

import os

_PROVIDER = os.environ.get("LLM_PROVIDER", "ollama").lower()
_MODEL_OVERRIDE = os.environ.get("LLM_MODEL", "")

_PROVIDER_DEFAULTS: dict[str, str] = {
    "ollama":    os.environ.get("OLLAMA_MODEL", "llama3.2"),
    "anthropic": "claude-opus-4-8",
    "openai":    "gpt-4o-mini",
    "gemini":    "gemini-2.0-flash",
}

# LLM_MODEL is the override for the API providers (anthropic/openai/gemini).
# It is intentionally NOT applied to ollama, whose model is OLLAMA_MODEL — this
# lets the user switch providers by flipping only LLM_PROVIDER without having to
# also clear a stale claude/gpt value out of LLM_MODEL.
if _PROVIDER == "ollama":
    DEFAULT_MODEL: str = _PROVIDER_DEFAULTS["ollama"]
else:
    DEFAULT_MODEL = _MODEL_OVERRIDE or _PROVIDER_DEFAULTS.get(_PROVIDER, "llama3.2")
