"""core/llm_provider.py — provider-agnostic chat backend, experiment layer only.

Switch provider via env var:
    LLM_PROVIDER=ollama        (default — no change to existing behaviour)
    LLM_PROVIDER=openai        (requires: pip install openai; OPENAI_API_KEY set)
    LLM_PROVIDER=anthropic     (requires: pip install anthropic; ANTHROPIC_API_KEY set)

Override model per provider:
    LLM_MODEL=gpt-4o-mini      (OpenAI)
    LLM_MODEL=claude-haiku-4-5 (Anthropic)
    LLM_MODEL=llama3.2         (Ollama — default unchanged)

Design notes:
- get_chat_fn() returns a callable with the SAME interface as ollama.chat:
      fn(model="llama3.2", messages=[...]) → response with .message.content
- _SimpleResponse is a shim so OpenAI/Anthropic responses are duck-type
  compatible with ollama's response object.
- All provider backends are imported lazily — importing this module does NOT
  pull in openai or anthropic unless those providers are selected.
- Timing is logged at DEBUG level for latency comparison across providers.
"""

from __future__ import annotations

import os
import time
import logging

logger = logging.getLogger(__name__)

LLM_PROVIDER: str = os.environ.get("LLM_PROVIDER", "ollama").lower()
LLM_MODEL_OVERRIDE: str = os.environ.get("LLM_MODEL", "")


class _SimpleResponse:
    """Duck-type shim: makes OpenAI/Anthropic responses look like ollama's."""

    def __init__(self, content: str) -> None:
        self.message = type("Msg", (), {"content": content})()


# ─────────────────────────────────────────────────────────────────────────────
#  Provider backends (lazy imports — only loaded when selected)
# ─────────────────────────────────────────────────────────────────────────────

def _ollama_chat(model: str, messages: list, **kwargs):
    from ollama import chat as _chat  # noqa: PLC0415
    return _chat(model=model, messages=messages, **kwargs)


def _openai_chat(model: str, messages: list, **kwargs):
    import openai  # noqa: PLC0415
    client = openai.OpenAI()
    opts = kwargs.get("options", {})
    resp = client.chat.completions.create(
        model=model or "gpt-4o-mini",
        messages=messages,
        temperature=opts.get("temperature", 0.15),
        max_tokens=opts.get("num_predict", 1024),
    )
    return _SimpleResponse(resp.choices[0].message.content or "")


def _anthropic_chat(model: str, messages: list, **kwargs):
    import anthropic  # noqa: PLC0415
    client = anthropic.Anthropic()
    system_content = ""
    turns: list = []
    for m in messages:
        if m["role"] == "system":
            system_content = m["content"]
        else:
            turns.append(m)
    resp = client.messages.create(
        model=model or "claude-haiku-4-5",
        max_tokens=1024,
        system=system_content,
        messages=turns,
    )
    return _SimpleResponse(resp.content[0].text if resp.content else "")


_PROVIDERS: dict = {
    "ollama":    _ollama_chat,
    "openai":    _openai_chat,
    "anthropic": _anthropic_chat,
}


# ─────────────────────────────────────────────────────────────────────────────
#  Public API
# ─────────────────────────────────────────────────────────────────────────────

def get_chat_fn():
    """Return a provider-dispatched chat callable.

    The returned function has the same interface as ollama.chat:
        fn(model="llama3.2", messages=[...]) → response with .message.content

    Unknown LLM_PROVIDER values fall back to "ollama" so that a misconfigured
    env var never silently breaks the pipeline — a warning is logged instead.
    """
    provider = LLM_PROVIDER if LLM_PROVIDER in _PROVIDERS else "ollama"
    if provider != LLM_PROVIDER:
        logger.warning(
            "[LLM_PROVIDER] Unknown provider %r — falling back to 'ollama'.",
            LLM_PROVIDER,
        )
    backend = _PROVIDERS[provider]

    def chat_fn(model: str, messages: list, **kwargs):
        effective_model = LLM_MODEL_OVERRIDE or model
        t0 = time.perf_counter()
        result = backend(effective_model, messages, **kwargs)
        logger.debug(
            "[LLM_PROVIDER] provider=%r model=%r latency=%.2fs",
            provider, effective_model, time.perf_counter() - t0,
        )
        return result

    return chat_fn
