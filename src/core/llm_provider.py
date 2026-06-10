"""core/llm_provider.py — provider-agnostic chat backend, experiment layer only.

Switch provider via env var:
    LLM_PROVIDER=ollama        (default — no change to existing behaviour)
    LLM_PROVIDER=openai        (requires: pip install openai; OPENAI_API_KEY set)
    LLM_PROVIDER=anthropic     (requires: pip install anthropic; ANTHROPIC_API_KEY set)
    LLM_PROVIDER=gemini        (requires: pip install google-generativeai; GOOGLE_API_KEY set)

Override model per provider:
    LLM_MODEL=gpt-4o-mini        (OpenAI)
    LLM_MODEL=claude-haiku-4-5   (Anthropic)
    LLM_MODEL=llama3.2           (Ollama — default unchanged)
    LLM_MODEL=gemini-1.5-flash   (Gemini — default)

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

# NOT: Bu sabitler get_chat_fn() içinde okunur, modül import anında değil.
# load_dotenv(override=True) app.py'de çalıştıktan sonra env set edildiğinden
# modül-level okuma çok erken olur — değişkenler boş gelir.
# get_chat_fn() her request'te env'i taze okur, bu da runtime override'a izin verir.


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
    opts = kwargs.get("options", {})
    effective_model = model or "claude-opus-4-8"
    max_tokens = opts.get("num_predict", 4096)

    create_kwargs: dict = dict(
        model=effective_model,
        max_tokens=max_tokens,
        messages=turns,
    )
    if system_content:
        create_kwargs["system"] = system_content

    # Enable adaptive thinking for Opus models (non-blocking for other models)
    if "opus" in effective_model:
        create_kwargs["thinking"] = {"type": "adaptive"}

    resp = client.messages.create(**create_kwargs)

    # Extract text from response (skip thinking blocks)
    text = ""
    for block in resp.content:
        if getattr(block, "type", "") == "text":
            text = block.text
            break
    return _SimpleResponse(text)


def _gemini_chat(model: str, messages: list, **kwargs):
    from google import genai  # noqa: PLC0415
    from google.genai import types  # noqa: PLC0415

    api_key = os.environ.get("GOOGLE_API_KEY", "")
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY env var is not set.")

    client = genai.Client(api_key=api_key)

    # Split system prompt from conversation turns
    system_content = ""
    turns: list = []
    for m in messages:
        if m["role"] == "system":
            system_content = m["content"]
        else:
            turns.append(m)

    opts = kwargs.get("options", {})

    # Convert OpenAI-style messages to Gemini Content objects
    # Gemini roles: "user" | "model"  (not "assistant")
    contents = []
    for m in turns:
        role = "model" if m["role"] == "assistant" else "user"
        contents.append(types.Content(
            role=role,
            parts=[types.Part(text=m["content"])],
        ))

    config = types.GenerateContentConfig(
        temperature=opts.get("temperature", 0.15),
        max_output_tokens=opts.get("num_predict", 1024),
        system_instruction=system_content or None,
    )

    effective_model = model or "gemini-2.0-flash"
    resp = client.models.generate_content(
        model=effective_model,
        contents=contents,
        config=config,
    )
    return _SimpleResponse(resp.text or "")


_PROVIDERS: dict = {
    "ollama":    _ollama_chat,
    "openai":    _openai_chat,
    "anthropic": _anthropic_chat,
    "gemini":    _gemini_chat,
}


# ─────────────────────────────────────────────────────────────────────────────
#  Public API
# ─────────────────────────────────────────────────────────────────────────────

def get_chat_fn():
    """Return a provider-dispatched chat callable.

    The returned function has the same interface as ollama.chat:
        fn(model="llama3.2", messages=[...]) → response with .message.content

    Env vars are read HERE (at call time), not at module import time.
    This ensures load_dotenv(override=True) in app.py has already run
    before the provider is resolved.

    Unknown LLM_PROVIDER values fall back to "ollama" so that a misconfigured
    env var never silently breaks the pipeline — a warning is logged instead.
    """
    # Read env at call time — after load_dotenv() has run in app.py
    raw_provider = os.environ.get("LLM_PROVIDER", "ollama").lower()

    provider = raw_provider if raw_provider in _PROVIDERS else "ollama"
    # Model override is provider-scoped: LLM_MODEL drives the API providers,
    # OLLAMA_MODEL drives ollama. Applying LLM_MODEL to ollama would send a
    # claude/gpt model id to the local server (404). Keeping them separate lets
    # the user switch providers by flipping only LLM_PROVIDER.
    if provider == "ollama":
        model_override = os.environ.get("OLLAMA_MODEL", "")
    else:
        model_override = os.environ.get("LLM_MODEL", "")
    if provider != raw_provider:
        logger.warning(
            "[LLM_PROVIDER] Unknown provider %r — falling back to 'ollama'.",
            raw_provider,
        )
    backend = _PROVIDERS[provider]

    def chat_fn(model: str, messages: list, **kwargs):
        effective_model = model_override or model
        t0 = time.perf_counter()
        result = backend(effective_model, messages, **kwargs)
        logger.debug(
            "[LLM_PROVIDER] provider=%r model=%r latency=%.2fs",
            provider, effective_model, time.perf_counter() - t0,
        )
        return result

    return chat_fn


def get_agile_chat_fn():
    """Return a chat callable for the Agile Team pipeline only.

    Reads AGILE_LLM_PROVIDER and AGILE_LLM_MODEL first.
    Falls back to LLM_PROVIDER / LLM_MODEL when not set — so the
    existing behaviour is fully preserved if AGILE_LLM_PROVIDER is absent.

    Usage: replace get_chat_fn() with get_agile_chat_fn() in:
      - src/pipeline/developer_runner.py
      - src/pipeline/scrum_master_runner.py
      - src/agents/po_llm_agent.py
      - src/pipeline/shared._safe_chat (agile workflow path)
    """
    raw_provider   = os.environ.get("AGILE_LLM_PROVIDER", "").lower()
    model_override = os.environ.get("AGILE_LLM_MODEL", "")

    # Fall back to global settings when Agile-specific ones are not set
    if not raw_provider:
        raw_provider   = os.environ.get("LLM_PROVIDER", "ollama").lower()
        model_override = model_override or os.environ.get("LLM_MODEL", "")

    provider = raw_provider if raw_provider in _PROVIDERS else "ollama"
    if provider != raw_provider:
        logger.warning(
            "[AGILE_LLM_PROVIDER] Unknown provider %r — falling back to 'ollama'.",
            raw_provider,
        )
    backend = _PROVIDERS[provider]

    def chat_fn(model: str, messages: list, **kwargs):
        effective_model = model_override or model
        t0 = time.perf_counter()
        result = backend(effective_model, messages, **kwargs)
        logger.debug(
            "[AGILE_LLM] provider=%r model=%r latency=%.2fs",
            provider, effective_model, time.perf_counter() - t0,
        )
        return result

    return chat_fn
