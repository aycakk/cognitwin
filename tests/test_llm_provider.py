"""tests/test_llm_provider.py — unit tests for src/core/llm_provider.py.

Covers:
  - Provider dispatch via LLM_PROVIDER env var
  - Model override via LLM_MODEL env var
  - Unknown provider falls back to ollama
  - _SimpleResponse shim
  - get_chat_fn() returns a callable
  - kwargs are forwarded to the backend

All external SDKs (ollama, openai, anthropic) are mocked via patch.dict on
_PROVIDERS so no network or local model access is required.
"""

from __future__ import annotations

import importlib
import sys
import unittest
from unittest.mock import MagicMock, patch


# ─────────────────────────────────────────────────────────────────────────────
#  Helper: reload llm_provider with a patched env
# ─────────────────────────────────────────────────────────────────────────────

def _reload_provider(env: dict):
    """Reload src.core.llm_provider with the given os.environ overrides."""
    sys.modules.pop("src.core.llm_provider", None)
    with patch.dict("os.environ", env, clear=False):
        mod = importlib.import_module("src.core.llm_provider")
    return mod


def _make_fake_resp(content: str = "ok"):
    r = MagicMock()
    r.message.content = content
    return r


# ─────────────────────────────────────────────────────────────────────────────
#  Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestSimpleResponseShim(unittest.TestCase):
    """_SimpleResponse must be duck-type compatible with ollama's response."""

    def setUp(self):
        sys.modules.pop("src.core.llm_provider", None)

    def test_message_content_accessible(self):
        from src.core.llm_provider import _SimpleResponse
        resp = _SimpleResponse("hello world")
        self.assertEqual(resp.message.content, "hello world")

    def test_empty_string_content(self):
        from src.core.llm_provider import _SimpleResponse
        resp = _SimpleResponse("")
        self.assertEqual(resp.message.content, "")


class TestGetChatFnReturnsCallable(unittest.TestCase):
    def test_returns_callable(self):
        sys.modules.pop("src.core.llm_provider", None)
        from src.core.llm_provider import get_chat_fn
        fn = get_chat_fn()
        self.assertTrue(callable(fn))


class TestDefaultProviderIsOllama(unittest.TestCase):
    """When LLM_PROVIDER is not set / set to ollama, the ollama backend is used."""

    def test_default_dispatches_to_ollama(self):
        mod = _reload_provider({"LLM_PROVIDER": "ollama", "LLM_MODEL": ""})
        fake_resp = _make_fake_resp("ok")
        fake_backend = MagicMock(return_value=fake_resp)
        not_called   = MagicMock(return_value=fake_resp)

        with patch.dict(mod._PROVIDERS, {"ollama": fake_backend, "openai": not_called}):
            fn = mod.get_chat_fn()
            result = fn(model="llama3.2", messages=[{"role": "user", "content": "hi"}])

        fake_backend.assert_called_once()
        not_called.assert_not_called()
        self.assertEqual(result.message.content, "ok")


class TestOllamaBackendCalled(unittest.TestCase):
    def test_ollama_chat_invoked(self):
        mod = _reload_provider({"LLM_PROVIDER": "ollama", "LLM_MODEL": ""})
        fake_backend = MagicMock(return_value=_make_fake_resp("ollama answer"))

        with patch.dict(mod._PROVIDERS, {"ollama": fake_backend}):
            fn = mod.get_chat_fn()
            fn(model="llama3.2", messages=[])

        fake_backend.assert_called_once()
        args, _ = fake_backend.call_args
        self.assertEqual(args[0], "llama3.2")   # model is first positional arg


class TestOpenAIBackendCalled(unittest.TestCase):
    def test_openai_chat_invoked(self):
        mod = _reload_provider({"LLM_PROVIDER": "openai", "LLM_MODEL": ""})
        fake_backend = MagicMock(return_value=_make_fake_resp("openai answer"))
        not_called   = MagicMock(return_value=_make_fake_resp())

        with patch.dict("os.environ", {"LLM_PROVIDER": "openai", "LLM_MODEL": ""}), \
             patch.dict(mod._PROVIDERS, {"openai": fake_backend, "ollama": not_called}):
            fn = mod.get_chat_fn()
            fn(model="gpt-4o-mini", messages=[])

        fake_backend.assert_called_once()
        not_called.assert_not_called()


class TestAnthropicBackendCalled(unittest.TestCase):
    def test_anthropic_chat_invoked(self):
        mod = _reload_provider({"LLM_PROVIDER": "anthropic", "LLM_MODEL": ""})
        fake_backend = MagicMock(return_value=_make_fake_resp("anthropic answer"))
        not_called   = MagicMock(return_value=_make_fake_resp())

        with patch.dict("os.environ", {"LLM_PROVIDER": "anthropic", "LLM_MODEL": ""}), \
             patch.dict(mod._PROVIDERS, {"anthropic": fake_backend, "ollama": not_called}):
            fn = mod.get_chat_fn()
            fn(model="claude-haiku-4-5", messages=[])

        fake_backend.assert_called_once()
        not_called.assert_not_called()


class TestModelOverrideRespected(unittest.TestCase):
    """The model-override env var must override the model arg passed by the
    caller. The override is provider-scoped: LLM_MODEL for the API providers
    (anthropic/openai/gemini), OLLAMA_MODEL for ollama. This keeps a stale
    LLM_MODEL (e.g. a claude id) from leaking into ollama on a provider switch.
    """

    def test_api_provider_override_uses_llm_model(self):
        mod = _reload_provider({"LLM_PROVIDER": "anthropic", "LLM_MODEL": "custom-model"})
        received: list = []

        def capturing(model, messages, **kwargs):
            received.append(model)
            return _make_fake_resp()

        with patch.dict("os.environ", {"LLM_PROVIDER": "anthropic", "LLM_MODEL": "custom-model"}), \
             patch.dict(mod._PROVIDERS, {"anthropic": capturing}):
            fn = mod.get_chat_fn()
            fn(model="claude-haiku-4-5", messages=[])

        self.assertEqual(received, ["custom-model"])

    def test_ollama_ignores_llm_model_and_uses_ollama_model(self):
        # LLM_MODEL set to a claude id must NOT reach ollama; OLLAMA_MODEL wins.
        mod = _reload_provider({
            "LLM_PROVIDER": "ollama", "LLM_MODEL": "claude-haiku-4-5",
            "OLLAMA_MODEL": "custom-ollama",
        })
        received: list = []

        def capturing(model, messages, **kwargs):
            received.append(model)
            return _make_fake_resp()

        with patch.dict("os.environ", {
            "LLM_PROVIDER": "ollama", "LLM_MODEL": "claude-haiku-4-5",
            "OLLAMA_MODEL": "custom-ollama",
        }), patch.dict(mod._PROVIDERS, {"ollama": capturing}):
            fn = mod.get_chat_fn()
            fn(model="llama3.2", messages=[])

        self.assertEqual(received, ["custom-ollama"])

    def test_original_model_used_when_no_override(self):
        mod = _reload_provider({"LLM_PROVIDER": "ollama", "LLM_MODEL": ""})
        received: list = []

        def capturing(model, messages, **kwargs):
            received.append(model)
            return _make_fake_resp()

        with patch.dict(mod._PROVIDERS, {"ollama": capturing}):
            fn = mod.get_chat_fn()
            fn(model="llama3.2", messages=[])

        self.assertEqual(received, ["llama3.2"])


class TestUnknownProviderFallsBackToOllama(unittest.TestCase):
    def test_unknown_provider_uses_ollama(self):
        mod = _reload_provider({"LLM_PROVIDER": "grpc_magic_backend", "LLM_MODEL": ""})
        fake_backend = MagicMock(return_value=_make_fake_resp("fallback"))
        not_called   = MagicMock(return_value=_make_fake_resp())

        with patch.dict(mod._PROVIDERS, {"ollama": fake_backend, "openai": not_called, "anthropic": not_called}):
            fn = mod.get_chat_fn()
            result = fn(model="llama3.2", messages=[])

        fake_backend.assert_called_once()
        self.assertEqual(result.message.content, "fallback")


class TestChatFnPassesKwargsThrough(unittest.TestCase):
    """Extra kwargs (e.g. options) must be forwarded to the backend unchanged."""

    def test_kwargs_forwarded(self):
        mod = _reload_provider({"LLM_PROVIDER": "ollama", "LLM_MODEL": ""})
        received: list = []

        def capturing(model, messages, **kwargs):
            received.append(kwargs)
            return _make_fake_resp()

        with patch.dict(mod._PROVIDERS, {"ollama": capturing}):
            fn = mod.get_chat_fn()
            fn(model="llama3.2", messages=[], options={"temperature": 0.5})

        self.assertEqual(received[0].get("options", {}).get("temperature"), 0.5)


if __name__ == "__main__":
    unittest.main()
