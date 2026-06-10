"""Unit tests for Faz 2 — multi-turn conversation memory.

Covers the pure pieces (no ChromaDB / LLM needed):
  • conversation_store: append/load roundtrip + bounds + eviction
  • student_runner._history_turns: normalisation of stored turns
  • student_runner._build_*_messages: history spliced between system and user
"""

import importlib
import sys
import types
from unittest.mock import MagicMock

import pytest

# Stub heavy optional deps BEFORE importing anything that transitively needs
# them (mirrors tests/test_student_persona_mvp.py). student_runner pulls
# shared.py → chroma_manager → chromadb; the history-splicing logic under test
# never touches the real DB, so a stub is sufficient.
if "chromadb" not in sys.modules:
    _ch = types.ModuleType("chromadb")
    _ch.PersistentClient = MagicMock  # type: ignore[attr-defined]
    _ch.Collection = MagicMock        # type: ignore[attr-defined]
    sys.modules["chromadb"] = _ch
if "ollama" not in sys.modules:
    _ol = types.ModuleType("ollama")
    _ol.chat = MagicMock()            # type: ignore[attr-defined]
    sys.modules["ollama"] = _ol


# ─────────────────────────────────────────────────────────────────────────────
#  conversation_store
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture()
def store(tmp_path, monkeypatch):
    """conversation_store module with its JSON file redirected to a temp path."""
    import src.services.api.conversation_store as cs
    target = tmp_path / "conv.json"
    monkeypatch.setattr(cs, "_store_path", lambda: target)
    return cs


class TestConversationStore:
    def test_append_and_load_roundtrip(self, store):
        store.append_turn("s1", "user", "merhaba")
        store.append_turn("s1", "assistant", "selam")
        turns = store.load_recent_turns("s1", n=6)
        assert turns == [
            {"role": "user", "content": "merhaba"},
            {"role": "assistant", "content": "selam"},
        ]

    def test_unknown_session_returns_empty(self, store):
        assert store.load_recent_turns("nope") == []

    def test_empty_session_id_is_noop(self, store):
        store.append_turn("", "user", "x")
        assert store.load_recent_turns("") == []

    def test_blank_content_is_skipped(self, store):
        store.append_turn("s1", "user", "   ")
        assert store.load_recent_turns("s1") == []

    def test_load_returns_only_last_n(self, store):
        for i in range(10):
            store.append_turn("s1", "user", f"msg{i}")
        turns = store.load_recent_turns("s1", n=3)
        assert [t["content"] for t in turns] == ["msg7", "msg8", "msg9"]

    def test_per_session_turn_cap_enforced(self, store):
        for i in range(40):
            store.append_turn("s1", "user", f"m{i}")
        # _MAX_TURNS_PER_SESSION caps total stored turns.
        all_turns = store.load_recent_turns("s1", n=999)
        assert len(all_turns) == store._MAX_TURNS_PER_SESSION
        assert all_turns[-1]["content"] == "m39"

    def test_long_content_truncated(self, store):
        store.append_turn("s1", "assistant", "a" * 5000)
        stored = store.load_recent_turns("s1")[0]["content"]
        assert len(stored) <= store._MAX_CHARS_PER_TURN + 1  # +1 for the ellipsis

    def test_sessions_isolated(self, store):
        store.append_turn("s1", "user", "from-1")
        store.append_turn("s2", "user", "from-2")
        assert store.load_recent_turns("s1")[0]["content"] == "from-1"
        assert store.load_recent_turns("s2")[0]["content"] == "from-2"


# ─────────────────────────────────────────────────────────────────────────────
#  student_runner — history splicing (pure; no DB)
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture()
def runner():
    return importlib.import_module("src.pipeline.student_runner")


class TestHistoryTurns:
    def test_none_returns_empty(self, runner):
        assert runner._history_turns(None) == []

    def test_drops_malformed_turns(self, runner):
        hist = [
            {"role": "user", "content": "ok"},
            {"role": "system", "content": "nope"},   # wrong role
            {"role": "assistant", "content": "  "},   # blank
            {"content": "no role"},
        ]
        assert runner._history_turns(hist) == [{"role": "user", "content": "ok"}]


class TestBuildMessagesWithHistory:
    _HIST = [
        {"role": "user", "content": "C nedir?"},
        {"role": "assistant", "content": "C bir programlama dilidir."},
    ]

    def _roles(self, messages):
        return [m["role"] for m in messages]

    def test_memory_messages_splice_history(self, runner):
        msgs = runner._build_memory_messages("peki C++?", "ctx", "", "", self._HIST)
        assert self._roles(msgs) == ["system", "user", "assistant", "user"]
        # current query is the last turn
        assert "peki C++?" in msgs[-1]["content"]

    def test_tutoring_messages_splice_history(self, runner):
        msgs = runner._build_tutoring_messages("peki C++?", "", self._HIST)
        assert self._roles(msgs) == ["system", "user", "assistant", "user"]

    def test_email_messages_splice_history(self, runner):
        msgs = runner._build_email_messages("hocaya mail yaz", "", self._HIST)
        assert self._roles(msgs) == ["system", "user", "assistant", "user"]

    def test_no_history_is_system_then_user(self, runner):
        msgs = runner._build_memory_messages("soru", "ctx", "", "", None)
        assert self._roles(msgs) == ["system", "user"]
