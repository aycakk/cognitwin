"""services/api/conversation_store.py — per-session multi-turn memory.

A small JSON-backed store that keeps the recent conversation turns for each
chat session so the student pipeline can thread prior context into the LLM
prompt. This is distinct from student_agent_history.json, which is a global
workspace history used to restore the UI and build the dashboard agenda.

Design
------
- Keyed by an opaque session_id (the client threads it across turns).
- Stores only {role, content} pairs. Content is expected to be already
  PII-masked by the caller (user turns) or gate-cleaned (assistant turns).
- Bounded on two axes so the file never grows without limit:
    * _MAX_TURNS_PER_SESSION turns per session (oldest dropped)
    * _MAX_SESSIONS sessions total (least-recently-written dropped)
- Every function is defensive: any I/O failure degrades to "no history"
  rather than raising, so a corrupt file can never break a chat request.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# 12 turns = ~6 user/assistant exchanges — enough for follow-up references
# without blowing the token budget when injected into the prompt.
_MAX_TURNS_PER_SESSION = 12
_MAX_SESSIONS = 200
# Hard cap on a stored turn's characters so a single long answer cannot
# dominate the prompt when replayed.
_MAX_CHARS_PER_TURN = 1200


def _store_path() -> Path:
    # src/services/api/conversation_store.py → project root is 3 levels up.
    return Path(__file__).resolve().parents[3] / "data" / "student_conversations.json"


def _load_all() -> dict[str, list[dict[str, Any]]]:
    path = _store_path()
    if not path.exists():
        return {}
    try:
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw) if raw.strip() else {}
        return data if isinstance(data, dict) else {}
    except Exception as exc:
        logger.info("conversation store unreadable (%s); treating as empty", exc)
        return {}


def _save_all(data: dict[str, list[dict[str, Any]]]) -> None:
    path = _store_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception as exc:
        logger.warning("could not write conversation store: %s", exc)


def load_recent_turns(session_id: str, n: int = 6) -> list[dict[str, str]]:
    """Return the last `n` turns for `session_id` as [{role, content}, …].

    Returns an empty list when the session is unknown or on any failure.
    Roles are "user" / "assistant" — ready to splice into an LLM message list.
    """
    if not session_id:
        return []
    turns = _load_all().get(session_id, [])
    recent = turns[-n:] if n > 0 else turns
    return [{"role": t["role"], "content": t["content"]} for t in recent
            if t.get("role") and t.get("content")]


def append_turn(session_id: str, role: str, content: str) -> None:
    """Append a single turn to `session_id`, enforcing the bounds.

    No-op (never raises) when session_id/content is empty or I/O fails.
    """
    if not session_id or not content:
        return
    content = content.strip()
    if not content:
        return
    if len(content) > _MAX_CHARS_PER_TURN:
        content = content[:_MAX_CHARS_PER_TURN] + "…"

    data = _load_all()
    turns = data.get(session_id, [])
    turns.append({"role": role, "content": content})
    # Keep only the most recent turns for this session.
    if len(turns) > _MAX_TURNS_PER_SESSION:
        turns = turns[-_MAX_TURNS_PER_SESSION:]
    data[session_id] = turns

    # Evict least-recently-written sessions once the cap is exceeded.
    # dict preserves insertion order; re-inserting `session_id` last marks it
    # as most-recent, so the oldest keys fall off the front.
    if session_id in data:
        moved = data.pop(session_id)
        data[session_id] = moved
    if len(data) > _MAX_SESSIONS:
        for stale_key in list(data.keys())[: len(data) - _MAX_SESSIONS]:
            data.pop(stale_key, None)

    _save_all(data)
