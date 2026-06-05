"""auth/google_token_store.py — single-user Google OAuth token persistence.

Stores ONE connected Google account's OAuth tokens so the Student Agent's
academic features (Gmail read, Calendar write) survive process restarts.

This mirrors src/services/api/persona_store.py byte-for-byte in structure:
  * module-level threading.Lock serialises writes within a process
  * each public function opens a fresh sqlite3 connection inside the lock
  * storage path honours COGNITWIN_DATA_DIR (Docker writable-volume override)
  * _DB_PATH is monkeypatchable in tests

Single-user model: exactly one row, keyed by account_id="default".  The
Student Agent is single-profile (see student_profile_store.py), so multi-user
token isolation is intentionally out of scope.

Schema (one row)
----------------
    account_id     TEXT PRIMARY KEY   -- always "default"
    refresh_token  TEXT               -- long-lived; used to mint access tokens
    access_token   TEXT               -- short-lived
    token_expiry   TEXT               -- ISO-8601 UTC, when access_token expires
    scopes         TEXT               -- space-separated granted scopes
    token_uri      TEXT               -- Google token endpoint
    client_id      TEXT
    client_secret  TEXT
    connected_at   TEXT               -- ISO-8601 UTC of first/last connect
    last_sync      TEXT               -- ISO-8601 UTC of last Gmail sync (nullable)
"""

from __future__ import annotations

import logging
import os
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

_DEFAULT_ACCOUNT = "default"

_DATA_DIR = Path(os.environ.get("COGNITWIN_DATA_DIR", "data"))
_DB_PATH: Path = _DATA_DIR / "google_oauth.db"
_lock = threading.Lock()

_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS google_oauth (
    account_id     TEXT PRIMARY KEY,
    refresh_token  TEXT,
    access_token   TEXT,
    token_expiry   TEXT,
    scopes         TEXT,
    token_uri      TEXT,
    client_id      TEXT,
    client_secret  TEXT,
    connected_at   TEXT NOT NULL,
    last_sync      TEXT
)
"""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _ensure_dir() -> None:
    try:
        _DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise RuntimeError(
            f"google_token_store: cannot create data dir {_DB_PATH.parent!r}: {exc}. "
            "Set COGNITWIN_DATA_DIR to a writable path."
        ) from exc


def _get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(str(_DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


_CREATE_SETTINGS_SQL = """
CREATE TABLE IF NOT EXISTS google_settings (
    account_id     TEXT PRIMARY KEY,
    client_id      TEXT,
    client_secret  TEXT,
    redirect_uri   TEXT,
    scopes         TEXT,
    updated_at     TEXT NOT NULL
)
"""


_CREATE_PENDING_SQL = """
CREATE TABLE IF NOT EXISTS oauth_pending (
    account_id     TEXT PRIMARY KEY,
    code_verifier  TEXT,
    created_at     TEXT NOT NULL
)
"""


def _ensure_table(conn: sqlite3.Connection) -> None:
    conn.execute(_CREATE_TABLE_SQL)
    conn.execute(_CREATE_SETTINGS_SQL)
    conn.execute(_CREATE_PENDING_SQL)
    conn.commit()


# ─────────────────────────────────────────────────────────────────────────────
#  Public API
# ─────────────────────────────────────────────────────────────────────────────

def save_tokens(
    *,
    refresh_token: Optional[str],
    access_token: Optional[str],
    token_expiry: Optional[str],
    scopes: str,
    token_uri: str,
    client_id: str,
    client_secret: str,
) -> None:
    """Persist (or replace) the single connected account's tokens.

    A refresh_token is only returned by Google on first consent; if it is
    None on a re-consent we preserve the previously stored one.
    """
    with _lock:
        _ensure_dir()
        conn = _get_conn()
        try:
            _ensure_table(conn)
            existing = conn.execute(
                "SELECT refresh_token, connected_at FROM google_oauth WHERE account_id = ?",
                (_DEFAULT_ACCOUNT,),
            ).fetchone()
            kept_refresh = refresh_token
            connected_at = _now_iso()
            if existing is not None:
                if not refresh_token:
                    kept_refresh = existing["refresh_token"]
                connected_at = existing["connected_at"] or connected_at
            conn.execute(
                """INSERT OR REPLACE INTO google_oauth
                   (account_id, refresh_token, access_token, token_expiry,
                    scopes, token_uri, client_id, client_secret,
                    connected_at, last_sync)
                   VALUES (?,?,?,?,?,?,?,?,?,
                           (SELECT last_sync FROM google_oauth WHERE account_id = ?))""",
                (_DEFAULT_ACCOUNT, kept_refresh, access_token, token_expiry,
                 scopes, token_uri, client_id, client_secret,
                 connected_at, _DEFAULT_ACCOUNT),
            )
            conn.commit()
        finally:
            conn.close()


def load_tokens() -> Optional[dict]:
    """Return the stored token row as a dict, or None if not connected."""
    with _lock:
        _ensure_dir()
        conn = _get_conn()
        try:
            _ensure_table(conn)
            row = conn.execute(
                "SELECT * FROM google_oauth WHERE account_id = ?",
                (_DEFAULT_ACCOUNT,),
            ).fetchone()
            return dict(row) if row is not None else None
        finally:
            conn.close()


def is_connected() -> bool:
    row = load_tokens()
    return bool(row and (row.get("refresh_token") or row.get("access_token")))


def set_last_sync(when: Optional[str] = None) -> None:
    """Stamp the last successful Gmail sync time."""
    with _lock:
        _ensure_dir()
        conn = _get_conn()
        try:
            _ensure_table(conn)
            conn.execute(
                "UPDATE google_oauth SET last_sync = ? WHERE account_id = ?",
                (when or _now_iso(), _DEFAULT_ACCOUNT),
            )
            conn.commit()
        finally:
            conn.close()


def clear_tokens() -> bool:
    """Disconnect: delete the stored token row (NOT the app settings).

    Returns True if a row was removed. App credentials in google_settings are
    preserved so the user can reconnect without re-entering Client ID/Secret.
    """
    with _lock:
        _ensure_dir()
        conn = _get_conn()
        try:
            _ensure_table(conn)
            cur = conn.execute(
                "DELETE FROM google_oauth WHERE account_id = ?", (_DEFAULT_ACCOUNT,)
            )
            conn.commit()
            return cur.rowcount > 0
        finally:
            conn.close()


# ─────────────────────────────────────────────────────────────────────────────
#  App OAuth settings (Client ID/Secret entered via the UI — no .env editing)
# ─────────────────────────────────────────────────────────────────────────────

def save_settings(
    *,
    client_id: str,
    client_secret: str,
    redirect_uri: str,
    scopes: str,
) -> None:
    """Persist the app's OAuth client config entered from the UI."""
    with _lock:
        _ensure_dir()
        conn = _get_conn()
        try:
            _ensure_table(conn)
            conn.execute(
                """INSERT OR REPLACE INTO google_settings
                   (account_id, client_id, client_secret, redirect_uri, scopes, updated_at)
                   VALUES (?,?,?,?,?,?)""",
                (_DEFAULT_ACCOUNT, client_id, client_secret, redirect_uri, scopes, _now_iso()),
            )
            conn.commit()
        finally:
            conn.close()


def load_settings() -> Optional[dict]:
    """Return stored app OAuth settings, or None if never saved from the UI."""
    with _lock:
        _ensure_dir()
        conn = _get_conn()
        try:
            _ensure_table(conn)
            row = conn.execute(
                "SELECT * FROM google_settings WHERE account_id = ?",
                (_DEFAULT_ACCOUNT,),
            ).fetchone()
            return dict(row) if row is not None else None
        finally:
            conn.close()


def save_pending_verifier(code_verifier: str) -> None:
    """Stash the PKCE code_verifier generated when building the auth URL.

    Needed because the consent → callback round-trip uses two separate Flow
    objects; the verifier created at authorization time must be replayed at
    token-exchange time or Google rejects with 'Missing code verifier'.
    """
    with _lock:
        _ensure_dir()
        conn = _get_conn()
        try:
            _ensure_table(conn)
            conn.execute(
                """INSERT OR REPLACE INTO oauth_pending
                   (account_id, code_verifier, created_at) VALUES (?,?,?)""",
                (_DEFAULT_ACCOUNT, code_verifier, _now_iso()),
            )
            conn.commit()
        finally:
            conn.close()


def pop_pending_verifier() -> Optional[str]:
    """Return and delete the stored PKCE code_verifier (one-time use)."""
    with _lock:
        _ensure_dir()
        conn = _get_conn()
        try:
            _ensure_table(conn)
            row = conn.execute(
                "SELECT code_verifier FROM oauth_pending WHERE account_id = ?",
                (_DEFAULT_ACCOUNT,),
            ).fetchone()
            conn.execute(
                "DELETE FROM oauth_pending WHERE account_id = ?", (_DEFAULT_ACCOUNT,)
            )
            conn.commit()
            return row["code_verifier"] if row else None
        finally:
            conn.close()


def clear_settings() -> bool:
    """Forget UI-entered app credentials (falls back to env afterwards)."""
    with _lock:
        _ensure_dir()
        conn = _get_conn()
        try:
            _ensure_table(conn)
            cur = conn.execute(
                "DELETE FROM google_settings WHERE account_id = ?", (_DEFAULT_ACCOUNT,)
            )
            conn.commit()
            return cur.rowcount > 0
        finally:
            conn.close()
