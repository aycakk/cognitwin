"""auth/imap_store.py — single-account IMAP credentials store (school email).

Lets the Student Agent read a NON-Google mailbox (e.g. Office 365 /
outlook.office365.com) over IMAP and feed the SAME academic-task extraction
pipeline as Gmail. Mirrors src/auth/google_token_store.py in structure:
threading.Lock, COGNITWIN_DATA_DIR, monkeypatchable _DB_PATH.

Single account (account_id="default") — consistent with the single-profile
Student Agent design.

Security note: the IMAP password is stored as-is in a local SQLite file under
COGNITWIN_DATA_DIR (gitignored *.db). Acceptable for single-user/local use,
same trust level as the stored Google client secret. For Office 365 you may
need an *app password* if the org allows it; many orgs disable basic IMAP auth.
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
_DB_PATH: Path = _DATA_DIR / "imap_account.db"
_lock = threading.Lock()

# Sensible default for Office 365 / Outlook.
DEFAULT_HOST = "outlook.office365.com"
DEFAULT_PORT = 993

_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS imap_account (
    account_id    TEXT PRIMARY KEY,
    host          TEXT NOT NULL,
    port          INTEGER NOT NULL,
    email         TEXT NOT NULL,
    password      TEXT NOT NULL,
    connected_at  TEXT NOT NULL,
    last_sync     TEXT
)
"""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _ensure_dir() -> None:
    try:
        _DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise RuntimeError(
            f"imap_store: cannot create data dir {_DB_PATH.parent!r}: {exc}. "
            "Set COGNITWIN_DATA_DIR to a writable path."
        ) from exc


def _get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(str(_DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def _ensure_table(conn: sqlite3.Connection) -> None:
    conn.execute(_CREATE_TABLE_SQL)
    conn.commit()


def save_account(
    *,
    email: str,
    password: str,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
) -> None:
    """Persist (or replace) the single IMAP account."""
    with _lock:
        _ensure_dir()
        conn = _get_conn()
        try:
            _ensure_table(conn)
            existing = conn.execute(
                "SELECT connected_at, last_sync FROM imap_account WHERE account_id = ?",
                (_DEFAULT_ACCOUNT,),
            ).fetchone()
            connected_at = _now_iso()
            last_sync = None
            if existing is not None:
                connected_at = existing["connected_at"] or connected_at
                last_sync = existing["last_sync"]
            conn.execute(
                """INSERT OR REPLACE INTO imap_account
                   (account_id, host, port, email, password, connected_at, last_sync)
                   VALUES (?,?,?,?,?,?,?)""",
                (_DEFAULT_ACCOUNT, host, int(port), email, password, connected_at, last_sync),
            )
            conn.commit()
        finally:
            conn.close()


def load_account() -> Optional[dict]:
    """Return the stored IMAP account row as a dict, or None."""
    with _lock:
        _ensure_dir()
        conn = _get_conn()
        try:
            _ensure_table(conn)
            row = conn.execute(
                "SELECT * FROM imap_account WHERE account_id = ?", (_DEFAULT_ACCOUNT,)
            ).fetchone()
            return dict(row) if row is not None else None
        finally:
            conn.close()


def is_configured() -> bool:
    row = load_account()
    return bool(row and row.get("email") and row.get("password"))


def set_last_sync(when: Optional[str] = None) -> None:
    with _lock:
        _ensure_dir()
        conn = _get_conn()
        try:
            _ensure_table(conn)
            conn.execute(
                "UPDATE imap_account SET last_sync = ? WHERE account_id = ?",
                (when or _now_iso(), _DEFAULT_ACCOUNT),
            )
            conn.commit()
        finally:
            conn.close()


def clear_account() -> bool:
    with _lock:
        _ensure_dir()
        conn = _get_conn()
        try:
            _ensure_table(conn)
            cur = conn.execute(
                "DELETE FROM imap_account WHERE account_id = ?", (_DEFAULT_ACCOUNT,)
            )
            conn.commit()
            return cur.rowcount > 0
        finally:
            conn.close()


def status() -> dict:
    """Non-secret status for the UI (never returns the password)."""
    row = load_account()
    if not row:
        return {"configured": False, "email": None, "host": None,
                "connected_at": None, "last_sync": None}
    return {
        "configured": True,
        "email": row.get("email"),
        "host": row.get("host"),
        "connected_at": row.get("connected_at"),
        "last_sync": row.get("last_sync"),
    }
