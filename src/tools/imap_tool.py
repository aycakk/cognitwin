"""tools/imap_tool.py — generic IMAP mail reader (BaseTool subclass).

Reads recent academic mail from a NON-Google mailbox (e.g. Office 365 at
outlook.office365.com) over IMAP, returning the SAME dict shape as
GmailTool.list_recent so the existing academic_email_extractor pipeline works
unchanged. Stdlib only (imaplib + email) — no new dependencies.

Credentials come from src.auth.imap_store (single account, local SQLite).

Public surface:
  ImapTool().list_recent(months=6, max_results=200) -> list[dict]
      Each dict: {id, thread_id, subject, sender, date, snippet, body}
  ImapTool().test_connection() -> (ok: bool, detail: str)
  ImapTool().execute(query, **kwargs) -> ToolResult   (BaseTool contract)
"""

from __future__ import annotations

import email
import imaplib
import logging
from datetime import date, timedelta
from email.header import decode_header, make_header
from typing import Any, Optional

from src.tools.base_tool import BaseTool, ToolResult

logger = logging.getLogger(__name__)


class ImapAuthError(RuntimeError):
    """Raised when IMAP login fails or no account is configured."""


def _imap_since(months: int) -> str:
    """IMAP SEARCH SINCE clause value, e.g. '04-Dec-2025'."""
    cutoff = date.today() - timedelta(days=int(months) * 30)
    return cutoff.strftime("%d-%b-%Y")


def _decode(value: str) -> str:
    if not value:
        return ""
    try:
        return str(make_header(decode_header(value)))
    except Exception:
        return value


def _extract_body(msg: "email.message.Message") -> str:
    """Best-effort text/plain body from an email.message.Message."""
    if msg.is_multipart():
        html_fallback = ""
        for part in msg.walk():
            ctype = part.get_content_type()
            disp = str(part.get("Content-Disposition") or "")
            if "attachment" in disp.lower():
                continue
            if ctype == "text/plain":
                try:
                    return part.get_payload(decode=True).decode(
                        part.get_content_charset() or "utf-8", errors="replace")
                except Exception:
                    continue
            if ctype == "text/html" and not html_fallback:
                try:
                    html_fallback = part.get_payload(decode=True).decode(
                        part.get_content_charset() or "utf-8", errors="replace")
                except Exception:
                    pass
        return html_fallback
    try:
        return msg.get_payload(decode=True).decode(
            msg.get_content_charset() or "utf-8", errors="replace")
    except Exception:
        return msg.get_payload() or ""


class ImapTool(BaseTool):
    name = "imap_reader"
    description = "Reads recent academic emails from an IMAP mailbox (e.g. Office 365)."

    def __init__(self) -> None:
        self._account: Optional[dict] = None

    def _load(self) -> dict:
        from src.auth import imap_store  # lazy
        acc = imap_store.load_account()
        if not acc or not acc.get("email") or not acc.get("password"):
            raise ImapAuthError("School mailbox not configured. Save IMAP credentials first.")
        self._account = acc
        return acc

    def _connect(self) -> imaplib.IMAP4_SSL:
        acc = self._account or self._load()
        try:
            conn = imaplib.IMAP4_SSL(acc["host"], int(acc["port"]))
        except Exception as exc:
            raise ImapAuthError(f"Could not reach IMAP server {acc['host']}:{acc['port']}: {exc}") from exc
        try:
            conn.login(acc["email"], acc["password"])
        except imaplib.IMAP4.error as exc:
            # Office 365 commonly blocks basic IMAP auth → surface a clear hint.
            raise ImapAuthError(
                f"IMAP login failed: {exc}. If this is Office 365, your university "
                "may have disabled basic IMAP auth or require an app password."
            ) from exc
        return conn

    def test_connection(self) -> tuple[bool, str]:
        try:
            conn = self._connect()
            conn.logout()
            return True, "Connected."
        except ImapAuthError as exc:
            return False, str(exc)
        except Exception as exc:
            return False, f"Connection error: {exc}"

    def list_recent(self, months: int = 6, max_results: int = 200) -> list[dict[str, Any]]:
        """Return recent messages (newest first), shaped like GmailTool."""
        conn = self._connect()
        out: list[dict[str, Any]] = []
        try:
            conn.select("INBOX", readonly=True)
            typ, data = conn.search(None, "SINCE", _imap_since(months))
            if typ != "OK":
                return []
            ids = (data[0].split() if data and data[0] else [])
            ids = ids[-max_results:]  # newest tail
            ids.reverse()             # newest first
            for num in ids:
                typ, msg_data = conn.fetch(num, "(RFC822)")
                if typ != "OK" or not msg_data or not msg_data[0]:
                    continue
                raw = msg_data[0][1]
                if not isinstance(raw, (bytes, bytearray)):
                    continue
                msg = email.message_from_bytes(raw)
                body = _extract_body(msg)
                out.append({
                    "id": _decode(msg.get("Message-ID", "")) or num.decode(errors="replace"),
                    "thread_id": _decode(msg.get("Message-ID", "")),
                    "subject": _decode(msg.get("Subject", "")),
                    "sender": _decode(msg.get("From", "")),
                    "date": _decode(msg.get("Date", "")),
                    "snippet": (body or "")[:200],
                    "body": body,
                })
        finally:
            try:
                conn.logout()
            except Exception:
                pass
        logger.info("[IMAP] listed %d message(s) (months=%d)", len(out), months)
        return out

    def execute(self, query: str, **kwargs) -> ToolResult:
        months = int(kwargs.get("months", 6))
        max_results = int(kwargs.get("max_results", 200))
        try:
            messages = self.list_recent(months=months, max_results=max_results)
        except ImapAuthError as exc:
            return ToolResult(success=False, content=str(exc), error="imap_auth")
        return ToolResult(
            success=True,
            content=f"Retrieved {len(messages)} email(s) from the last {months} months.",
            raw={"messages": messages},
        )
