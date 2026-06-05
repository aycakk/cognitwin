"""tools/gmail_tool.py — Gmail read tool (BaseTool subclass).

Implements step 2 of the BaseTool roadmap (see src/tools/base_tool.py):
read the connected account's recent academic mail. Read-only — never sends.

Credentials come from src.auth.google_oauth.get_credentials() (single-user).
All googleapiclient imports are lazy so importing this module does not require
the Google libraries when the feature is disabled.

Public surface:
  GmailTool().list_recent(months=6, max_results=200) -> list[dict]
      Each dict: {id, thread_id, subject, sender, date, snippet, body}
  GmailTool().execute(query, **kwargs) -> ToolResult   (BaseTool contract)
"""

from __future__ import annotations

import base64
import logging
from datetime import date, timedelta
from typing import Any, Optional

from src.tools.base_tool import BaseTool, ToolResult

logger = logging.getLogger(__name__)

# Gmail search query: academic-relevant keywords (broad net; the extractor's
# deterministic prefilter narrows further). Kept in the search to cut the
# message volume Google returns before we fetch bodies.
_ACADEMIC_QUERY_TERMS = (
    "assignment OR homework OR exam OR quiz OR deadline OR submission "
    "OR ödev OR sınav OR vize OR final OR teslim OR proje OR midterm"
)


def _after_clause(months: int) -> str:
    """Build a Gmail `after:YYYY/MM/DD` clause `months` back from today."""
    cutoff = date.today() - timedelta(days=int(months) * 30)
    return f"after:{cutoff.year}/{cutoff.month:02d}/{cutoff.day:02d}"


def _header(headers: list[dict], name: str) -> str:
    for h in headers or []:
        if h.get("name", "").lower() == name.lower():
            return h.get("value", "") or ""
    return ""


def _decode_part(data: str) -> str:
    try:
        return base64.urlsafe_b64decode(data.encode("utf-8")).decode("utf-8", errors="replace")
    except Exception:
        return ""


def _extract_body(payload: dict) -> str:
    """Walk the MIME tree and return the best-effort text/plain body."""
    if not payload:
        return ""
    mime = payload.get("mimeType", "")
    body = payload.get("body", {}) or {}
    if mime == "text/plain" and body.get("data"):
        return _decode_part(body["data"])
    # Recurse into parts; prefer text/plain, fall back to first text/html.
    html_fallback = ""
    for part in payload.get("parts", []) or []:
        pm = part.get("mimeType", "")
        if pm == "text/plain" and part.get("body", {}).get("data"):
            return _decode_part(part["body"]["data"])
        if pm.startswith("multipart/"):
            nested = _extract_body(part)
            if nested:
                return nested
        if pm == "text/html" and part.get("body", {}).get("data") and not html_fallback:
            html_fallback = _decode_part(part["body"]["data"])
    return html_fallback


class GmailTool(BaseTool):
    name = "gmail_reader"
    description = "Reads the connected Google account's recent academic emails (read-only)."

    def __init__(self) -> None:
        self._service = None

    def _build_service(self):
        if self._service is not None:
            return self._service
        from googleapiclient.discovery import build  # lazy
        from src.auth.google_oauth import get_credentials  # lazy

        creds = get_credentials()
        self._service = build("gmail", "v1", credentials=creds, cache_discovery=False)
        return self._service

    def list_recent(self, months: int = 6, max_results: int = 200) -> list[dict[str, Any]]:
        """Return recent academic messages (subject + body) for `months` back."""
        service = self._build_service()
        query = f"{_after_clause(months)} ({_ACADEMIC_QUERY_TERMS})"

        ids: list[str] = []
        page_token: Optional[str] = None
        while len(ids) < max_results:
            resp = (
                service.users()
                .messages()
                .list(userId="me", q=query, maxResults=min(100, max_results - len(ids)),
                      pageToken=page_token)
                .execute()
            )
            ids.extend(m["id"] for m in resp.get("messages", []) or [])
            page_token = resp.get("nextPageToken")
            if not page_token:
                break

        out: list[dict[str, Any]] = []
        for mid in ids[:max_results]:
            try:
                msg = (
                    service.users().messages()
                    .get(userId="me", id=mid, format="full")
                    .execute()
                )
            except Exception as exc:
                logger.warning("[GMAIL] fetch failed id=%s: %s", mid, exc)
                continue
            payload = msg.get("payload", {}) or {}
            headers = payload.get("headers", []) or []
            out.append({
                "id": msg.get("id"),
                "thread_id": msg.get("threadId"),
                "subject": _header(headers, "Subject"),
                "sender": _header(headers, "From"),
                "date": _header(headers, "Date"),
                "snippet": msg.get("snippet", "") or "",
                "body": _extract_body(payload),
            })
        logger.info("[GMAIL] listed %d academic messages (months=%d)", len(out), months)
        return out

    def execute(self, query: str, **kwargs) -> ToolResult:
        months = int(kwargs.get("months", 6))
        max_results = int(kwargs.get("max_results", 200))
        messages = self.list_recent(months=months, max_results=max_results)
        return ToolResult(
            success=True,
            content=f"Retrieved {len(messages)} academic email(s) from the last {months} months.",
            raw={"messages": messages},
        )
