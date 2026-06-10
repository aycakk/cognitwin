"""tools/calendar_tool.py — Google Calendar write tool (BaseTool subclass).

Implements step 1 of the BaseTool roadmap (see src/tools/base_tool.py):
create calendar events for extracted academic tasks. Idempotent — each event
carries extendedProperties.private.cogni_task_id, so re-creating the same task
updates the existing event instead of duplicating it.

Credentials come from src.auth.google_oauth.get_credentials() (single-user).
googleapiclient imports are lazy.

Public surface:
  CalendarTool().upsert_event(task_id, summary, start_date, ...) -> dict
  CalendarTool().find_by_task_id(task_id) -> dict | None
  CalendarTool().execute(query, **kwargs) -> ToolResult   (BaseTool contract)
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from src.tools.base_tool import BaseTool, ToolResult

logger = logging.getLogger(__name__)

_TASK_ID_KEY = "cogni_task_id"


class CalendarTool(BaseTool):
    name = "google_calendar"
    description = "Creates/updates Google Calendar events for academic tasks (idempotent)."

    def __init__(self, calendar_id: str = "primary") -> None:
        self._service = None
        self._calendar_id = calendar_id

    def _build_service(self):
        if self._service is not None:
            return self._service
        from googleapiclient.discovery import build  # lazy
        from src.auth.google_oauth import get_credentials  # lazy

        creds = get_credentials()
        self._service = build("calendar", "v3", credentials=creds, cache_discovery=False)
        return self._service

    def find_by_task_id(self, task_id: str) -> Optional[dict]:
        """Return the existing event for `task_id`, or None."""
        service = self._build_service()
        resp = (
            service.events()
            .list(
                calendarId=self._calendar_id,
                privateExtendedProperty=f"{_TASK_ID_KEY}={task_id}",
                maxResults=1,
                singleEvents=True,
            )
            .execute()
        )
        items = resp.get("items", []) or []
        return items[0] if items else None

    def upsert_event(
        self,
        task_id: str,
        summary: str,
        start_date: str,
        *,
        description: str = "",
        all_day: bool = True,
        start_datetime: Optional[str] = None,
        end_datetime: Optional[str] = None,
    ) -> dict[str, Any]:
        """Create or update a calendar event keyed by `task_id`.

        Args:
            task_id:     stable id used for dedupe (extendedProperties).
            summary:     event title.
            start_date:  YYYY-MM-DD (used when all_day=True).
            all_day:     True → all-day event on start_date; False → timed,
                         requires start_datetime/end_datetime (RFC3339).
        Returns the Google event resource. Idempotent.
        """
        service = self._build_service()

        if all_day:
            body: dict[str, Any] = {
                "summary": summary,
                "description": description,
                "start": {"date": start_date},
                "end": {"date": start_date},
            }
        else:
            body = {
                "summary": summary,
                "description": description,
                "start": {"dateTime": start_datetime},
                "end": {"dateTime": end_datetime or start_datetime},
            }
        body["extendedProperties"] = {"private": {_TASK_ID_KEY: task_id}}

        existing = self.find_by_task_id(task_id)
        if existing is not None:
            updated = (
                service.events()
                .update(calendarId=self._calendar_id, eventId=existing["id"], body=body)
                .execute()
            )
            logger.info("[CALENDAR] updated event task_id=%s id=%s", task_id, updated.get("id"))
            return updated

        created = (
            service.events().insert(calendarId=self._calendar_id, body=body).execute()
        )
        logger.info("[CALENDAR] created event task_id=%s id=%s", task_id, created.get("id"))
        return created

    def execute(self, query: str, **kwargs) -> ToolResult:
        task_id = kwargs.get("task_id")
        summary = kwargs.get("summary") or query
        start_date = kwargs.get("start_date")
        if not task_id or not start_date:
            return ToolResult(
                success=False,
                content="task_id and start_date are required to create a calendar event.",
                error="missing_params",
            )
        event = self.upsert_event(
            task_id=task_id,
            summary=summary,
            start_date=start_date,
            description=kwargs.get("description", ""),
        )
        return ToolResult(
            success=True,
            content=f"Calendar event ready: {summary} on {start_date}.",
            raw={"event_id": event.get("id"), "html_link": event.get("htmlLink")},
        )
