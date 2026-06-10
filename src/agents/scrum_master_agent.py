"""agents/scrum_master_agent.py — Rule-based Scrum Master coordination agent.

This agent does NOT use ChromaDB / vector memory.  It operates on local
sprint state persisted at data/sprint_state.json using deterministic rule
logic.  State I/O is delegated to SprintStateStore — the single
architectural owner of sprint_state.json.

Coordination with the Developer pipeline happens through the shared
SprintStateStore: developer_runner reads sprint context via
SprintStateStore.read_context_block().  This agent is the WRITE owner.
"""

from __future__ import annotations

import logging
import re
from datetime import date, datetime
from typing import Any

from src.agents.capability_manifest import CapabilityManifest
from src.pipeline.scrum_team.sprint_state_store import SprintStateStore

logger = logging.getLogger(__name__)


_SM_MANIFEST = CapabilityManifest(
    role="ScrumMasterAgent",
    intents=(
        "assign",
        "blockers",
        "sprint_status",
        "standup",
        "retrospective",
        "review",
        "delegate",
        "promote_story",
        "add_task",
        "update_task",
        "set_goal",
        "sprint_planning",
        "sprint_analysis",
    ),
    inputs=(
        "sprint_goal",
        "sprint_backlog",
        "task_status",
        "impediment",
        "team_capacity",
    ),
    outputs=(
        "standup_summary",
        "impediment_action",
        "retrospective_action",
        "sprint_health_signal",
        "task_assignment",
    ),
    gates_consumed=("C1", "C4", "C5", "C7", "A1"),
    ontology_classes_referenced=(
        "ScrumMaster",
        "SprintPlanning",
        "DailyScrum",
        "SprintReview",
        "SprintRetrospective",
        "Impediment",
        "SprintGoal",
    ),
)

# ─────────────────────────────────────────────────────────────────────────────
#  Intent detection — Turkish + English keywords
# ─────────────────────────────────────────────────────────────────────────────

_INTENT_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("assign",        re.compile(
        r"\bata\b|assign|ver\s+görevi|devret|görevi\s+ver|üzerine\s+al", re.I)),
    ("blockers",      re.compile(
        r"engell?e|blocker|impedi|tıkan|durdu|askıda|blocked", re.I)),
    ("sprint_status", re.compile(
        r"sprint\s+durum|ilerleme|progress|ne\s+kadar|tamamland|status\b", re.I)),
    ("standup",       re.compile(
        r"standup|daily\b|günlük|dün\s+ne|bugün\s+ne|gündem", re.I)),
    ("retrospective", re.compile(
        r"retro|geribild|iyileştir|öğren|aksayan|retrospektif", re.I)),
    ("review",        re.compile(
        r"\breview\b|sprint\s+inceleme|demo\b|göster|teslim\s+et", re.I)),
    ("delegate",      re.compile(
        r"delegasyon|deleg[ae]|kim\s+yap|kime\s+ver|kim\s+üstlen|distribute|dağıt", re.I)),
    # promote_story must precede add_task — both match "sprint'e ekle" but
    # promote_story requires an S-NNN story ID prefix.
    ("promote_story", re.compile(
        r"S-\d+.*(?:sprint'?e|sprinte|sprint\s+ekle|promote|terfi|sprint'?e\s+al)",
        re.I)),
    ("add_task",      re.compile(
        r"görev\s+ekle|yeni\s+görev|backlog.?a\s+ekle|sprint.?e\s+ekle|add\s+task", re.I)),
    ("update_task",   re.compile(
        r"güncelle|update\s+task|durum\s+değiştir|status\s+set|tamamlandı\s+olarak", re.I)),
    ("set_goal",      re.compile(
        r"sprint\s+hedef|hedef\s+belirle|goal\s+set|set\s+goal", re.I)),
    # New-project sprint planning from PO stories — must precede sprint_analysis
    # so that workflow-generated prompts containing PO output are caught here.
    ("sprint_planning", re.compile(
        r"ürün\s+sahibi.*hikaye"
        r"|po.*oluşturulan"
        r"|hangi\s+görevler.*önceliklendirilmeli"
        r"|sprint\s+kapasite.*atama"
        r"|kabul\s+kriterleri.*öncelik"
        r"|backlog.*sprint\s+plan",
        re.I,
    )),
    # Open-ended reasoning questions — must stay LAST so specific patterns win first.
    ("sprint_analysis", re.compile(
        r"riskli|risk\s+ne|en\s+büyük|kritik|tehlike|sorun\s+ne"
        r"|öneri|tavsiye|ne\s+yapmal|hangi\s+görev"
        r"|odaklan|sağlık\s+dur|analiz|değerlendir"
        r"|ne\s+düşün|önerir\s+misin|en\s+önemli",
        re.I,
    )),
]


class ScrumMasterAgent:
    """
    Rule-based Scrum Master coordination agent.

    Reads and writes local sprint state via SprintStateStore (the single
    architectural owner of data/sprint_state.json).
    Applies deterministic rules for task assignment, blocker detection,
    sprint health aggregation, ceremony facilitation, and developer delegation.

    Developer pipeline integration
    ────────────────────────────────
    Both this agent and developer_runner share the same SprintStateStore.
    developer_runner calls SprintStateStore.read_context_block() (read-only).
    This agent is the write owner of sprint state.
    """

    def __init__(self, state_store: SprintStateStore | None = None) -> None:
        self._store = state_store or SprintStateStore()

    @classmethod
    def capability_manifest(cls) -> CapabilityManifest:
        return _SM_MANIFEST

    # ─────────────────────────────────────────────────────────────────────────
    #  Public API (called by scrum_master_runner and external callers)
    # ─────────────────────────────────────────────────────────────────────────

    def handle_query(self, query: str) -> str:
        """
        Route the query to the appropriate rule handler and return a
        structured text response.  No LLM is called here.

        The entire load → modify → save cycle runs under the store's
        state_lock so that concurrent requests cannot interleave their
        read-modify-write operations.
        """
        intent = self._detect_intent(query)

        with self._store.state_lock():
            state = self._store.load()
            handlers = {
                "assign":        lambda: self._handle_assign(query, state),
                "blockers":      lambda: self._handle_blockers(state),
                "sprint_status": lambda: self._handle_sprint_status(state),
                "standup":       lambda: self._handle_standup(state),
                "retrospective": lambda: self._handle_retrospective(state),
                "review":        lambda: self._handle_review(state),
                "delegate":      lambda: self._handle_delegate(query, state),
                "add_task":        lambda: self._handle_add_task(query, state),
                "update_task":     lambda: self._handle_update_task(query, state),
                "set_goal":        lambda: self._handle_set_goal(query, state),
                "promote_story":   lambda: self._handle_promote_story(query, state),
                "sprint_analysis": lambda: self._handle_sprint_analysis(query, state),
            }
            result = handlers.get(intent, lambda: self._handle_general(state))()

        logger.debug("scrum: intent=%r query=%r", intent, query[:80])
        return result

    def get_current_assignments(self) -> list[dict]:
        """Return non-done assigned tasks."""
        return self._store.get_assignments()

    def get_sprint_goal(self) -> str:
        """Return the current sprint goal string."""
        return self._store.get_sprint_goal()

    def get_blocked_tasks(self) -> list[dict]:
        """Return all blocked tasks (for external monitoring)."""
        return self._store.get_blocked_tasks()

    def detect_intent(self, query: str) -> str:
        """Public entry point for intent detection (delegates to _detect_intent)."""
        return self._detect_intent(query)

    # ─────────────────────────────────────────────────────────────────────────
    #  Intent detection
    # ─────────────────────────────────────────────────────────────────────────

    def _detect_intent(self, query: str) -> str:
        for intent, pattern in _INTENT_PATTERNS:
            if pattern.search(query):
                return intent
        return "general"

    # ─────────────────────────────────────────────────────────────────────────
    #  Rule Handlers
    # ─────────────────────────────────────────────────────────────────────────

    def _handle_assign(self, query: str, state: dict) -> str:
        """
        Parse task ID and developer ID from query, record the assignment.

        Rule: task must exist in the sprint backlog; developer must be in the
        team roster.  Falls back to 'developer-default' if no match.
        """
        tasks    = state.get("tasks", [])
        team     = state.get("team", [])
        team_ids = {m["id"] for m in team}

        task_match = re.search(r"\b(T-\d+)\b", query, re.I)
        dev_match  = re.search(r"(developer[-\w]*)", query, re.I)

        if not task_match:
            return (
                "A task ID is required to assign a task (e.g. T-001).\n"
                f"Tasks in the sprint backlog: {self._task_list_short(tasks)}"
            )

        task_id = task_match.group(1).upper()
        dev_id  = dev_match.group(1).lower() if dev_match else "developer-default"
        if dev_id not in team_ids:
            dev_id = "developer-default"

        task = next((t for t in tasks if t["id"] == task_id), None)
        if task is None:
            return (
                f"Task {task_id} was not found in the sprint backlog.\n"
                f"Available tasks: {self._task_list_short(tasks)}"
            )

        task["assignee"]    = dev_id
        task["assigned_at"] = datetime.now().isoformat(timespec="seconds")
        if task.get("status") == "todo":
            task["status"] = "in_progress"
        self._store.save(state)

        return (
            f"Task Assigned\n"
            f"  ID       : {task_id}\n"
            f"  Title    : {task.get('title', '-')}\n"
            f"  Assignee : {dev_id}\n"
            f"  Status   : {task['status']}\n"
            f"  Priority : {task.get('priority', 'medium')}\n"
            f"  Sprint   : {state['sprint']['id']}"
        )

    def _handle_blockers(self, state: dict) -> str:
        """List blocked tasks with owner and blocker description."""
        tasks   = state.get("tasks", [])
        blocked = [t for t in tasks if t.get("status") == "blocked"]

        if not blocked:
            return (
                f"There are currently no blocked tasks in sprint "
                f"'{state['sprint']['id']}'.\n"
                "The sprint flow looks healthy."
            )

        lines = [
            f"Blocked Tasks — Sprint: {state['sprint']['id']}",
            f"Goal: {state['sprint'].get('goal', '-')}",
            "",
        ]
        for t in blocked:
            lines += [
                f"  • [{t['id']}] {t.get('title', '-')}",
                f"    Assignee : {t.get('assignee', 'unassigned')}",
                f"    Blocker  : {t.get('blocker', 'no description provided')}",
                f"    Priority : {t.get('priority', 'medium')}",
                "",
            ]
        lines.append(
            f"{len(blocked)} blocked task(s) in total. "
            "Resolve these impediments within the sprint day."
        )
        return "\n".join(lines)

    def _handle_sprint_status(self, state: dict) -> str:
        """Aggregate task counts by status and compute story-point completion."""
        tasks  = state.get("tasks", [])
        sprint = state.get("sprint", {})

        if not tasks:
            return (
                f"Sprint '{sprint.get('id', '?')}' does not contain any tasks yet.\n"
                "Use the 'add task: <title>' command to build the sprint backlog."
            )

        counts: dict[str, int] = {"todo": 0, "in_progress": 0, "blocked": 0, "done": 0}
        total_pts = done_pts = 0

        for t in tasks:
            s = t.get("status", "todo")
            counts[s] = counts.get(s, 0) + 1
            pts = int(t.get("story_points", 0) or 0)
            total_pts += pts
            if s == "done":
                done_pts += pts

        completion = (done_pts / total_pts * 100) if total_pts else 0.0
        health = (
            "Critical" if counts["blocked"] > 1
            else "At Risk" if counts["blocked"] == 1
            else "Good"
        )

        return "\n".join([
            f"Sprint Status Report — {sprint.get('id', '?')}",
            f"  Goal        : {sprint.get('goal', '-')}",
            f"  Dates       : {sprint.get('start', '-')} ->{sprint.get('end', '-')}",
            f"  Total       : {len(tasks)} tasks",
            f"  To Do       : {counts['todo']}",
            f"  In Progress : {counts['in_progress']}",
            f"  Blocked     : {counts['blocked']}",
            f"  Done        : {counts['done']}",
            f"  Completion  : {completion:.0f}%  (story-point based)",
            f"  Sprint Health: {health}",
        ])

    def _handle_standup(self, state: dict) -> str:
        """Generate a structured standup prompt for the team."""
        tasks   = state.get("tasks", [])
        sprint  = state.get("sprint", {})
        in_prog = [t for t in tasks if t.get("status") == "in_progress"]
        blocked = [t for t in tasks if t.get("status") == "blocked"]

        lines = [
            f"Daily Standup — {date.today()} | Sprint: {sprint.get('id', '?')}",
            f"Goal: {sprint.get('goal', '-')}",
            "",
            "For each team member:",
            "  1. What did you complete yesterday?",
            "  2. What will you do today?",
            "  3. Are there any impediments in your way?",
        ]

        if in_prog:
            lines += ["", "In-Progress Tasks:"]
            for t in in_prog:
                lines.append(
                    f"  • [{t['id']}] {t.get('title', '-')}"
                    f" ->{t.get('assignee', 'unassigned')}"
                )

        if blocked:
            lines += ["", "⚠ Blocked (Urgent Review):"]
            for t in blocked:
                lines.append(
                    f"  • [{t['id']}] {t.get('title', '-')}"
                    f" | Blocker: {t.get('blocker', '?')}"
                )

        lines += ["", "Scrum Master Note: Resolve the impediments within the sprint day."]
        return "\n".join(lines)

    def _handle_retrospective(self, state: dict) -> str:
        """Generate retrospective prompts based on sprint outcome."""
        sprint  = state.get("sprint", {})
        tasks   = state.get("tasks", [])
        done    = [t for t in tasks if t.get("status") == "done"]
        blocked = [t for t in tasks if t.get("status") == "blocked"]
        todo    = [t for t in tasks if t.get("status") == "todo"]

        lines = [
            f"Sprint Retrospective — {sprint.get('id', '?')}",
            f"Goal: {sprint.get('goal', '-')}",
            "",
            "What Went Well (Keep):",
            "  • What progressed as expected?",
            "  • Which practices should continue in the next sprint?",
            "",
            "What Can Be Improved (Improve):",
            "  • What progressed slower or harder than expected?",
        ]
        if blocked:
            lines.append(f"  • {len(blocked)} task(s) were blocked — what were the reasons?")
        if todo:
            lines.append(f"  • {len(todo)} task(s) were not completed — why?")

        lines += [
            "",
            "Action Items (Actions):",
            "  • What is the most important lesson learned from this sprint?",
            "  • What is one thing you want to change in the next sprint?",
            "",
            f"Summary: {len(done)} done | "
            f"{len(todo)} remaining | "
            f"{len(blocked)} blocked",
        ]
        return "\n".join(lines)

    def _handle_review(self, state: dict) -> str:
        """Generate sprint review / demo summary."""
        sprint = state.get("sprint", {})
        tasks  = state.get("tasks", [])
        done   = [t for t in tasks if t.get("status") == "done"]
        remain = [t for t in tasks if t.get("status") != "done"]

        total_pts = sum(int(t.get("story_points", 0) or 0) for t in tasks)
        done_pts  = sum(int(t.get("story_points", 0) or 0) for t in done)

        lines = [
            f"Sprint Review — {sprint.get('id', '?')}",
            f"  Goal   : {sprint.get('goal', '-')}",
            f"  Dates  : {sprint.get('start', '-')} ->{sprint.get('end', '-')}",
            "",
            f"Completed ({len(done)}/{len(tasks)}):",
        ]
        for t in done:
            lines.append(f"  [OK][{t['id']}] {t.get('title', '-')}")

        if remain:
            lines += ["", f"Not Completed ({len(remain)}):"]
            for t in remain:
                lines.append(
                    f"  [--][{t['id']}] {t.get('title', '-')} — {t.get('status', '-')}"
                )

        lines.append(
            f"\nVelocity: {done_pts} / {total_pts} story points completed."
        )
        return "\n".join(lines)

    def _handle_delegate(self, query: str, state: dict) -> str:
        """
        Suggest which developer should handle each unassigned task.

        Rule:
          - Count active (non-done) tasks per developer.
          - Assign the next unassigned task to the developer with the lowest load.
          - Ties broken by team roster order.
        """
        tasks  = state.get("tasks", [])
        team   = state.get("team", [])

        if not team:
            return "No registered developer found on the team."

        load: dict[str, int] = {m["id"]: 0 for m in team}
        for t in tasks:
            assignee = t.get("assignee")
            if assignee and t.get("status") not in ("done",) and assignee in load:
                load[assignee] += 1

        sorted_devs = sorted(team, key=lambda m: load.get(m["id"], 0))
        unassigned  = [
            t for t in tasks
            if not t.get("assignee") and t.get("status") == "todo"
        ]

        lines = ["Task Distribution Suggestion (Scrum Master Delegation Rule):", ""]

        if not unassigned:
            lines.append("No task awaiting assignment — all tasks are assigned.")
        else:
            for i, task in enumerate(unassigned):
                dev    = sorted_devs[i % len(sorted_devs)]
                reason = (
                    "lowest load"
                    if load.get(dev["id"], 0) == min(load.values())
                    else "capacity balance"
                )
                lines.append(
                    f"  • [{task['id']}] {task.get('title', '-')}"
                    f" ->suggestion: {dev['id']}"
                    f"  ({reason}, active tasks: {load.get(dev['id'], 0)})"
                )

        lines += ["", "Current Developer Loads:"]
        for m in team:
            lines.append(f"  {m['id']}: {load.get(m['id'], 0)} active task(s)")

        return "\n".join(lines)

    def _handle_add_task(self, query: str, state: dict) -> str:
        """
        Add a new task to the sprint backlog.

        Parses the title from text after 'görev ekle:' / 'add task:' or
        uses the entire query as the title.  Generates the next T-NNN ID.
        """
        tasks = state.get("tasks", [])

        title_match = re.search(
            r"(?:görev\s+ekle|add\s+task|yeni\s+görev|backlog.?a\s+ekle"
            r"|sprint.?e\s+ekle)[:\s]+(.+)",
            query, re.I,
        )
        title = title_match.group(1).strip() if title_match else query.strip()

        nums   = [
            int(t["id"].split("-")[1])
            for t in tasks
            if re.match(r"T-\d+", t.get("id", ""))
        ] or [0]
        new_id = f"T-{(max(nums) + 1):03d}"

        new_task: dict[str, Any] = {
            "id":           new_id,
            "title":        title[:120],
            "type":         "story",
            "status":       "todo",
            "assignee":     None,
            "priority":     "medium",
            "story_points": 0,
            "blocker":      None,
            "created_at":   datetime.now().isoformat(timespec="seconds"),
        }
        tasks.append(new_task)
        state["tasks"] = tasks
        self._store.save(state)

        return (
            f"New task added\n"
            f"  ID      : {new_id}\n"
            f"  Title   : {title[:80]}\n"
            f"  Status  : todo\n"
            f"  Sprint  : {state['sprint']['id']}\n"
            "  Note: To assign ->'assign {id} to developer-default'"
        )

    def _handle_update_task(self, query: str, state: dict) -> str:
        """
        Update task status.

        Looks for a T-NNN ID and a status keyword in the query.
        Status keywords: todo, in_progress/devam, blocked/engel, done/tamamlandı.
        """
        tasks = state.get("tasks", [])

        task_match   = re.search(r"\b(T-\d+)\b", query, re.I)
        status_match = re.search(
            r"\b(todo|in[_\s]progress|devam|blocked|engel|done|tamamlandı)\b",
            query, re.I,
        )

        if not task_match:
            return (
                "A task ID is required to update a task (e.g. T-001).\n"
                f"Available tasks: {self._task_list_short(tasks)}"
            )

        task_id = task_match.group(1).upper()
        task    = next((t for t in tasks if t["id"] == task_id), None)
        if task is None:
            return f"Task {task_id} not found."

        if status_match:
            raw = status_match.group(1).lower()
            status_map = {
                "todo": "todo",
                "in_progress": "in_progress",
                "in progress": "in_progress",
                "devam": "in_progress",
                "blocked": "blocked",
                "engel": "blocked",
                "done": "done",
                "tamamlandı": "done",
            }
            new_status = status_map.get(raw, raw)
            task["status"]     = new_status
            task["updated_at"] = datetime.now().isoformat(timespec="seconds")
            self._store.save(state)
            return (
                f"Task {task_id} updated.\n"
                f"  Title  : {task.get('title', '-')}\n"
                f"  Status : {new_status}"
            )

        return (
            f"Task {task_id} found but no new status was specified.\n"
            "Valid statuses: todo | in_progress | blocked | done"
        )

    def _handle_set_goal(self, query: str, state: dict) -> str:
        """Update the sprint goal text."""
        goal_match = re.search(
            r"(?:sprint\s+hedef|hedef\s+belirle|goal\s+set|set\s+goal)[:\s]+(.+)",
            query, re.I,
        )
        if not goal_match:
            return (
                "No sprint goal was specified.\n"
                "Example: 'set goal: Complete the authentication module'"
            )
        goal = goal_match.group(1).strip()
        state["sprint"]["goal"] = goal
        self._store.save(state)
        return (
            f"Sprint goal updated.\n"
            f"  Sprint : {state['sprint']['id']}\n"
            f"  Goal   : {goal}"
        )

    def _handle_sprint_analysis(self, query: str, state: dict) -> str:
        """
        Deterministic sprint risk and health analysis for open-ended questions.

        Derives risk signals from sprint state using Scrum-framework heuristics.
        No LLM is called.  All output is grounded in sprint_state.json fields.

        Risk signals evaluated (severity 1–3):
          3 — Blocked task (especially high-priority)
          3 — High-priority task unassigned and not started
          2 — High-priority task still in todo (assigned but not started)
          2 — WIP limit exceeded relative to team size
          2 — Bus factor: all active tasks on a single developer
          2 — Delivery pressure: low completion % with open blockers
          1 — Unassigned tasks remaining
        """
        sprint = state.get("sprint", {})
        tasks  = state.get("tasks", [])
        team   = state.get("team", [])

        if not tasks:
            return (
                f"Sprint '{sprint.get('id', '?')}' does not contain any tasks yet. "
                "Risk analysis cannot be performed.\n"
                "To add a task: 'add task: <title>'"
            )

        risks: list[tuple[int, str]] = []  # (severity, description)

        # ── Signal 1: Blocked tasks ───────────────────────────────────────────
        blocked = [t for t in tasks if t.get("status") == "blocked"]
        for t in blocked:
            priority = t.get("priority", "medium")
            sev      = 3 if priority == "high" else 2
            risks.append((sev, (
                f"[BLOCKER] [{t['id']}] {t.get('title', '-')} "
                f"— priority: {priority}, "
                f"blocker: {t.get('blocker') or 'no description provided'}"
            )))

        # ── Signal 2: High-priority tasks not yet started ────────────────────
        for t in tasks:
            if t.get("priority") == "high" and t.get("status") == "todo":
                if not t.get("assignee"):
                    risks.append((3, (
                        f"[UNASSIGNED + HIGH PRIORITY] [{t['id']}] {t.get('title', '-')} "
                        "— not started and unassigned"
                    )))
                else:
                    risks.append((2, (
                        f"[NOT STARTED] [{t['id']}] {t.get('title', '-')} "
                        "— high priority, still todo"
                    )))

        # ── Signal 3: WIP limit ───────────────────────────────────────────────
        in_progress = [t for t in tasks if t.get("status") == "in_progress"]
        team_size   = max(len(team), 1)
        wip_limit   = team_size * 2
        if len(in_progress) > wip_limit:
            risks.append((2, (
                f"[WIP LIMIT EXCEEDED] In-progress tasks: {len(in_progress)} "
                f"(recommended upper bound for team size {team_size}: {wip_limit})"
            )))

        # ── Signal 4: Bus factor ──────────────────────────────────────────────
        active_assignees = {
            t.get("assignee")
            for t in tasks
            if t.get("assignee") and t.get("status") != "done"
        }
        if len(team) > 1 and len(active_assignees) <= 1:
            sole = next(iter(active_assignees), "unknown")
            risks.append((2, (
                f"[BUS FACTOR] All active tasks are assigned to a single developer ({sole})"
            )))

        # ── Signal 5: Unassigned tasks ────────────────────────────────────────
        unassigned = [
            t for t in tasks
            if not t.get("assignee") and t.get("status") == "todo"
        ]
        if unassigned:
            risks.append((1, (
                f"[UNASSIGNED] {len(unassigned)} task(s) have no owner: "
                + ", ".join(t["id"] for t in unassigned)
            )))

        # ── Signal 6: Delivery pressure ───────────────────────────────────────
        total_pts = sum(int(t.get("story_points", 0) or 0) for t in tasks)
        done_pts  = sum(
            int(t.get("story_points", 0) or 0)
            for t in tasks if t.get("status") == "done"
        )
        completion_pct = (done_pts / total_pts * 100) if total_pts else 0.0
        if completion_pct < 30 and blocked:
            risks.append((2, (
                f"[DELIVERY PRESSURE] {completion_pct:.0f}% completed "
                f"and {len(blocked)} impediment(s) open — sprint goal is at risk"
            )))

        # Sort highest severity first
        risks.sort(key=lambda r: r[0], reverse=True)

        _SEV_LABEL = {3: "CRITICAL", 2: "MEDIUM", 1: "LOW"}

        lines = [
            f"Sprint Risk Analysis — {sprint.get('id', '?')}",
            f"Goal: {sprint.get('goal', '-')}",
            "",
        ]

        if not risks:
            lines += [
                "Sprint is healthy — no critical risk detected.",
                "",
                f"Status: {len(in_progress)} in progress | "
                f"{sum(1 for t in tasks if t.get('status') == 'done')} done | "
                "0 blocked",
            ]
            return "\n".join(lines)

        top_sev, top_desc = risks[0]
        lines += [
            f"Highest-Risk Item [{_SEV_LABEL.get(top_sev, '?')}]:",
            f"  {top_desc}",
            "",
            f"All Risk Signals ({len(risks)} total):",
        ]
        for sev, desc in risks:
            lines.append(f"  [{_SEV_LABEL.get(sev, '?')}] {desc}")

        lines += [
            "",
            f"Sprint Completion: {completion_pct:.0f}%  ({done_pts}/{total_pts} story points)",
            "",
            "Scrum Master Recommendation:",
        ]

        if blocked:
            lines.append(
                f"  → There are {len(blocked)} impediment(s). "
                "Discuss them as a priority in today's standup."
            )
        high_unassigned = [t for t in unassigned if t.get("priority") == "high"]
        if high_unassigned:
            lines.append(
                f"  → {len(high_unassigned)} high-priority task(s) are unassigned. "
                "Take ownership immediately."
            )
        if len(in_progress) > wip_limit:
            lines.append(
                f"  → Reduce the number of in-progress tasks to {wip_limit}; "
                "it improves focus and speeds up delivery."
            )
        if not blocked and not high_unassigned and len(in_progress) <= wip_limit:
            lines.append("  → Keep the current pace; track minor risks in the daily standup.")

        return "\n".join(lines)

    # ─────────────────────────────────────────────────────────────────────────
    #  Sprint Planning Check — called by sprint_loop during PHASE 2.5
    # ─────────────────────────────────────────────────────────────────────────

    def sprint_planning_check(self, story_ids: list, state_store) -> dict:
        """Inspect backlog stories and return a readiness report.

        SM ONLY READS — never edits stories, priorities, or AC.
        Those remain Product Owner responsibilities.

        Returns
        -------
        dict with keys:
          ready            list[str]  — story IDs that look ready
          needs_refinement list[str]  — story IDs missing AC
          risks            list[str]  — risk labels detected
          health_baseline  str        — healthy | at_risk | critical
        """
        ready: list[str] = []
        needs_refinement: list[str] = []
        risks: list[str] = []
        seen_titles: set[str] = set()

        for sid in story_ids:
            story = state_store.get_story(sid)
            if story is None:
                continue

            title = (story.get("title") or "").strip()
            ac    = story.get("acceptance_criteria") or []

            if not title:
                risks.append(f"empty_story_title:{sid}")
                needs_refinement.append(sid)
                continue

            title_lower = title.lower()
            if title_lower in seen_titles:
                risks.append(f"duplicate_story:{sid}")
            seen_titles.add(title_lower)

            if not ac:
                risks.append(f"missing_acceptance_criteria:{sid}")
                needs_refinement.append(sid)
            else:
                ready.append(sid)

        total = len(story_ids)
        nr    = len(needs_refinement)

        if total == 0 or nr == 0:
            health_baseline = "healthy"
        elif nr / total <= 0.4:
            health_baseline = "at_risk"
        else:
            health_baseline = "critical"

        return {
            "ready":            ready,
            "needs_refinement": needs_refinement,
            "risks":            risks,
            "health_baseline":  health_baseline,
        }

    def _handle_promote_story(self, query: str, state: dict) -> str:
        """Promote a backlog story into the sprint as a task.

        Looks for an S-NNN story ID in the query, then delegates to
        SprintStateStore.promote_to_sprint() which moves the story into
        the tasks array.  SM is the sprint write owner — only SM promotes.
        """
        story_match = re.search(r"\b(S-\d+)\b", query, re.I)
        if not story_match:
            return (
                "A story ID is required to promote a story (e.g. S-001).\n"
                "Usage: add S-001 to sprint"
            )
        story_id = story_match.group(1).upper()

        task_id = self._store.promote_story_to_sprint_task(story_id)
        if task_id is None:
            return f"Story not found: {story_id}"

        return (
            f"Story added to sprint\n"
            f"  Story  : {story_id}\n"
            f"  Task   : {task_id}\n"
            f"  Status : todo\n"
            f"  Note: To assign -> 'assign {task_id} to developer-default'"
        )

    def _handle_general(self, state: dict) -> str:
        """Fallback: return sprint summary and usage hints."""
        sprint  = state.get("sprint", {})
        tasks   = state.get("tasks", [])
        total   = len(tasks)
        done    = sum(1 for t in tasks if t.get("status") == "done")
        blocked = sum(1 for t in tasks if t.get("status") == "blocked")

        return "\n".join([
            f"Scrum Master Agent — Sprint: {sprint.get('id', '?')}",
            f"Goal: {sprint.get('goal', '-')}",
            f"Total: {total} tasks | Done: {done} | Blocked: {blocked}",
            "",
            "Supported commands:",
            "  • What is the sprint status?",
            "  • What are the blocked tasks?",
            "  • assign T-001 to developer-default",
            "  • Daily standup",
            "  • Retrospective",
            "  • Sprint review",
            "  • add task: <title>",
            "  • update T-001 status to done",
            "  • set goal: <goal text>",
            "  • add S-001 to sprint",
            "  • Who should I delegate the task to?",
        ])

    # ─────────────────────────────────────────────────────────────────────────
    #  Helpers
    # ─────────────────────────────────────────────────────────────────────────

    def _task_list_short(self, tasks: list[dict]) -> str:
        if not tasks:
            return "(empty backlog)"
        return ", ".join(t["id"] for t in tasks[:12])
