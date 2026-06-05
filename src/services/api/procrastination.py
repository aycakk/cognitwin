"""services/api/procrastination.py — deterministic procrastination score.

Derives a 0–100 procrastination score (higher = more procrastination) from
signals that already exist in the materialized Lumi profile — no LLM, no new
state. Reuses:
  * personalization.postpones_last_7d / shortenings_last_7d   (sliding windows)
  * personalization.completed_plan_count / accepted_suggestions_count
  * personalization.streak_days
  * materialized deadlines (days_left) + assignment statuses

The score is additive and clamped; each contributing signal is returned as a
human-readable factor so the dashboard can explain *why*.

Public API:
    compute_score(materialized_profile) -> {
        "score": int 0-100,
        "level": "low" | "moderate" | "high",
        "factors": [ {"label": str, "points": int}, ... ],
    }
"""

from __future__ import annotations

from typing import Any

_COMPLETED_STATUSES = ("Completed", "Submitted")

# Weights (points added to the procrastination score).
_W_POSTPONE = 8          # per postpone in the last 7 days
_W_SHORTEN = 4           # per plan-shortening in the last 7 days (cramming signal)
_W_IMMINENT_PENDING = 12  # per pending task due within 2 days
_W_SOON_PENDING = 5       # per pending task due within 3-5 days
_W_OVERDUE = 15          # per overdue pending task
_STREAK_RELIEF = 4       # points removed per consecutive active day (capped)


def _level(score: int) -> str:
    if score >= 66:
        return "high"
    if score >= 33:
        return "moderate"
    return "low"


def compute_score(profile: dict[str, Any]) -> dict[str, Any]:
    """Compute the procrastination score from a materialized profile dict.

    `profile` should be the output of student_profile_store.materialize_dates
    (so it carries `deadlines` with days_left and `personalization` windows).
    """
    factors: list[dict[str, Any]] = []
    score = 0

    p = profile.get("personalization") or {}

    # ── Postponements (last 7d) ──────────────────────────────────────────────
    postpones = int(p.get("postpones_last_7d", 0))
    if postpones:
        pts = postpones * _W_POSTPONE
        score += pts
        factors.append({"label": f"{postpones} postponement(s) in the last 7 days", "points": pts})

    # ── Cramming (plan shortenings, last 7d) ─────────────────────────────────
    shortenings = int(p.get("shortenings_last_7d", 0))
    if shortenings:
        pts = shortenings * _W_SHORTEN
        score += pts
        factors.append({"label": f"{shortenings} last-minute plan shortening(s)", "points": pts})

    # ── Pending tasks vs. their deadlines ────────────────────────────────────
    overdue = imminent = soon = 0
    for d in profile.get("deadlines", []) or []:
        # deadlines only contains non-completed assignments + all exams; treat
        # the assignment side as the pending signal.
        days_left = d.get("days_left")
        if days_left is None:
            continue
        if days_left < 0:
            overdue += 1
        elif days_left <= 2:
            imminent += 1
        elif days_left <= 5:
            soon += 1

    if overdue:
        pts = overdue * _W_OVERDUE
        score += pts
        factors.append({"label": f"{overdue} overdue task(s)", "points": pts})
    if imminent:
        pts = imminent * _W_IMMINENT_PENDING
        score += pts
        factors.append({"label": f"{imminent} task(s) due within 2 days", "points": pts})
    if soon:
        pts = soon * _W_SOON_PENDING
        score += pts
        factors.append({"label": f"{soon} task(s) due within 3-5 days", "points": pts})

    # ── Streak relief (consistency lowers the score) ─────────────────────────
    streak = int(p.get("streak_days", 0))
    if streak:
        relief = min(streak * _STREAK_RELIEF, 20)
        score -= relief
        factors.append({"label": f"{streak}-day active streak", "points": -relief})

    score = max(0, min(100, score))
    return {"score": score, "level": _level(score), "factors": factors}
