"""tests/test_procrastination.py — deterministic procrastination score."""

from __future__ import annotations

import unittest

from src.services.api import procrastination


def _profile(*, postpones=0, shortenings=0, streak=0, deadlines=None):
    return {
        "personalization": {
            "postpones_last_7d": postpones,
            "shortenings_last_7d": shortenings,
            "streak_days": streak,
        },
        "deadlines": deadlines or [],
    }


class ProcrastinationTest(unittest.TestCase):
    def test_clean_slate_is_low(self):
        out = procrastination.compute_score(_profile())
        self.assertEqual(out["score"], 0)
        self.assertEqual(out["level"], "low")

    def test_postpones_raise_score(self):
        out = procrastination.compute_score(_profile(postpones=3))
        self.assertGreater(out["score"], 0)
        self.assertTrue(any("postponement" in f["label"] for f in out["factors"]))

    def test_overdue_and_imminent(self):
        deadlines = [
            {"kind": "assignment", "days_left": -1, "title": "late"},
            {"kind": "assignment", "days_left": 1, "title": "soon"},
            {"kind": "exam", "days_left": 4, "title": "exam"},
        ]
        out = procrastination.compute_score(_profile(deadlines=deadlines))
        self.assertGreaterEqual(out["score"], 15 + 12 + 5)

    def test_streak_relief_reduces_score(self):
        deadlines = [{"kind": "assignment", "days_left": 1, "title": "soon"}]
        high = procrastination.compute_score(_profile(deadlines=deadlines))
        relieved = procrastination.compute_score(_profile(streak=5, deadlines=deadlines))
        self.assertLess(relieved["score"], high["score"])

    def test_score_clamped_0_100(self):
        deadlines = [{"kind": "assignment", "days_left": -1, "title": f"x{i}"} for i in range(20)]
        out = procrastination.compute_score(_profile(postpones=20, deadlines=deadlines))
        self.assertLessEqual(out["score"], 100)
        self.assertGreaterEqual(out["score"], 0)
        self.assertEqual(out["level"], "high")


if __name__ == "__main__":
    unittest.main()
