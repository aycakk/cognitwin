"""Unit tests for the deadline-aware agenda (genuinely-useful student feature)."""

from datetime import date

import pytest

from src.services.api.student_agenda import (
    is_deadline_query,
    build_deadline_digest,
    compose_deadline_answer,
    deadline_sources,
)

_PROFILE = {
    "courses": [
        {"id": "c-hist", "name": "History"},
        {"id": "c-math", "name": "Mathematics"},
    ],
    "assignments": [
        {"title": "Republic Era presentation", "course_id": "c-hist", "days_offset": 1, "priority": "high", "status": "Pending"},
        {"title": "Derivative problem set 4", "course_id": "c-math", "days_offset": 3, "priority": "high", "status": "Pending"},
        {"title": "Past task", "course_id": "c-math", "days_offset": -2, "status": "Pending"},
        {"title": "Done task", "course_id": "c-math", "days_offset": 2, "status": "Done"},
    ],
    "exams": [
        {"title": "Math written", "course_id": "c-math", "days_offset": 5, "topics": ["Derivatives"]},
    ],
}
_TODAY = date(2026, 6, 12)


class TestDetection:
    @pytest.mark.parametrize("q", [
        "yaklaşan teslimlerim neler",
        "bu hafta hangi sınavlarım var",
        "en yakın ödev teslim tarihim ne",
        "hangi ödevlere öncelik vermeliyim",
        "what's due this week",
        "my upcoming exams",
    ])
    def test_triggers_on_aggregate_queries(self, q):
        assert is_deadline_query(q) is True

    @pytest.mark.parametrize("q", [
        "OR701 sınavı ne zaman",
        "recursion nedir",
        "hocaya mail yaz",
        "Fundamentals of Blockchain Presentations ne zaman",
    ])
    def test_does_not_trigger_on_specific_lookups(self, q):
        assert is_deadline_query(q) is False


class TestDigest:
    def test_sorted_and_excludes_past_and_done(self):
        d = build_deadline_digest(_PROFILE, "yaklaşan ödev ve sınavlarım", today=_TODAY)
        titles = [it["title"] for it in d["items"]]
        assert "Past task" not in titles          # past-due excluded
        assert "Done task" not in titles          # completed excluded
        assert titles == sorted(titles, key=lambda t: {  # nearest first
            "Republic Era presentation": 1, "Derivative problem set 4": 3, "Math written": 5,
        }[t])

    def test_assignment_only_scope(self):
        d = build_deadline_digest(_PROFILE, "yaklaşan teslimlerim", today=_TODAY)
        assert all(it["kind"] == "assignment" for it in d["items"])

    def test_exam_only_scope(self):
        d = build_deadline_digest(_PROFILE, "yaklaşan sınavlarım", today=_TODAY)
        assert all(it["kind"] == "exam" for it in d["items"])

    def test_this_week_horizon(self):
        d = build_deadline_digest(_PROFILE, "bu hafta neler var", today=_TODAY)
        assert all(it["days"] <= 7 for it in d["items"])

    def test_nearest_only(self):
        d = build_deadline_digest(_PROFILE, "en yakın teslim", today=_TODAY)
        assert len(d["items"]) == 1
        assert d["items"][0]["title"] == "Republic Era presentation"

    def test_dates_computed_from_offset(self):
        d = build_deadline_digest(_PROFILE, "yaklaşan ödevlerim", today=_TODAY)
        first = d["items"][0]
        assert first["date"] == "2026-06-13"   # today + 1
        assert first["when"] == "yarın"


class TestCompose:
    def test_answer_lists_items_and_nudge(self):
        d = build_deadline_digest(_PROFILE, "yaklaşan ödevlerim", today=_TODAY)
        text = compose_deadline_answer(d)
        assert "Republic Era presentation" in text
        assert "yüksek öncelik" in text
        assert "En acil" in text

    def test_empty_is_friendly(self):
        d = build_deadline_digest({"assignments": [], "exams": [], "courses": []}, "yaklaşan ödevlerim", today=_TODAY)
        text = compose_deadline_answer(d)
        assert "görünmüyor" in text

    def test_sources_built_from_items(self):
        d = build_deadline_digest(_PROFILE, "yaklaşan ödevlerim", today=_TODAY)
        cards = deadline_sources(d)
        assert len(cards) == len(d["items"])
        assert cards[0]["meta"]["source_type"] == "academic_profile"
