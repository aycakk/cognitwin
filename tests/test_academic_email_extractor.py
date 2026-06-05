"""tests/test_academic_email_extractor.py — hybrid email → task extraction.

Covers the deterministic path (use_llm=False) and the date parser. The LLM
path is exercised with a monkeypatched _llm_structure so no model/network is
needed. chromadb/ollama are stubbed in case a lazy import is triggered.
"""

from __future__ import annotations

import sys
import types
import unittest
from datetime import date
from unittest.mock import MagicMock


def _stub(name: str) -> types.ModuleType:
    mod = types.ModuleType(name)
    sys.modules[name] = mod
    return mod


if "chromadb" not in sys.modules:
    _ch = _stub("chromadb")
    _ch.PersistentClient = MagicMock          # type: ignore[attr-defined]
    _ch.Collection = MagicMock                # type: ignore[attr-defined]
if "ollama" not in sys.modules:
    _ol = _stub("ollama")
    _ol.chat = MagicMock()                    # type: ignore[attr-defined]

from src.shared import academic_patterns as ap          # noqa: E402
from src.ingestion import academic_email_extractor as ex  # noqa: E402


class AcademicPatternsTest(unittest.TestCase):
    def test_classify_kinds(self):
        self.assertEqual(ap.classify_academic_kind("Midterm exam next week"), "exam")
        self.assertEqual(ap.classify_academic_kind("Pop quiz tomorrow"), "quiz")
        self.assertEqual(ap.classify_academic_kind("Ödev teslimi"), "assignment")
        self.assertIsNone(ap.classify_academic_kind("Lunch with friends"))

    def test_parse_iso_and_numeric(self):
        ref = date(2026, 6, 4)
        self.assertEqual(ap.parse_due_date("due 2026-06-20", ref), "2026-06-20")
        self.assertEqual(ap.parse_due_date("son tarih 20/06/2026", ref), "2026-06-20")

    def test_parse_relative(self):
        ref = date(2026, 6, 4)  # Thursday
        self.assertEqual(ap.parse_due_date("due tomorrow", ref), "2026-06-05")
        self.assertEqual(ap.parse_due_date("in 3 days", ref), "2026-06-07")

    def test_parse_month_name(self):
        ref = date(2026, 1, 1)
        self.assertEqual(ap.parse_due_date("exam on 23 Mayıs", ref), "2026-05-23")
        self.assertEqual(ap.parse_due_date("due May 23, 2026", ref), "2026-05-23")

    def test_parse_none(self):
        self.assertIsNone(ap.parse_due_date("no date here", date(2026, 6, 4)))

    def test_extract_deadline_explicit_beats_relative(self):
        ref = date(2026, 6, 5)
        # An explicit date must win over a stray 'bugün'/'today' in the body.
        txt = "Presentation in class - 18-05-2026. Bugün toplantı var."
        self.assertEqual(ap.extract_deadline(txt, ref), "2026-05-18")

    def test_extract_deadline_keyword_proximity(self):
        ref = date(2026, 6, 5)
        txt = "Email sent. Son tarih 8 Haziran 2026 olarak güncellendi."
        self.assertEqual(ap.extract_deadline(txt, ref), "2026-06-08")

    def test_extract_deadline_relative_last_resort(self):
        ref = date(2026, 6, 5)
        self.assertEqual(ap.extract_deadline("sadece bugün", ref), "2026-06-05")
        self.assertIsNone(ap.extract_deadline("no date at all", ref))


class DeterministicExtractionTest(unittest.TestCase):
    def test_skips_non_academic(self):
        msgs = [{"id": "1", "subject": "Weekend plans", "body": "Let's hike."}]
        self.assertEqual(ex.extract_tasks_from_messages(msgs, use_llm=False), [])

    def test_extracts_and_dedupes(self):
        msgs = [
            {"id": "m1", "subject": "Assignment 3 due", "body": "Submit by 2026-06-20."},
            {"id": "m1", "subject": "Assignment 3 due", "body": "duplicate"},  # same id
            {"id": "m2", "subject": "Final exam", "body": "Exam on 23 Mayıs 2026"},
        ]
        tasks = ex.extract_tasks_from_messages(msgs, use_llm=False)
        self.assertEqual(len(tasks), 2)  # m1 deduped
        by_id = {t["email_id"]: t for t in tasks}
        self.assertEqual(by_id["m1"]["type"], "assignment")
        self.assertEqual(by_id["m1"]["due_date"], "2026-06-20")
        self.assertEqual(by_id["m2"]["type"], "exam")
        self.assertEqual(by_id["m2"]["due_date"], "2026-05-23")

    def test_llm_path_with_monkeypatch(self):
        ex._llm_structure = lambda subj, body: {  # type: ignore[assignment]
            "type": "exam", "course": "Math 101", "title": "Calculus Midterm",
            "due_date": "2026-06-15", "confidence": "high",
        }
        msgs = [{"id": "x1", "subject": "midterm", "body": "math exam soon"}]
        tasks = ex.extract_tasks_from_messages(msgs, use_llm=True)
        self.assertEqual(len(tasks), 1)
        self.assertEqual(tasks[0]["course"], "Math 101")
        self.assertEqual(tasks[0]["confidence"], "high")
        self.assertEqual(tasks[0]["due_date"], "2026-06-15")

    def test_llm_backfills_date_when_missing(self):
        ex._llm_structure = lambda subj, body: {  # type: ignore[assignment]
            "type": "assignment", "course": "", "title": "Essay",
            "due_date": "", "confidence": "low",
        }
        msgs = [{"id": "y1", "subject": "essay due 2026-07-01", "body": "homework"}]
        tasks = ex.extract_tasks_from_messages(msgs, use_llm=True)
        self.assertEqual(tasks[0]["due_date"], "2026-07-01")  # deterministic backfill


if __name__ == "__main__":
    unittest.main()
