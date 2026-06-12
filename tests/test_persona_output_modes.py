"""tests/test_persona_output_modes.py — persona-aware output differs per profile.

Verifies that Alice (short/last_minute/sprint/practice) and Bob
(detailed/regular/weekly/concept) receive visibly different output across
all 7 Student Agent intents without any LLM or ChromaDB calls.
"""
from __future__ import annotations

import importlib.util
import sys
import types


def _real_module_available(name: str) -> bool:
    """True if `name` resolves to a genuine importable package, not a stub
    left behind in sys.modules by another test module."""
    existing = sys.modules.get(name)
    if existing is not None:
        return getattr(existing, "__spec__", None) is not None
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


# ---------------------------------------------------------------------------
# Stub heavy dependencies before any project imports
# ---------------------------------------------------------------------------
for _mod in [
    "chromadb", "chromadb.api", "chromadb.api.types",
    "ollama",
    "SPARQLWrapper",
    "fastapi", "fastapi.routing",
    "pydantic",
    "uvicorn",
]:
    if _mod not in sys.modules:
        sys.modules[_mod] = types.ModuleType(_mod)

# rdflib is only stubbed when genuinely unavailable — stubbing it
# unconditionally would clobber sys.modules["rdflib"] for the rest of the
# test session and break other tests that need the real package.
if not _real_module_available("rdflib"):
    for _mod in [
        "rdflib", "rdflib.graph", "rdflib.namespace", "rdflib.term",
        "rdflib.plugins", "rdflib.plugins.sparql",
    ]:
        if _mod not in sys.modules:
            sys.modules[_mod] = types.ModuleType(_mod)

# Minimal stubs so route-module imports don't crash
import unittest.mock as _mock

# fastapi stubs
_fastapi = sys.modules["fastapi"]
_fastapi.APIRouter = _mock.MagicMock(return_value=_mock.MagicMock())  # type: ignore[attr-defined]
_fastapi.HTTPException = Exception  # type: ignore[attr-defined]
_fastapi.File = _mock.MagicMock()   # type: ignore[attr-defined]
_fastapi.Form = _mock.MagicMock()   # type: ignore[attr-defined]
_fastapi.UploadFile = _mock.MagicMock()  # type: ignore[attr-defined]

# pydantic stubs
_pydantic = sys.modules["pydantic"]
_pydantic.BaseModel = object  # type: ignore[attr-defined]
_pydantic.Field = _mock.MagicMock()  # type: ignore[attr-defined]

# chromadb stubs — Collection must exist as a class so that the return-type
# annotation `-> chromadb.Collection` in chroma_manager.py evaluates without
# AttributeError when chroma_manager is imported transitively in the same
# pytest process as test_student_persona_mvp.py / test_persona_profiler.py.
_chromadb = sys.modules["chromadb"]
_chromadb.PersistentClient = _mock.MagicMock()  # type: ignore[attr-defined]
_chromadb.Collection = _mock.MagicMock          # type: ignore[attr-defined]

# ollama stubs — must expose `chat` and `Client` so that
#   from ollama import chat
# in student_runner.py succeeds when all test files share one pytest process.
_ollama = sys.modules["ollama"]
_ollama.chat = _mock.MagicMock()       # type: ignore[attr-defined]
_ollama.Client = _mock.MagicMock()     # type: ignore[attr-defined]

# ---------------------------------------------------------------------------
import unittest

from src.services.api.student_agent_routes import (
    _compose_study_plan,
    _compose_exam_prep,
    _compose_assignment_help,
    _compose_resources,
    _compose_course_memory,
    _compose_academic_qa,
    _compose_email_draft,
    _build_student_output,
    _empty_student_output,
)
from src.ingestion.persona_profiler import PersonaProfile

# ---------------------------------------------------------------------------
# Canonical test personas
# ---------------------------------------------------------------------------

ALICE = PersonaProfile(
    preferred_answer_style="short",
    study_behavior="last_minute",
    planning_preference="sprint_intensive",
    learning_style="practice_focused",
)

BOB = PersonaProfile(
    preferred_answer_style="detailed",
    study_behavior="regular",
    planning_preference="weekly_distributed",
    learning_style="concept_focused",
)

# Shared fixtures
_TOPICS = ["Newton's Laws", "Thermodynamics", "Friction"]
_COURSE = "PHYS101"
_CONF = "medium"
_MSG = "Create a study plan for my physics exam."


# ─────────────────────────────────────────────────────────────────────────────
#  study_plan
# ─────────────────────────────────────────────────────────────────────────────

class TestComposStudyPlan(unittest.TestCase):

    def _a(self):
        return _compose_study_plan(_MSG, _COURSE, _TOPICS, [], _CONF, persona=ALICE)

    def _b(self):
        return _compose_study_plan(_MSG, _COURSE, _TOPICS, [], _CONF, persona=BOB)

    def test_title_differs(self):
        self.assertIn("Sprint", self._a()["title"])
        self.assertIn("Weekly", self._b()["title"])

    def test_schedule_alice_sprint_two_days(self):
        import re as _re
        blocks = self._a()["schedule_blocks"]
        # Extract numeric day numbers ("Day 1 morning", "Day 2", etc.) → {1, 2}
        day_nums = set()
        for b in blocks:
            m = _re.search(r"\bDay\s+(\d+)", b, _re.I)
            if m:
                day_nums.add(int(m.group(1)))
        # Sprint plan must span at most 2 calendar days
        self.assertLessEqual(len(day_nums), 2)

    def test_schedule_bob_distributed(self):
        blocks = self._b()["schedule_blocks"]
        self.assertGreaterEqual(len(blocks), 3)

    def test_next_steps_alice_urgency(self):
        ns = self._a()["next_steps"][0].lower()
        self.assertIn("immediately", ns)

    def test_checklist_short_alice(self):
        # Alice (short style) gets 3-item compact checklist
        self.assertEqual(len(self._a()["checklist"]), 3)

    def test_outputs_differ(self):
        self.assertNotEqual(self._a()["title"], self._b()["title"])
        self.assertNotEqual(self._a()["schedule_blocks"], self._b()["schedule_blocks"])


# ─────────────────────────────────────────────────────────────────────────────
#  exam_prep
# ─────────────────────────────────────────────────────────────────────────────

class TestComposeExamPrep(unittest.TestCase):

    def _a(self):
        return _compose_exam_prep(_MSG, _COURSE, _TOPICS, [], _CONF, persona=ALICE)

    def _b(self):
        return _compose_exam_prep(_MSG, _COURSE, _TOPICS, [], _CONF, persona=BOB)

    def test_title_differs(self):
        self.assertIn("Last-minute", self._a()["title"])
        self.assertIn("Exam preparation", self._b()["title"])

    def test_alice_has_90min_block(self):
        blocks_text = " ".join(self._a()["schedule_blocks"])
        self.assertIn("90 min", blocks_text)

    def test_bob_has_45min_blocks(self):
        blocks_text = " ".join(self._b()["schedule_blocks"])
        self.assertIn("45 min", blocks_text)

    def test_checklist_alice_short(self):
        # short style → 3-item compact list
        self.assertEqual(len(self._a()["checklist"]), 3)

    def test_checklist_bob_detailed(self):
        # detailed style → 4-item list
        self.assertEqual(len(self._b()["checklist"]), 4)

    def test_outputs_differ(self):
        self.assertNotEqual(self._a()["title"], self._b()["title"])


# ─────────────────────────────────────────────────────────────────────────────
#  assignment_help  (non-brief mode)
# ─────────────────────────────────────────────────────────────────────────────

class TestComposeAssignmentHelp(unittest.TestCase):
    """Uses a simple, short message that does NOT trigger brief detection."""

    _SHORT_MSG = "Help with my assignment"

    def _a(self):
        return _compose_assignment_help(
            self._SHORT_MSG, "Some answer.", [], _COURSE, _TOPICS, _CONF, persona=ALICE,
        )

    def _b(self):
        return _compose_assignment_help(
            self._SHORT_MSG, "Some answer.", [], _COURSE, _TOPICS, _CONF, persona=BOB,
        )

    def test_next_steps_alice_practice(self):
        ns0 = self._a()["next_steps"][0].lower()
        self.assertTrue("implementation" in ns0 or "practical" in ns0)

    def test_next_steps_bob_outline(self):
        ns0 = self._b()["next_steps"][0].lower()
        self.assertIn("brief", ns0)

    def test_checklist_differs(self):
        self.assertNotEqual(self._a()["checklist"], self._b()["checklist"])


# ─────────────────────────────────────────────────────────────────────────────
#  resources
# ─────────────────────────────────────────────────────────────────────────────

class TestComposeResources(unittest.TestCase):

    def _a(self):
        return _compose_resources(_MSG, _TOPICS, _COURSE, _CONF, persona=ALICE)

    def _b(self):
        return _compose_resources(_MSG, _TOPICS, _COURSE, _CONF, persona=BOB)

    def test_alice_practice_set_first(self):
        self.assertEqual(self._a()["resources"][0]["type"], "practice set")

    def test_bob_textbook_first(self):
        self.assertEqual(self._b()["resources"][0]["type"], "textbook chapter")

    def test_next_steps_alice_practice(self):
        ns0 = self._a()["next_steps"][0].lower()
        self.assertIn("practice set", ns0)

    def test_next_steps_bob_textbook(self):
        ns0 = self._b()["next_steps"][0].lower()
        self.assertIn("textbook", ns0)

    def test_summary_differs(self):
        self.assertNotEqual(self._a()["summary"], self._b()["summary"])
        self.assertIn("Practice-first", self._a()["summary"])
        self.assertIn("Concept-first", self._b()["summary"])


# ─────────────────────────────────────────────────────────────────────────────
#  course_memory
# ─────────────────────────────────────────────────────────────────────────────

class TestComposeCourseMemory(unittest.TestCase):
    _FOOTPRINT = {"record_count": 10, "upcoming_mentions": []}

    def _a(self):
        return _compose_course_memory(
            _MSG, [], self._FOOTPRINT, _TOPICS, _CONF, persona=ALICE,
        )

    def _b(self):
        return _compose_course_memory(
            _MSG, [], self._FOOTPRINT, _TOPICS, _CONF, persona=BOB,
        )

    def test_next_steps_alice_urgency(self):
        ns0 = self._a()["next_steps"][0].lower()
        self.assertIn("highest-risk", ns0)

    def test_next_steps_bob_methodical(self):
        ns0 = self._b()["next_steps"][0].lower()
        self.assertIn("recent", ns0)

    def test_checklist_alice_first_item(self):
        self.assertIn("Highest-risk", self._a()["checklist"][0])

    def test_checklist_bob_first_item(self):
        self.assertIn("Recent footprint", self._b()["checklist"][0])

    def test_checklists_differ(self):
        self.assertNotEqual(self._a()["checklist"], self._b()["checklist"])


# ─────────────────────────────────────────────────────────────────────────────
#  academic_qa
# ─────────────────────────────────────────────────────────────────────────────

class TestComposeAcademicQA(unittest.TestCase):

    def _a(self):
        return _compose_academic_qa(
            _MSG, "Newton's Laws apply here.", _TOPICS, _CONF, persona=ALICE,
        )

    def _b(self):
        return _compose_academic_qa(
            _MSG, "Newton's Laws apply here.", _TOPICS, _CONF, persona=BOB,
        )

    def test_checklist_alice_two_items(self):
        self.assertEqual(len(self._a()["checklist"]), 2)

    def test_checklist_bob_three_items(self):
        self.assertEqual(len(self._b()["checklist"]), 3)

    def test_next_steps_alice_short(self):
        # Alice (short) gets at most 2 next_steps when topics present
        self.assertLessEqual(len(self._a()["next_steps"]), 2)

    def test_next_steps_bob_detailed(self):
        self.assertEqual(len(self._b()["next_steps"]), 3)

    def test_next_steps_alice_key_point(self):
        self.assertIn("Key point", self._a()["next_steps"][0])

    def test_next_steps_bob_in_depth(self):
        self.assertIn("in depth", self._b()["next_steps"][0])


# ─────────────────────────────────────────────────────────────────────────────
#  email_draft
# ─────────────────────────────────────────────────────────────────────────────

class TestComposeEmailDraft(unittest.TestCase):

    def _a(self):
        return _compose_email_draft(
            "Can you help me with PHYS101?", "Some answer.", [], _COURSE, _CONF,
            persona=ALICE,
        )

    def _b(self):
        return _compose_email_draft(
            "Can you help me with PHYS101?", "Some answer.", [], _COURSE, _CONF,
            persona=BOB,
        )

    def test_checklist_alice_concise(self):
        # Alice (short): "Body is concise"
        labels = [c.lower() for c in self._a()["checklist"]]
        self.assertTrue(any("concise" in lbl for lbl in labels))

    def test_checklist_bob_polite(self):
        # Bob (detailed): "Body is polite and concise"
        labels = [c.lower() for c in self._b()["checklist"]]
        self.assertTrue(any("polite" in lbl for lbl in labels))

    def test_checklists_differ(self):
        self.assertNotEqual(self._a()["checklist"], self._b()["checklist"])

    def test_alice_no_recipient_item(self):
        # Alice checklist (short) omits "Recipient address is correct"
        labels = [c.lower() for c in self._a()["checklist"]]
        self.assertFalse(any("recipient" in lbl for lbl in labels))

    def test_bob_has_recipient_item(self):
        labels = [c.lower() for c in self._b()["checklist"]]
        self.assertTrue(any("recipient" in lbl for lbl in labels))


# ─────────────────────────────────────────────────────────────────────────────
#  _build_student_output  (dispatcher — threads persona to each intent)
# ─────────────────────────────────────────────────────────────────────────────

class TestBuildStudentOutputThreadsPersona(unittest.TestCase):
    """Verify that `persona` is threaded through the dispatcher for each intent."""

    _FOOTPRINT = {"record_count": 5, "upcoming_mentions": [], "available": True,
                  "recent_course_signals": [], "weak_hints": []}
    _ONTOLOGY = {"available": False, "blocks": [], "concepts_used": [], "relations_used": []}
    _GATE_REPORT = {"overall_confidence": "medium", "gates": {}, "conjunction": False,
                    "active_gates": [], "main_warning": None, "recommended_user_action": None}

    def _build(self, intent: str, persona: PersonaProfile) -> dict:
        return _build_student_output(
            intent=intent,
            message=_MSG,
            answer="Newton's Laws apply here.",
            sources=[],
            ontology=self._ONTOLOGY,
            footprint=self._FOOTPRINT,
            gate_report=self._GATE_REPORT,
            degraded=False,
            persona=persona,
        )

    def test_study_plan_title_differs(self):
        a = self._build("study_plan", ALICE)
        b = self._build("study_plan", BOB)
        self.assertNotEqual(a["title"], b["title"])
        self.assertIn("Sprint", a["title"])
        self.assertIn("Weekly", b["title"])

    def test_exam_prep_title_differs(self):
        a = self._build("exam_prep", ALICE)
        b = self._build("exam_prep", BOB)
        self.assertNotEqual(a["title"], b["title"])

    def test_resources_first_type_differs(self):
        a = self._build("resource_recommendation", ALICE)
        b = self._build("resource_recommendation", BOB)
        if a.get("resources") and b.get("resources"):
            self.assertNotEqual(a["resources"][0]["type"], b["resources"][0]["type"])

    def test_course_memory_checklist_differs(self):
        a = self._build("course_memory", ALICE)
        b = self._build("course_memory", BOB)
        self.assertNotEqual(a["checklist"], b["checklist"])

    def test_academic_qa_concept_checklist_empty(self):
        # For a conceptual message inside academic_qa, subintent resolves to
        # concept_explanation → explanation policy → no planner fields.
        concept_msg = "pointer nedir?"
        a = _build_student_output(
            intent="academic_qa", message=concept_msg,
            answer="Pointer bellek adresini tutar.",
            sources=[], ontology=self._ONTOLOGY, footprint=self._FOOTPRINT,
            gate_report=self._GATE_REPORT, degraded=False, persona=ALICE,
        )
        b = _build_student_output(
            intent="academic_qa", message=concept_msg,
            answer="Pointer bellek adresini tutar.",
            sources=[], ontology=self._ONTOLOGY, footprint=self._FOOTPRINT,
            gate_report=self._GATE_REPORT, degraded=False, persona=BOB,
        )
        self.assertEqual(a["checklist"], [])
        self.assertEqual(b["checklist"], [])

    def test_email_draft_checklist_differs(self):
        a = self._build("email_draft", ALICE)
        b = self._build("email_draft", BOB)
        self.assertNotEqual(a["checklist"], b["checklist"])

    def test_assignment_help_next_steps_differ(self):
        # Build with a short non-brief message so persona governs the output
        # (brief detection fires only for messages with structured task language).
        short_msg = "Help me with my homework on Newton"
        a = _build_student_output(
            intent="assignment_help",
            message=short_msg,
            answer="Newton's Laws apply here.",
            sources=[],
            ontology=self._ONTOLOGY,
            footprint=self._FOOTPRINT,
            gate_report=self._GATE_REPORT,
            degraded=False,
            persona=ALICE,
        )
        b = _build_student_output(
            intent="assignment_help",
            message=short_msg,
            answer="Newton's Laws apply here.",
            sources=[],
            ontology=self._ONTOLOGY,
            footprint=self._FOOTPRINT,
            gate_report=self._GATE_REPORT,
            degraded=False,
            persona=BOB,
        )
        # practice_focused Alice: first step is about implementation/practical
        # concept_focused Bob: first step is about re-reading the brief/outline
        ns_a = a["next_steps"][0].lower()
        ns_b = b["next_steps"][0].lower()
        self.assertNotEqual(ns_a, ns_b)


# ─────────────────────────────────────────────────────────────────────────────
#  No-persona guard — None persona gives neutral defaults (no crash)
# ─────────────────────────────────────────────────────────────────────────────

class TestNoPersonaDefaults(unittest.TestCase):
    """When persona=None, all composers must return valid (non-empty) output."""

    def test_study_plan_no_persona(self):
        out = _compose_study_plan(_MSG, _COURSE, _TOPICS, [], _CONF, persona=None)
        self.assertTrue(out["title"])
        self.assertTrue(out["schedule_blocks"])

    def test_exam_prep_no_persona(self):
        out = _compose_exam_prep(_MSG, _COURSE, _TOPICS, [], _CONF, persona=None)
        self.assertTrue(out["title"])

    def test_resources_no_persona(self):
        out = _compose_resources(_MSG, _TOPICS, _COURSE, _CONF, persona=None)
        self.assertTrue(out["resources"])
        # Default (no persona) is concept_focused fallback → textbook first
        self.assertEqual(out["resources"][0]["type"], "textbook chapter")

    def test_course_memory_no_persona(self):
        fp = {"record_count": 3, "upcoming_mentions": []}
        out = _compose_course_memory(_MSG, [], fp, _TOPICS, _CONF, persona=None)
        self.assertTrue(out["next_steps"])

    def test_academic_qa_no_persona(self):
        out = _compose_academic_qa(_MSG, "Answer here.", _TOPICS, _CONF, persona=None)
        self.assertTrue(out["checklist"])

    def test_email_draft_no_persona(self):
        out = _compose_email_draft("Help with email", "Answer.", [], _COURSE, _CONF, persona=None)
        self.assertTrue(out["checklist"])


if __name__ == "__main__":
    unittest.main()
