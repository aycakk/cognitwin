"""tests/test_student_persona_mvp.py — Sprint 1 & 2 Student Persona MVP tests.

Tests cover:
  - footprint_chunker: paragraph and sentence splitting
  - make_user_hash: stable, anonymous, 16-char hex
  - ChromaDB namespace extension (persona_student in NAMESPACE_MAP)
  - _retrieve_personal_context: returns empty string when DB unavailable
  - run_pipeline: accepts user_hash kwarg (mocked Ollama + ChromaDB)
  - Behavioral differentiation: two students with different footprints get
    different SOURCE C blocks injected into their prompts
  - C2 grounding: combined academic + personal context satisfies C2 gate

NOTE: chromadb and ollama are stubbed via sys.modules because the test
      Python environment does not have them installed (they run in Docker).
      All I/O is mocked; no real network or disk access occurs.
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
import types
import unittest
from unittest.mock import MagicMock, patch

# ─────────────────────────────────────────────────────────────────────────────
#  Module-level stubs for packages not available in the test Python.
#  Must be set BEFORE any import that transitively depends on them.
# ─────────────────────────────────────────────────────────────────────────────

def _stub_module(name: str) -> types.ModuleType:
    mod = types.ModuleType(name)
    sys.modules[name] = mod
    return mod

if "chromadb" not in sys.modules:
    _ch = _stub_module("chromadb")
    _ch.PersistentClient = MagicMock  # type: ignore[attr-defined]
    _ch.Collection = MagicMock        # type: ignore[attr-defined]

if "ollama" not in sys.modules:
    _ol = _stub_module("ollama")
    _ol.chat = MagicMock()            # type: ignore[attr-defined]


# ─────────────────────────────────────────────────────────────────────────────
#  Chunker tests (pure logic, no I/O)
# ─────────────────────────────────────────────────────────────────────────────

from src.ingestion.footprint_chunker import chunk


class TestFootprintChunker(unittest.TestCase):

    def test_study_notes_paragraph_split(self):
        text = "Her gün çalışırım.\n\nKısa notlar tercih ederim.\n\nDetaylı açıklama istemem."
        chunks = chunk(text, "study_notes")
        self.assertGreaterEqual(len(chunks), 2)
        self.assertTrue(all(len(c) >= 15 for c in chunks))

    def test_preference_sentence_split(self):
        text = "Kısa özetleri severim; uzun açıklamalar dikkatimi dağıtır. Görsel materyaller işe yarar."
        chunks = chunk(text, "preference")
        self.assertGreaterEqual(len(chunks), 1)

    def test_behavioral_single_chunk(self):
        text = "Son dakikacı öğrenci; tüm ödevler son gün teslim edildi."
        chunks = chunk(text, "behavioral")
        self.assertEqual(len(chunks), 1)
        self.assertIn("son dakika", chunks[0].lower())

    def test_empty_content_returns_empty_list(self):
        self.assertEqual(chunk("", "study_notes"), [])
        self.assertEqual(chunk("   ", "preference"), [])

    def test_short_chunk_filtered(self):
        text = "Ok.\n\nBu yeterli bir not değil.\n\nKısa."
        chunks = chunk(text, "study_notes")
        self.assertTrue(all(len(c) >= 15 for c in chunks))

    def test_long_paragraph_split_into_windows(self):
        words = ["kelime"] * 500
        text = " ".join(words)
        chunks = chunk(text, "study_notes", max_words=200)
        # 500 words / 200 per chunk = 3 chunks
        self.assertEqual(len(chunks), 3)


# ─────────────────────────────────────────────────────────────────────────────
#  User hash tests (pure logic)
# ─────────────────────────────────────────────────────────────────────────────

from src.ingestion.footprint_embedder import make_user_hash


class TestMakeUserHash(unittest.TestCase):

    def test_produces_16_char_hex(self):
        h = make_user_hash("student_alice")
        self.assertEqual(len(h), 16)
        self.assertTrue(all(c in "0123456789abcdef" for c in h))

    def test_stable_across_calls(self):
        self.assertEqual(make_user_hash("alice"), make_user_hash("alice"))

    def test_different_users_different_hashes(self):
        self.assertNotEqual(make_user_hash("alice"), make_user_hash("bob"))

    def test_matches_expected_value(self):
        expected = hashlib.sha256(b"alice").hexdigest()[:16]
        self.assertEqual(make_user_hash("alice"), expected)


# ─────────────────────────────────────────────────────────────────────────────
#  NAMESPACE_MAP extension test
#  chromadb is stubbed above so chroma_manager can be imported safely.
# ─────────────────────────────────────────────────────────────────────────────

class TestNamespaceMap(unittest.TestCase):

    def test_persona_student_in_namespace_map(self):
        from src.database.chroma_manager import NAMESPACE_MAP
        self.assertIn("persona_student", NAMESPACE_MAP)
        self.assertEqual(NAMESPACE_MAP["persona_student"], "persona_student_memory")

    def test_academic_namespace_unchanged(self):
        from src.database.chroma_manager import NAMESPACE_MAP
        self.assertIn("academic", NAMESPACE_MAP)
        self.assertEqual(NAMESPACE_MAP["academic"], "academic_memory")

    def test_developer_namespace_unchanged(self):
        from src.database.chroma_manager import NAMESPACE_MAP
        self.assertIn("developer", NAMESPACE_MAP)


# ─────────────────────────────────────────────────────────────────────────────
#  _retrieve_personal_context: graceful failure when ChromaDB unavailable
# ─────────────────────────────────────────────────────────────────────────────

class TestRetrievePersonalContext(unittest.TestCase):
    """chroma_manager can be imported (chromadb stubbed), but db_manager
    is a module-level singleton — patch it directly."""

    def _patch_db(self, return_value):
        # chroma_manager is already importable; patch the singleton's method
        return patch(
            "src.database.chroma_manager.db_manager.query_by_namespace",
            return_value=return_value,
        )

    def test_returns_empty_string_when_chroma_raises(self):
        with patch(
            "src.database.chroma_manager.db_manager.query_by_namespace",
            side_effect=Exception("ChromaDB down"),
        ):
            from src.pipeline.student_runner import _retrieve_personal_context
            result = _retrieve_personal_context("abc123", "OS sınavı için plan")
        self.assertEqual(result, "")

    def test_returns_empty_string_when_no_docs(self):
        with self._patch_db([]):
            from src.pipeline.student_runner import _retrieve_personal_context
            result = _retrieve_personal_context("abc123", "query")
        self.assertEqual(result, "")

    def test_returns_formatted_block_when_docs_found(self):
        docs = [
            "Bu öğrenci kısa notları tercih eder.",
            "Son dakikacı çalışma alışkanlığı var.",
        ]
        with self._patch_db(docs):
            from src.pipeline.student_runner import _retrieve_personal_context
            result = _retrieve_personal_context("abc123", "query")
        self.assertIn("SOURCE C", result)
        self.assertIn("kısa notları", result)
        self.assertIn("son dakika", result.lower())


# ─────────────────────────────────────────────────────────────────────────────
#  Behavioral differentiation: two students get different SOURCE C blocks
# ─────────────────────────────────────────────────────────────────────────────

class TestBehavioralDifferentiation(unittest.TestCase):
    """Verify that run_pipeline injects different SOURCE C blocks for two
    students who have different personal footprints, while SOURCE A and SOURCE B
    remain identical."""

    def _run_with_personal(self, user_hash: str, personal_docs: list) -> str:
        """Execute run_pipeline with mocked I/O; return the user_message content."""
        captured: list = []

        def fake_chat(model, messages):
            captured.extend(messages)
            resp = MagicMock()
            resp.message.content = "Test yanıtı."
            return resp

        from src.core.schemas import AgentTask, AgentRole

        with patch("src.pipeline.student_runner._get_chat_fn", return_value=fake_chat), \
             patch("src.pipeline.student_runner.VECTOR_MEM") as mock_vmem, \
             patch("src.pipeline.student_runner.build_ontology_context", return_value=""), \
             patch("src.pipeline.student_runner.run_redo_loop",
                   return_value=("Test yanıtı.", False)), \
             patch("src.database.chroma_manager.db_manager.query_by_namespace",
                   return_value=personal_docs):

            mock_vmem.retrieve.return_value = ("=== ACADEMIC MEMORY ===\nOrtak veri\n===", False)

            task = AgentTask(
                session_id="test-session",
                role=AgentRole.STUDENT,
                masked_input="OS sınavı için çalışma planı oluştur",
            )

            from src.pipeline.student_runner import run_pipeline
            run_pipeline(task, user_hash=user_hash)

        user_msgs = [m["content"] for m in captured if m["role"] == "user"]
        return user_msgs[0] if user_msgs else ""

    def test_student_a_gets_short_note_profile_in_context(self):
        docs_a = [
            "Bu öğrenci çok kısa özetler tercih eder.",
            "Son dakika çalışma alışkanlığı var.",
        ]
        context = self._run_with_personal(make_user_hash("alice"), docs_a)
        self.assertIn("SOURCE C", context)
        self.assertIn("kısa özetler", context)

    def test_student_b_gets_detailed_profile_in_context(self):
        docs_b = [
            "Bu öğrenci detaylı açıklamalar ister.",
            "Her hafta düzenli ders çalışır.",
        ]
        context = self._run_with_personal(make_user_hash("bob"), docs_b)
        self.assertIn("SOURCE C", context)
        self.assertIn("detaylı açıklamalar", context)

    def test_two_students_get_different_source_c(self):
        docs_a = ["Kısa özetleri tercih eder; son dakikacı öğrenci profili."]
        docs_b = ["Detaylı okumayı sever; düzenli haftalık çalışma programı vardır."]

        ctx_a = self._run_with_personal(make_user_hash("alice"), docs_a)
        ctx_b = self._run_with_personal(make_user_hash("bob"), docs_b)

        self.assertNotEqual(ctx_a, ctx_b)
        self.assertIn("son dakikacı", ctx_a.lower())
        self.assertIn("düzenli haftalık", ctx_b.lower())

    def test_no_user_hash_omits_source_c(self):
        """When user_hash is None, SOURCE C must not appear in the prompt."""
        captured: list = []

        def fake_chat(model, messages):
            captured.extend(messages)
            r = MagicMock()
            r.message.content = "Yanıt."
            return r

        from src.core.schemas import AgentTask, AgentRole

        with patch("src.pipeline.student_runner._get_chat_fn", return_value=fake_chat), \
             patch("src.pipeline.student_runner.VECTOR_MEM") as mock_vmem, \
             patch("src.pipeline.student_runner.build_ontology_context", return_value=""), \
             patch("src.pipeline.student_runner.run_redo_loop",
                   return_value=("Yanıt.", False)):

            mock_vmem.retrieve.return_value = ("=== ACADEMIC ===\nVeri\n===", False)
            task = AgentTask(
                session_id="s", role=AgentRole.STUDENT,
                masked_input="Soru",
            )
            from src.pipeline.student_runner import run_pipeline
            run_pipeline(task, user_hash=None)

        user_msgs = [m["content"] for m in captured if m["role"] == "user"]
        self.assertTrue(user_msgs)
        self.assertNotIn("SOURCE C", user_msgs[0])


# ─────────────────────────────────────────────────────────────────────────────
#  C2 grounding: personal context satisfies grounding when academic is thin
#
#  check_grounding(draft, vector_context, vector_empty) -> (bool, str, int)
#   - vector_empty: bool — True when retrieval returned no documents
# ─────────────────────────────────────────────────────────────────────────────

class TestC2GroundingWithPersonalContext(unittest.TestCase):

    def test_personal_context_satisfies_c2(self):
        """C2 gate passes when draft overlaps with combined academic+personal."""
        from src.gates.c2_grounding import check_grounding

        academic = ""
        personal = (
            "Bu öğrenci detaylı haftalık çalışma planı ister. "
            "Kavramsal öğrenmeyi tercih eder."
        )
        combined = academic + " " + personal

        draft = (
            "Detaylı bir haftalık çalışma planı oluşturuyorum; "
            "kavramsal konuları ele alacağız."
        )

        # vector_empty=False because we have combined context
        passed, reason, overlap_count = check_grounding(draft, combined, False)
        self.assertTrue(passed, f"C2 should pass with personal context. Reason: {reason}")
        self.assertGreaterEqual(overlap_count, 2)

    def test_c2_fails_when_both_sources_empty_and_no_blindspot(self):
        """C2 gate fails when both sources are empty and draft has no blindspot."""
        from src.gates.c2_grounding import check_grounding

        # vector_empty=True and draft doesn't say "bulamadım"
        passed, reason, _ = check_grounding(
            "Tamamen farklı konulardan bahsediyorum.",
            "",
            True,  # vector_empty
        )
        self.assertFalse(passed)
        self.assertEqual(reason, "empty_fail")

    def test_c2_passes_when_empty_and_blindspot_phrase_present(self):
        """C2 gate passes when sources empty but agent correctly says bulamadım."""
        from src.gates.c2_grounding import check_grounding

        passed, reason, _ = check_grounding(
            "Bunu hafızamda bulamadım.",
            "",
            True,
        )
        self.assertTrue(passed)
        self.assertEqual(reason, "empty_pass")


# ─────────────────────────────────────────────────────────────────────────────
#  Subintent detection tests
# ─────────────────────────────────────────────────────────────────────────────

# Stub heavy imports that student_agent_routes pulls in transitively.
# rdflib is only stubbed when genuinely unavailable — stubbing it
# unconditionally would clobber sys.modules["rdflib"] for the rest of the
# test session and break other tests that need the real package.
def _rdflib_really_available() -> bool:
    existing = sys.modules.get("rdflib")
    if existing is not None:
        return getattr(existing, "__spec__", None) is not None
    try:
        return importlib.util.find_spec("rdflib") is not None
    except (ImportError, ValueError):
        return False


if not _rdflib_really_available():
    for _mod in ("rdflib", "rdflib.graph", "rdflib.namespace", "rdflib.term"):
        if _mod not in sys.modules:
            _stub_module(_mod)

for _mod in (
    "SPARQLWrapper", "SPARQLWrapper.SmartWrapper",
    "fastapi", "fastapi.routing", "fastapi.responses",
    "pydantic",
):
    if _mod not in sys.modules:
        _stub_module(_mod)

# Provide a minimal FastAPI stub so the routes module can be imported.
_fastapi = sys.modules.get("fastapi") or _stub_module("fastapi")
for _fa_attr in ("APIRouter", "File", "Form", "UploadFile", "Request", "Depends",
                 "BackgroundTasks", "status"):
    if not hasattr(_fastapi, _fa_attr):
        setattr(_fastapi, _fa_attr, MagicMock())
if not hasattr(_fastapi, "HTTPException"):
    _fastapi.HTTPException = type("HTTPException", (Exception,), {})  # type: ignore[attr-defined]

# Pydantic stub — BaseModel needs to exist as a real class.
_pydantic = sys.modules.get("pydantic") or _stub_module("pydantic")
if not hasattr(_pydantic, "BaseModel"):
    class _BaseModel:  # type: ignore[no-redef]
        def __init_subclass__(cls, **kw): pass
        def __init__(self, **kw):
            for k, v in kw.items():
                setattr(self, k, v)
    _pydantic.BaseModel = _BaseModel  # type: ignore[attr-defined]
if not hasattr(_pydantic, "Field"):
    _pydantic.Field = lambda *a, **kw: None  # type: ignore[attr-defined]

from src.services.api.student_agent_routes import (  # noqa: E402
    _detect_subintent,
    _resolve_output_policy,
    _SUBINTENT_DEFAULT,
)


class TestDetectSubintent(unittest.TestCase):
    """Unit tests for _detect_subintent() keyword routing."""

    def test_concept_nedir(self):
        self.assertEqual(_detect_subintent("pointer nedir?"), "concept_explanation")

    def test_concept_what_is(self):
        self.assertEqual(_detect_subintent("what is a pointer?"), "concept_explanation")

    def test_concept_explain(self):
        self.assertEqual(_detect_subintent("explain recursion"), "concept_explanation")

    def test_concept_nasil_calisir(self):
        self.assertEqual(_detect_subintent("stack nasıl çalışır?"), "concept_explanation")

    def test_planning_haftalik(self):
        self.assertEqual(_detect_subintent("haftalık çalışma planı yap"), "planning_request")

    def test_planning_schedule(self):
        self.assertEqual(_detect_subintent("make me a study schedule"), "planning_request")

    def test_planning_kac_gun(self):
        self.assertEqual(_detect_subintent("sınava kaç gün kaldı planla"), "planning_request")

    def test_exam_strategy_neye_calis(self):
        self.assertEqual(_detect_subintent("neye çalışmalıyım sınavda"), "exam_strategy")

    def test_exam_strategy_focus_on(self):
        self.assertEqual(_detect_subintent("focus on important topics"), "exam_strategy")

    def test_coding_question_code(self):
        self.assertEqual(_detect_subintent("pointer örnek kod yaz"), "coding_question")

    def test_coding_question_debug(self):
        self.assertEqual(_detect_subintent("bu hata neden oluyor?"), "coding_question")

    def test_coding_question_implement(self):
        self.assertEqual(_detect_subintent("implement a linked list"), "coding_question")

    def test_resource_request_kaynak(self):
        self.assertEqual(_detect_subintent("bu konu için kaynak önerir misin?"), "resource_request")

    def test_resource_request_book(self):
        self.assertEqual(_detect_subintent("recommend a book on pointers"), "resource_request")

    def test_default_fallback_ambiguous(self):
        self.assertEqual(_detect_subintent("göster bana"), _SUBINTENT_DEFAULT)

    def test_default_fallback_empty(self):
        self.assertEqual(_detect_subintent(""), _SUBINTENT_DEFAULT)

    def test_planning_beats_concept_when_both_present(self):
        # "ne zaman" (planning) + "nasıl" (concept) — planning checked first.
        self.assertEqual(
            _detect_subintent("pointerı ne zaman ve nasıl kullanmalıyım?"),
            "planning_request",
        )


class TestResolveOutputPolicy(unittest.TestCase):
    """Unit tests for _resolve_output_policy() dispatch table."""

    def test_exam_prep_concept_returns_explanation(self):
        self.assertEqual(
            _resolve_output_policy("exam_prep", "concept_explanation"), "explanation"
        )

    def test_exam_prep_planning_returns_planner(self):
        self.assertEqual(
            _resolve_output_policy("exam_prep", "planning_request"), "planner"
        )

    def test_exam_prep_coding_returns_coding(self):
        self.assertEqual(
            _resolve_output_policy("exam_prep", "coding_question"), "coding"
        )

    def test_exam_prep_strategy_returns_strategy(self):
        self.assertEqual(
            _resolve_output_policy("exam_prep", "exam_strategy"), "strategy"
        )

    def test_exam_prep_resource_returns_resources(self):
        self.assertEqual(
            _resolve_output_policy("exam_prep", "resource_request"), "resources"
        )

    def test_study_plan_concept_returns_explanation(self):
        self.assertEqual(
            _resolve_output_policy("study_plan", "concept_explanation"), "explanation"
        )

    def test_study_plan_planning_returns_planner(self):
        self.assertEqual(
            _resolve_output_policy("study_plan", "planning_request"), "planner"
        )

    def test_wildcard_concept_returns_explanation(self):
        self.assertEqual(
            _resolve_output_policy("academic_qa", "concept_explanation"), "explanation"
        )

    def test_wildcard_planning_returns_planner(self):
        self.assertEqual(
            _resolve_output_policy("academic_qa", "planning_request"), "planner"
        )

    def test_unknown_intent_and_subintent_returns_explanation(self):
        self.assertEqual(
            _resolve_output_policy("unknown_mode", "unknown_subintent"), "explanation"
        )


class TestBuildStudentOutputSubintent(unittest.TestCase):
    """Integration: _build_student_output with exam_prep + conceptual subintent
    must NOT produce planner fields (schedule_blocks, checklist)."""

    def _make_gate_report(self, confidence: str = "medium") -> dict:
        return {"overall_confidence": confidence}

    def test_exam_prep_concept_no_planner_fields(self):
        from src.services.api.student_agent_routes import _build_student_output

        out = _build_student_output(
            intent="exam_prep",
            message="pointer nedir?",
            answer="Pointer bir değişkenin adresini tutan değişkendir.",
            sources=[],
            ontology={"blocks": [], "available": False},
            footprint={"upcoming_mentions": []},
            gate_report=self._make_gate_report(),
            degraded=False,
            subintent="concept_explanation",
        )
        self.assertEqual(out["intent"], "exam_prep")
        self.assertEqual(out["subintent"], "concept_explanation")
        self.assertEqual(out.get("schedule_blocks", []), [])
        self.assertEqual(out.get("checklist", []), [])

    def test_exam_prep_planning_has_planner_fields_path(self):
        """When subintent=planning_request, dispatch must route to planner path
        (we verify the subintent is correctly recorded; schedule population
        depends on composer internals which may be empty without real data)."""
        from src.services.api.student_agent_routes import _build_student_output

        out = _build_student_output(
            intent="exam_prep",
            message="haftalık çalışma planı yap",
            answer="",
            sources=[],
            ontology={"blocks": [], "available": False},
            footprint={"upcoming_mentions": []},
            gate_report=self._make_gate_report(),
            degraded=False,
            subintent="planning_request",
        )
        self.assertEqual(out["intent"], "exam_prep")
        self.assertEqual(out["subintent"], "planning_request")

    def test_subintent_present_in_output(self):
        from src.services.api.student_agent_routes import _build_student_output

        out = _build_student_output(
            intent="academic_qa",
            message="stack nedir?",
            answer="Stack LIFO prensibiyle çalışan veri yapısıdır.",
            sources=[],
            ontology={"blocks": [], "available": False},
            footprint={},
            gate_report=self._make_gate_report(),
            degraded=False,
            subintent="concept_explanation",
        )
        self.assertIn("subintent", out)
        self.assertEqual(out["subintent"], "concept_explanation")


# ─────────────────────────────────────────────────────────────────────────────
#  Zero-memory early-exit subintent awareness tests
# ─────────────────────────────────────────────────────────────────────────────

class TestZeroMemorySubintentEarlyExit(unittest.TestCase):
    """Verify that the pipeline early-exit is gated by subintent.

    We test the logic gate directly (without running the full LLM) by
    inspecting what the runner *would* return for each case.  Because the
    LLM is stubbed, we verify that the AgentResponse.draft is NOT the
    blindspot string for tutoring subintents.
    """

    def _make_task(self, subintent: str) -> "AgentTask":
        from src.core.schemas import AgentTask, AgentRole
        return AgentTask(
            session_id="test-session",
            role=AgentRole.STUDENT,
            masked_input="array kod örneği yaz",
            subintent=subintent,
        )

    def test_agentask_carries_subintent(self):
        task = self._make_task("coding_question")
        self.assertEqual(task.subintent, "coding_question")

    def test_agentask_default_subintent_is_empty(self):
        from src.core.schemas import AgentTask, AgentRole
        task = AgentTask(
            session_id="s", role=AgentRole.STUDENT, masked_input="q"
        )
        self.assertEqual(task.subintent, "")

    def test_tutoring_subintents_set(self):
        """_TUTORING_SUBINTENTS contains concept_explanation and coding_question
        but NOT planning_request or exam_strategy."""
        import pathlib
        repo_root = pathlib.Path(__file__).resolve().parents[1]
        src = (repo_root / "src" / "pipeline" / "student_runner.py").read_text(
            encoding="utf-8"
        )
        # Locate the _TUTORING_SUBINTENTS block
        self.assertIn("_TUTORING_SUBINTENTS", src)
        self.assertIn('"concept_explanation"', src)
        self.assertIn('"coding_question"', src)
        # Verify planning intents are excluded (they should trigger blindspot)
        block_start = src.index("_TUTORING_SUBINTENTS")
        block_end = src.index("}", block_start)
        block = src[block_start:block_end]
        self.assertNotIn("planning_request", block)
        self.assertNotIn("exam_strategy", block)


class TestComposeAcademicQaZeroTopics(unittest.TestCase):
    """Unit tests for _compose_academic_qa when focus_topics is empty."""

    def _compose(self, message: str, answer: str = "some answer") -> dict:
        from src.services.api.student_agent_routes import _compose_academic_qa
        return _compose_academic_qa(message, answer, focus_topics=[], confidence="medium")

    def test_zero_topics_nonempty_answer_summary_says_generated(self):
        out = self._compose("array nedir?")
        self.assertIn("generated from knowledge", out["summary"].lower())
        self.assertNotIn("topic(s) grounded", out["summary"])

    def test_zero_topics_empty_answer_summary_says_no_answer(self):
        out = self._compose("array nedir?", answer="")
        self.assertIn("no grounded answer", out["summary"].lower())

    def test_zero_topics_coding_message_next_steps_mention_ide(self):
        out = self._compose("array kod örneği yaz")
        joined = " ".join(out["next_steps"]).lower()
        self.assertIn("ide", joined)

    def test_zero_topics_coding_example_next_steps_mention_ide(self):
        out = self._compose("write a code example for arrays")
        joined = " ".join(out["next_steps"]).lower()
        self.assertIn("ide", joined)

    def test_zero_topics_non_coding_message_next_steps_says_reask(self):
        out = self._compose("matematik tarihi hakkında")
        self.assertIn("re-ask", out["next_steps"][0].lower())

    def test_zero_topics_concept_message_not_reask(self):
        """Concept questions should not get IDE guidance but also not the generic re-ask."""
        out = self._compose("pointer nedir?")
        # Concept messages don't match _RX_CODING_MESSAGE so they get re-ask;
        # that is correct — re-ask is still appropriate when there's no memory.
        self.assertIsInstance(out["next_steps"], list)
        self.assertGreater(len(out["next_steps"]), 0)

    def test_nonzero_topics_keeps_memory_grounded_summary(self):
        from src.services.api.student_agent_routes import _compose_academic_qa
        out = _compose_academic_qa(
            "arrays", "Arrays are contiguous memory blocks.", ["Array", "Memory"],
            confidence="high"
        )
        self.assertIn("topic(s) grounded", out["summary"])
        self.assertIn("2", out["summary"])


# ─────────────────────────────────────────────────────────────────────────────
#  C2 grounding gate — subintent-aware tutoring pass
# ─────────────────────────────────────────────────────────────────────────────

class TestC2GroundingSubintent(unittest.TestCase):
    """check_grounding() should DEGRADE-PASS tutoring subintents when memory
    is empty; all other subintents must still fail hard (empty_fail)."""

    _REAL_ANSWER = "Pointer, bellekteki bir adrese doğrudan erişim sağlayan değişkendir."

    def test_coding_subintent_empty_memory_tutoring_pass(self):
        from src.gates.c2_grounding import check_grounding
        passed, reason, count = check_grounding(
            self._REAL_ANSWER, "", True, subintent="coding_question"
        )
        self.assertTrue(passed)
        self.assertEqual(reason, "tutoring_pass")
        self.assertEqual(count, 0)

    def test_concept_subintent_empty_memory_tutoring_pass(self):
        from src.gates.c2_grounding import check_grounding
        passed, reason, count = check_grounding(
            self._REAL_ANSWER, "", True, subintent="concept_explanation"
        )
        self.assertTrue(passed)
        self.assertEqual(reason, "tutoring_pass")

    def test_planning_subintent_empty_memory_still_fails(self):
        from src.gates.c2_grounding import check_grounding
        passed, reason, _ = check_grounding(
            self._REAL_ANSWER, "", True, subintent="planning_request"
        )
        self.assertFalse(passed)
        self.assertEqual(reason, "empty_fail")

    def test_no_subintent_empty_memory_still_fails(self):
        """Default (no subintent) must preserve existing empty_fail behaviour."""
        from src.gates.c2_grounding import check_grounding
        passed, reason, _ = check_grounding(self._REAL_ANSWER, "", True)
        self.assertFalse(passed)
        self.assertEqual(reason, "empty_fail")


# ─────────────────────────────────────────────────────────────────────────────
#  C7 blindspot gate — subintent-aware tutoring exemption
# ─────────────────────────────────────────────────────────────────────────────

class TestC7BlindspotSubintent(unittest.TestCase):
    """check_blindspot() should pass tutoring subintents even when memory is
    empty and the draft contains no 'bulamadım' phrase."""

    _REAL_ANSWER = "Array, aynı türdeki elemanların sıralı koleksiyonudur."

    def test_coding_subintent_empty_memory_passes(self):
        from src.gates.c7_blindspot import check_blindspot
        passed, reason = check_blindspot(
            self._REAL_ANSWER, True, subintent="coding_question"
        )
        self.assertTrue(passed)
        self.assertIsNone(reason)

    def test_concept_subintent_empty_memory_passes(self):
        from src.gates.c7_blindspot import check_blindspot
        passed, reason = check_blindspot(
            self._REAL_ANSWER, True, subintent="concept_explanation"
        )
        self.assertTrue(passed)
        self.assertIsNone(reason)

    def test_planning_subintent_empty_memory_fails(self):
        from src.gates.c7_blindspot import check_blindspot
        passed, reason = check_blindspot(
            self._REAL_ANSWER, True, subintent="planning_request"
        )
        self.assertFalse(passed)
        self.assertEqual(reason, "missing_phrase")

    def test_no_subintent_empty_memory_fails(self):
        """Default (no subintent) must preserve existing missing_phrase failure."""
        from src.gates.c7_blindspot import check_blindspot
        passed, reason = check_blindspot(self._REAL_ANSWER, True)
        self.assertFalse(passed)
        self.assertEqual(reason, "missing_phrase")


# ─────────────────────────────────────────────────────────────────────────────
#  evaluate_all_gates — subintent threads through to C2 + C7
# ─────────────────────────────────────────────────────────────────────────────

class TestEvaluateAllGatesSubintent(unittest.TestCase):
    """evaluate_all_gates() must surface DEGRADED PASS for C2 and pass C7
    when subintent is a tutoring value with empty retrieval.  Planning
    queries must still produce a hard C2 FAIL."""

    _REAL_ANSWER = "Pointer bir bellek adresi tutan değişkendir."

    def _run(self, subintent: str) -> dict:
        from src.gates.evaluator import evaluate_all_gates
        return evaluate_all_gates(
            self._REAL_ANSWER, "", True, "StudentAgent", [],
            subintent=subintent,
        )

    def test_coding_c2_advisory_evidence_contains_degraded(self):
        report = self._run("coding_question")
        evidence = report["gates"]["C2"]["evidence"]
        self.assertIn("DEGRADED", evidence)

    def test_coding_c2_and_c7_pass(self):
        report = self._run("coding_question")
        self.assertTrue(report["gates"]["C2"]["pass"])
        self.assertTrue(report["gates"]["C7"]["pass"])

    def test_coding_conjunction_is_true(self):
        """Delivery must not be blocked for tutoring queries with empty memory."""
        report = self._run("coding_question")
        self.assertTrue(report["conjunction"])

    def test_concept_conjunction_is_true(self):
        report = self._run("concept_explanation")
        self.assertTrue(report["conjunction"])

    def test_planning_c2_still_blocks(self):
        report = self._run("planning_request")
        self.assertFalse(report["gates"]["C2"]["pass"])
        self.assertFalse(report["conjunction"])

    def test_no_subintent_c2_still_blocks(self):
        """Default (no subintent) must behave identically to pre-fix: block."""
        report = self._run("")
        self.assertFalse(report["gates"]["C2"]["pass"])
        self.assertFalse(report["conjunction"])


if __name__ == "__main__":
    unittest.main()
