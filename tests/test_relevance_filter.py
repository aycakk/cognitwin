"""tests/test_relevance_filter.py — v0.6 query relevance & context prioritization.

Covers:
  - VectorMemory.retrieve(): relevance threshold filtering
  - VectorMemory.retrieve(): live-event exclusion (where filter)
  - build_query_aware_ontology_context(): course-signal detection
  - student_runner prompt: SORU placed before VECTOR MEMORY

NOTE: chromadb and ollama are stubbed at module level — not installed in test env.
"""

from __future__ import annotations

import sys
import types
import unittest
from unittest.mock import MagicMock, call, patch

# ─────────────────────────────────────────────────────────────────────────────
#  Module-level stubs (must precede any project import)
# ─────────────────────────────────────────────────────────────────────────────

def _stub(name: str) -> types.ModuleType:
    mod = types.ModuleType(name)
    sys.modules[name] = mod
    return mod

if "chromadb" not in sys.modules:
    _ch = _stub("chromadb")
    _ch.PersistentClient = MagicMock   # type: ignore[attr-defined]
    _ch.Collection = MagicMock         # type: ignore[attr-defined]

if "ollama" not in sys.modules:
    _ol = _stub("ollama")
    _ol.chat = MagicMock()             # type: ignore[attr-defined]

# ─────────────────────────────────────────────────────────────────────────────
#  Project imports
# ─────────────────────────────────────────────────────────────────────────────

from src.pipeline.shared import (
    VectorMemory,
    build_query_aware_ontology_context,
    _LIVE_EXCLUDE_FILTER,
    VECTOR_MAX_DISTANCE,
)


# ─────────────────────────────────────────────────────────────────────────────
#  TestVectorRelevanceFilter
# ─────────────────────────────────────────────────────────────────────────────

class TestVectorRelevanceFilter(unittest.TestCase):
    """Verify that VectorMemory.retrieve() applies the distance threshold and
    excludes live-event docs from the academic namespace."""

    def _make_vm_with_pairs(self, pairs: list) -> VectorMemory:
        """Return a VectorMemory whose chroma mock returns *pairs* for any query."""
        vm = VectorMemory.__new__(VectorMemory)
        mock_chroma = MagicMock()
        mock_chroma.query_by_namespace.return_value = pairs
        vm._chroma = mock_chroma
        return vm

    # ── Threshold filtering ───────────────────────────────────────────────────

    def test_high_distance_chunk_filtered_out(self):
        """Chunk with distance > max_distance must be excluded from context."""
        doc_close = "C pointers tutorial."
        doc_far   = "OR701 exam registration deadline."
        vm = self._make_vm_with_pairs([(doc_close, 0.3), (doc_far, 1.2)])
        ctx, is_empty = vm.retrieve("teach me C pointers", max_distance=0.85)
        self.assertFalse(is_empty)
        self.assertIn(doc_close, ctx)
        self.assertNotIn(doc_far, ctx)

    def test_all_chunks_filtered_returns_empty(self):
        """If every chunk exceeds max_distance, context must be empty."""
        vm = self._make_vm_with_pairs([("OR701 garbage.", 1.5), ("COM8090 garbage.", 2.0)])
        ctx, is_empty = vm.retrieve("C pointers", max_distance=0.85)
        self.assertTrue(is_empty)
        self.assertEqual(ctx, "")

    def test_all_chunks_within_threshold_all_included(self):
        """When all chunks are close, none should be filtered."""
        vm = self._make_vm_with_pairs([("doc A", 0.4), ("doc B", 0.7), ("doc C", 0.84)])
        ctx, is_empty = vm.retrieve("query", max_distance=0.85)
        self.assertFalse(is_empty)
        self.assertIn("doc A", ctx)
        self.assertIn("doc B", ctx)
        self.assertIn("doc C", ctx)

    def test_threshold_boundary_equal_to_max_is_included(self):
        """A chunk at exactly max_distance should pass (≤ not <)."""
        vm = self._make_vm_with_pairs([("boundary doc", 0.85)])
        ctx, is_empty = vm.retrieve("query", max_distance=0.85)
        self.assertFalse(is_empty)
        self.assertIn("boundary doc", ctx)

    def test_empty_pairs_returns_empty(self):
        """Empty result list → is_empty=True."""
        vm = self._make_vm_with_pairs([])
        ctx, is_empty = vm.retrieve("any query")
        self.assertTrue(is_empty)

    def test_relevance_score_appears_in_context_header(self):
        """Context block must include a relevance percentage for each result."""
        vm = self._make_vm_with_pairs([("doc A", 0.0)])   # distance=0 → 100%
        ctx, _ = vm.retrieve("query", max_distance=1.0)
        self.assertIn("relevance=100%", ctx)

    # ── Live-event exclusion ─────────────────────────────────────────────────

    def test_academic_namespace_passes_live_exclude_filter(self):
        """retrieve() for namespace='academic' must pass _LIVE_EXCLUDE_FILTER as where."""
        vm = VectorMemory.__new__(VectorMemory)
        mock_chroma = MagicMock()
        mock_chroma.query_by_namespace.return_value = [("doc", 0.3)]
        vm._chroma = mock_chroma

        vm.retrieve("query", namespace="academic")

        call_kwargs = mock_chroma.query_by_namespace.call_args
        self.assertIsNotNone(call_kwargs)
        where_arg = call_kwargs.kwargs.get("where") or (
            call_kwargs.args[3] if len(call_kwargs.args) > 3 else None
        )
        self.assertEqual(where_arg, _LIVE_EXCLUDE_FILTER)

    def test_persona_student_namespace_no_live_filter(self):
        """retrieve() for namespace='persona_student' must NOT add the live filter."""
        vm = VectorMemory.__new__(VectorMemory)
        mock_chroma = MagicMock()
        mock_chroma.query_by_namespace.return_value = [("doc", 0.3)]
        vm._chroma = mock_chroma

        vm.retrieve("query", namespace="persona_student")

        call_kwargs = mock_chroma.query_by_namespace.call_args
        where_arg = call_kwargs.kwargs.get("where") or (
            call_kwargs.args[3] if len(call_kwargs.args) > 3 else None
        )
        self.assertIsNone(where_arg)

    def test_include_distances_flag_is_true(self):
        """retrieve() must always request distances from ChromaDB."""
        vm = VectorMemory.__new__(VectorMemory)
        mock_chroma = MagicMock()
        mock_chroma.query_by_namespace.return_value = []
        vm._chroma = mock_chroma

        vm.retrieve("query", namespace="academic")

        call_kwargs = mock_chroma.query_by_namespace.call_args
        inc_dist = call_kwargs.kwargs.get("include_distances")
        self.assertTrue(inc_dist)

    def test_live_exclude_filter_constant(self):
        """_LIVE_EXCLUDE_FILTER must use ChromaDB's $ne operator."""
        self.assertEqual(_LIVE_EXCLUDE_FILTER, {"source": {"$ne": "live"}})


# ─────────────────────────────────────────────────────────────────────────────
#  TestQueryAwareOntology
# ─────────────────────────────────────────────────────────────────────────────

class TestQueryAwareOntology(unittest.TestCase):
    """Verify build_query_aware_ontology_context() suppresses ontology for
    generic queries and activates it for course/exam-related queries."""

    # ── Generic queries → empty ───────────────────────────────────────────────

    def test_c_pointers_query_returns_empty(self):
        result = build_query_aware_ontology_context(
            "ban c dili ile pointer konusunu çalıştır"
        )
        self.assertEqual(result, "")

    def test_teach_me_c_pointers_english_returns_empty(self):
        result = build_query_aware_ontology_context("teach me C pointers")
        self.assertEqual(result, "")

    def test_recursion_question_returns_empty(self):
        result = build_query_aware_ontology_context("what is recursion in python?")
        self.assertEqual(result, "")

    def test_generic_study_tip_returns_empty(self):
        result = build_query_aware_ontology_context("nasıl çalışmalıyım")
        self.assertEqual(result, "")

    # ── Course-code queries → non-empty (patched build_ontology_context) ──────

    def _assert_triggers_ontology(self, query: str) -> None:
        with patch("src.pipeline.shared.build_ontology_context", return_value="ONTOLOGY_BLOCK") as mock_ont:
            result = build_query_aware_ontology_context(query)
        self.assertEqual(result, "ONTOLOGY_BLOCK", f"Expected full ontology for query: {query!r}")
        mock_ont.assert_called_once()

    def test_course_code_com8090_triggers_ontology(self):
        self._assert_triggers_ontology("COM8090 sınavı için plan yap")

    def test_course_code_or701_triggers_ontology(self):
        self._assert_triggers_ontology("OR701 konularını çalıştır")

    def test_course_code_dm510_triggers_ontology(self):
        self._assert_triggers_ontology("DM510 ödev teslimi ne zaman?")

    def test_exam_keyword_sinav_triggers_ontology(self):
        self._assert_triggers_ontology("final sınavı için çalışma planı")

    def test_exam_keyword_midterm_triggers_ontology(self):
        self._assert_triggers_ontology("midterm hazırlığı için ne yapmalıyım")

    def test_exam_keyword_odev_triggers_ontology(self):
        self._assert_triggers_ontology("ödev teslim tarihi ne zaman")

    def test_exam_keyword_vize_triggers_ontology(self):
        self._assert_triggers_ontology("vize sınavına nasıl çalışırım")

    def test_exam_keyword_ders_triggers_ontology(self):
        self._assert_triggers_ontology("ders programımı göster")

    def test_course_keyword_english_triggers_ontology(self):
        self._assert_triggers_ontology("when is the exam for this course")


# ─────────────────────────────────────────────────────────────────────────────
#  TestPromptQueryFirst
# ─────────────────────────────────────────────────────────────────────────────

class TestPromptQueryFirst(unittest.TestCase):
    """Verify that run_pipeline places SORU before VECTOR MEMORY in the
    user message, so the LLM anchors on the query before reading context."""

    def _run_pipeline_capture(self, query: str, docs: list[str] = None) -> str:
        """Run run_pipeline with mocked I/O; return the user_message string."""
        captured: list = []

        def fake_chat(model, messages):
            captured.extend(messages)
            resp = MagicMock()
            resp.message.content = "Yanıt."
            return resp

        from src.core.schemas import AgentTask, AgentRole

        with patch("src.pipeline.student_runner._get_chat_fn", return_value=fake_chat), \
             patch("src.pipeline.student_runner.VECTOR_MEM") as mock_vmem, \
             patch("src.pipeline.student_runner.build_query_aware_ontology_context",
                   return_value="=== ONTOLOGY CONTEXT ===\nfake ontology\n=== END ONTOLOGY CONTEXT ==="), \
             patch("src.pipeline.student_runner.run_redo_loop",
                   return_value=("Yanıt.", False)), \
             patch("src.database.chroma_manager.db_manager.query_by_namespace",
                   return_value=docs or []):

            mock_vmem.retrieve.return_value = (
                "=== VECTOR MEMORY (ChromaDB, ns='academic', k=15) ===\n"
                "[Result 1] (relevance=72%)\nfake chunk\n---\n"
                "=== END VECTOR MEMORY ===",
                False,
            )

            task = AgentTask(
                session_id="test-session",
                role=AgentRole.STUDENT,
                masked_input=query,
            )
            from src.pipeline.student_runner import run_pipeline
            run_pipeline(task, user_hash=None)

        user_msgs = [m["content"] for m in captured if m["role"] == "user"]
        return user_msgs[0] if user_msgs else ""

    def test_soru_appears_before_retrieved_content(self):
        """SORU must appear before the retrieved document content (KAYITLAR block)."""
        prompt = self._run_pipeline_capture("teach me C pointers")
        soru_pos    = prompt.find("SORU:")
        # After P2 the diagnostic '=== VECTOR MEMORY ===' header is stripped from
        # the prompt; the content section is now introduced by KAYITLAR.
        kayitlar_pos = prompt.find("KAYITLAR")
        chunk_pos    = prompt.find("fake chunk")
        self.assertGreater(soru_pos, -1, "SORU: not found in prompt")
        # At least one of KAYITLAR or the chunk itself must appear after SORU.
        content_pos = kayitlar_pos if kayitlar_pos > -1 else chunk_pos
        self.assertGreater(content_pos, -1, "Retrieved content not found in prompt")
        self.assertLess(soru_pos, content_pos,
                        "SORU: must appear before retrieved content")

    def test_soru_appears_before_ontology(self):
        prompt = self._run_pipeline_capture("teach me C pointers")
        soru_pos    = prompt.find("SORU:")
        ont_pos     = prompt.find("ONTOLOGY CONTEXT")
        self.assertLess(soru_pos, ont_pos,
                        "SORU: must appear before ONTOLOGY CONTEXT")

    def test_instruction_mentions_soru_anchor(self):
        """Prompt must contain SORU and a grounding instruction (TALİMAT)."""
        prompt = self._run_pipeline_capture("teach me C pointers")
        self.assertIn("SORU", prompt,
                      "SORU: must appear in the prompt to anchor the LLM")
        # After P6 the grounding instruction uses 'TALİMAT' and 'kayıtlardan yanıt ver'
        # instead of the old 'do not drift' phrasing — both enforce the same constraint.
        # Note: Turkish 'İ' (U+0130) lowercases to a two-codepoint sequence in Python
        # so we match the exact string the builder emits rather than lowercasing.
        self.assertTrue(
            "TALİMAT" in prompt or "TALIMAT" in prompt,
            "TALİMAT grounding block must be present in the prompt",
        )

    def test_query_text_is_first_meaningful_content(self):
        """The query text itself must appear very early in the prompt — before any chunk text."""
        query = "ban c dili ile pointer konusunu çalıştır"
        prompt = self._run_pipeline_capture(query)
        query_pos = prompt.find(query)
        chunk_pos = prompt.find("fake chunk")
        self.assertGreater(query_pos, -1, "Query not found in prompt")
        self.assertLess(query_pos, chunk_pos,
                        "Query text must appear before retrieved chunk text")


if __name__ == "__main__":
    unittest.main()
