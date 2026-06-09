"""tests/test_persona_profiler.py — Persona Profile extraction and steering tests.

Tests cover:
  - PersonaProfiler: keyword extraction for all 4 dimensions
  - Default values when no signals are present
  - extract_persona_profile returns None for empty input
  - to_full_block renders both profile and instructions
  - Integration: Alice (short/last_minute/sprint/practice) and Bob
    (detailed/regular/weekly/concept) produce measurably different
    PERSONA PROFILE blocks injected into run_pipeline prompts.

NOTE: chromadb and ollama are stubbed via sys.modules (same pattern as
      test_student_persona_mvp.py).
"""

from __future__ import annotations

import sys
import types
import unittest
from unittest.mock import MagicMock, patch


# ─────────────────────────────────────────────────────────────────────────────
#  Module-level stubs — must come BEFORE any project imports
# ─────────────────────────────────────────────────────────────────────────────

def _stub(name: str) -> types.ModuleType:
    mod = types.ModuleType(name)
    sys.modules[name] = mod
    return mod

if "chromadb" not in sys.modules:
    _ch = _stub("chromadb")
    _ch.PersistentClient = MagicMock  # type: ignore[attr-defined]
    _ch.Collection = MagicMock        # type: ignore[attr-defined]

if "ollama" not in sys.modules:
    _ol = _stub("ollama")
    _ol.chat = MagicMock()            # type: ignore[attr-defined]


# ─────────────────────────────────────────────────────────────────────────────
#  Unit tests: extract_persona_profile
# ─────────────────────────────────────────────────────────────────────────────

from src.ingestion.persona_profiler import extract_persona_profile, PersonaProfile


class TestExtractPersonaProfile(unittest.TestCase):

    # ── empty / None input ──────────────────────────────────────────────────

    def test_empty_list_returns_none(self):
        self.assertIsNone(extract_persona_profile([]))

    def test_whitespace_only_still_returns_profile(self):
        # Single whitespace snippet is technically non-empty; defaults apply.
        p = extract_persona_profile(["   "])
        self.assertIsNotNone(p)
        self.assertIsInstance(p, PersonaProfile)

    # ── preferred_answer_style ──────────────────────────────────────────────

    def test_short_keyword_triggers_short(self):
        p = extract_persona_profile(["Kısa özetleri tercih eder."])
        self.assertEqual(p.preferred_answer_style, "short")  # type: ignore[union-attr]

    def test_detailed_keyword_triggers_detailed(self):
        p = extract_persona_profile(["Detaylı açıklamalar ister."])
        self.assertEqual(p.preferred_answer_style, "detailed")  # type: ignore[union-attr]

    def test_no_style_signal_defaults_to_short(self):
        p = extract_persona_profile(["Bu öğrenci çalışır."])
        self.assertEqual(p.preferred_answer_style, "short")  # type: ignore[union-attr]

    def test_detailed_beats_short_when_both_present(self):
        # Three detailed signals vs one short signal → detailed wins
        p = extract_persona_profile([
            "Detaylı, kapsamlı ve derinlemesine açıklamalar ister. Kısaca geçilmez."
        ])
        self.assertEqual(p.preferred_answer_style, "detailed")  # type: ignore[union-attr]

    # ── study_behavior ───────────────────────────────────────────────────────

    def test_son_dakika_triggers_last_minute(self):
        p = extract_persona_profile(["Son dakika çalışma alışkanlığı var."])
        self.assertEqual(p.study_behavior, "last_minute")  # type: ignore[union-attr]

    def test_son_dakikaci_triggers_last_minute(self):
        p = extract_persona_profile(["Son dakikacı öğrenci profili."])
        self.assertEqual(p.study_behavior, "last_minute")  # type: ignore[union-attr]

    def test_duzenli_triggers_regular(self):
        p = extract_persona_profile(["Düzenli haftalık çalışma yapar."])
        self.assertEqual(p.study_behavior, "regular")  # type: ignore[union-attr]

    def test_her_hafta_triggers_regular(self):
        p = extract_persona_profile(["Her hafta ders çalışır."])
        self.assertEqual(p.study_behavior, "regular")  # type: ignore[union-attr]

    def test_no_behavior_signal_defaults_to_last_minute(self):
        p = extract_persona_profile(["Öğrenci motive."])
        self.assertEqual(p.study_behavior, "last_minute")  # type: ignore[union-attr]

    # ── planning_preference ─────────────────────────────────────────────────

    def test_yogun_triggers_sprint_intensive(self):
        p = extract_persona_profile(["Yoğun çalışma yapar; 2 gün yeterliymiş gibi davranır."])
        self.assertEqual(p.planning_preference, "sprint_intensive")  # type: ignore[union-attr]

    def test_haftalik_plan_triggers_weekly_distributed(self):
        p = extract_persona_profile(["Haftalık plan yapar; her hafta program takip eder."])
        self.assertEqual(p.planning_preference, "weekly_distributed")  # type: ignore[union-attr]

    def test_her_hafta_contributes_to_weekly(self):
        p = extract_persona_profile(["Her hafta düzenli ders çalışır."])
        self.assertEqual(p.planning_preference, "weekly_distributed")  # type: ignore[union-attr]

    def test_haftalik_program_triggers_weekly(self):
        p = extract_persona_profile(["Düzenli haftalık çalışma programı vardır."])
        self.assertEqual(p.planning_preference, "weekly_distributed")  # type: ignore[union-attr]

    def test_no_planning_signal_defaults_to_sprint(self):
        p = extract_persona_profile(["Öğrenci çalışır."])
        self.assertEqual(p.planning_preference, "sprint_intensive")  # type: ignore[union-attr]

    # ── learning_style ───────────────────────────────────────────────────────

    def test_pratik_triggers_practice_focused(self):
        p = extract_persona_profile(["Pratik soru çözmeyi sever."])
        self.assertEqual(p.learning_style, "practice_focused")  # type: ignore[union-attr]

    def test_kavram_triggers_concept_focused(self):
        p = extract_persona_profile(["Kavramsal öğrenmeyi tercih eder."])
        self.assertEqual(p.learning_style, "concept_focused")  # type: ignore[union-attr]

    def test_teori_triggers_concept_focused(self):
        p = extract_persona_profile(["Teori ve prensiplere odaklanır."])
        self.assertEqual(p.learning_style, "concept_focused")  # type: ignore[union-attr]

    def test_no_learning_signal_defaults_to_practice(self):
        p = extract_persona_profile(["Öğrenci çalışır."])
        self.assertEqual(p.learning_style, "practice_focused")  # type: ignore[union-attr]

    # ── multi-snippet aggregation ────────────────────────────────────────────

    def test_multiple_snippets_are_combined(self):
        """Signals from different snippets are aggregated, not evaluated separately."""
        p = extract_persona_profile([
            "Kısa notlar tercih eder.",          # short
            "Son dakikacı profil.",              # last_minute
            "Yoğun tempo ile çalışır.",          # sprint
            "Pratik soru çözmeyi sever.",        # practice
        ])
        assert p is not None
        self.assertEqual(p.preferred_answer_style, "short")
        self.assertEqual(p.study_behavior, "last_minute")
        self.assertEqual(p.planning_preference, "sprint_intensive")
        self.assertEqual(p.learning_style, "practice_focused")


# ─────────────────────────────────────────────────────────────────────────────
#  Unit tests: PersonaProfile prompt rendering
# ─────────────────────────────────────────────────────────────────────────────

class TestPersonaProfileRendering(unittest.TestCase):

    def _alice_profile(self) -> PersonaProfile:
        return PersonaProfile(
            preferred_answer_style="short",
            study_behavior="last_minute",
            planning_preference="sprint_intensive",
            learning_style="practice_focused",
        )

    def _bob_profile(self) -> PersonaProfile:
        return PersonaProfile(
            preferred_answer_style="detailed",
            study_behavior="regular",
            planning_preference="weekly_distributed",
            learning_style="concept_focused",
        )

    def test_profile_block_contains_all_dimensions(self):
        block = self._alice_profile().to_profile_block()
        self.assertIn("PERSONA PROFILE", block)
        self.assertIn("preferred_answer_style", block)
        self.assertIn("study_behavior", block)
        self.assertIn("planning_preference", block)
        self.assertIn("learning_style", block)

    def test_alice_profile_block_values(self):
        block = self._alice_profile().to_profile_block()
        self.assertIn("short", block)
        self.assertIn("last_minute", block)
        self.assertIn("sprint_intensive", block)
        self.assertIn("practice_focused", block)

    def test_bob_profile_block_values(self):
        block = self._bob_profile().to_profile_block()
        self.assertIn("detailed", block)
        self.assertIn("regular", block)
        self.assertIn("weekly_distributed", block)
        self.assertIn("concept_focused", block)

    def test_instruction_block_alice_emphasizes_urgency(self):
        block = self._alice_profile().to_instruction_block()
        # Should mention urgency / limited time
        lower = block.lower()
        self.assertTrue(
            "limited time" in lower or "urgent" in lower or "high-yield" in lower
            or "concentrated" in lower or "1–3 day" in lower or "sprint" in lower,
            f"Alice instruction should mention urgency. Got: {block}"
        )

    def test_instruction_block_bob_emphasizes_distribution(self):
        block = self._bob_profile().to_instruction_block()
        lower = block.lower()
        self.assertTrue(
            "weekly" in lower or "week" in lower or "distribute" in lower
            or "2–4 weeks" in lower or "spread" in lower,
            f"Bob instruction should mention weekly distribution. Got: {block}"
        )

    def test_instruction_block_alice_emphasizes_practice(self):
        block = self._alice_profile().to_instruction_block()
        lower = block.lower()
        self.assertTrue(
            "practice" in lower or "problem" in lower or "example" in lower,
            f"Alice instruction should emphasize practice. Got: {block}"
        )

    def test_instruction_block_bob_emphasizes_concepts(self):
        block = self._bob_profile().to_instruction_block()
        lower = block.lower()
        self.assertTrue(
            "concept" in lower or "theor" in lower or "foundation" in lower,
            f"Bob instruction should emphasize concepts. Got: {block}"
        )

    def test_full_block_contains_both_profile_and_instruction(self):
        full = self._alice_profile().to_full_block()
        self.assertIn("PERSONA PROFILE", full)
        self.assertIn("PROFILE INSTRUCTION", full)

    def test_alice_and_bob_full_blocks_are_different(self):
        self.assertNotEqual(
            self._alice_profile().to_full_block(),
            self._bob_profile().to_full_block(),
        )


# ─────────────────────────────────────────────────────────────────────────────
#  Integration tests: run_pipeline injects different PERSONA PROFILE blocks
#  for Alice and Bob
# ─────────────────────────────────────────────────────────────────────────────

class TestPersonaProfileIntegration(unittest.TestCase):
    """Verify that run_pipeline injects measurably different PERSONA PROFILE
    content for two students with different behavioral footprints."""

    # Alice: short-note, last-minute, sprint, practice-heavy student
    ALICE_DOCS = [
        "Kısa notları tercih eder; uzun açıklamalar dikkatini dağıtır.",
        "Son dakikacı profil — tüm ödevler son gün teslim edildi.",
        "Yoğun çalışma temposu tercih eder; pratik soru çözmeye odaklanır.",
    ]

    # Bob: detailed, regular, weekly-plan, concept-heavy student
    BOB_DOCS = [
        "Detaylı ve kapsamlı açıklamalar ister; kavramsal öğrenmeyi tercih eder.",
        "Her hafta düzenli ders çalışır; haftalık program yapar.",
        "Teori ve prensiplere dayalı, dağıtılmış çalışma tarzı vardır.",
    ]

    def _run_and_capture(self, docs: list[str]) -> str:
        """Execute run_pipeline with mock I/O; return the user_message content."""
        from src.ingestion.footprint_embedder import make_user_hash
        from src.core.schemas import AgentTask, AgentRole

        captured: list = []

        def fake_chat(model, messages):
            captured.extend(messages)
            r = MagicMock()
            r.message.content = "Test yanıtı."
            return r

        with patch("src.pipeline.student_runner._get_chat_fn", return_value=fake_chat), \
             patch("src.pipeline.student_runner.VECTOR_MEM") as mock_vmem, \
             patch("src.pipeline.student_runner.build_ontology_context", return_value=""), \
             patch("src.pipeline.student_runner.run_redo_loop",
                   return_value=("Test yanıtı.", False)), \
             patch("src.database.chroma_manager.db_manager.query_by_namespace",
                   return_value=docs):

            mock_vmem.retrieve.return_value = (
                "=== ACADEMIC MEMORY ===\nOrtak akademik veri\n===", False
            )
            task = AgentTask(
                session_id="test-session",
                role=AgentRole.STUDENT,
                masked_input="OS sınavı için çalışma planı oluştur",
            )
            from src.pipeline.student_runner import run_pipeline
            run_pipeline(task, user_hash=make_user_hash("test_user"))

        user_msgs = [m["content"] for m in captured if m["role"] == "user"]
        return user_msgs[0] if user_msgs else ""

    # ── Alice profile assertions ─────────────────────────────────────────────

    def test_alice_prompt_contains_persona_profile_header(self):
        prompt = self._run_and_capture(self.ALICE_DOCS)
        self.assertIn("PERSONA PROFILE", prompt)

    def test_alice_prompt_shows_short_answer_style(self):
        prompt = self._run_and_capture(self.ALICE_DOCS)
        self.assertIn("short", prompt)

    def test_alice_prompt_shows_last_minute_behavior(self):
        prompt = self._run_and_capture(self.ALICE_DOCS)
        self.assertIn("last_minute", prompt)

    def test_alice_prompt_shows_sprint_intensive_planning(self):
        prompt = self._run_and_capture(self.ALICE_DOCS)
        self.assertIn("sprint_intensive", prompt)

    def test_alice_prompt_shows_practice_focused_learning(self):
        prompt = self._run_and_capture(self.ALICE_DOCS)
        self.assertIn("practice_focused", prompt)

    def test_alice_instruction_mentions_urgency(self):
        prompt = self._run_and_capture(self.ALICE_DOCS)
        lower = prompt.lower()
        self.assertTrue(
            "high-yield" in lower or "limited time" in lower
            or "concentrated" in lower or "1–3 day" in lower,
            "Alice prompt should contain urgency instruction",
        )

    # ── Bob profile assertions ───────────────────────────────────────────────

    def test_bob_prompt_contains_persona_profile_header(self):
        prompt = self._run_and_capture(self.BOB_DOCS)
        self.assertIn("PERSONA PROFILE", prompt)

    def test_bob_prompt_shows_detailed_answer_style(self):
        prompt = self._run_and_capture(self.BOB_DOCS)
        self.assertIn("detailed", prompt)

    def test_bob_prompt_shows_regular_behavior(self):
        prompt = self._run_and_capture(self.BOB_DOCS)
        self.assertIn("regular", prompt)

    def test_bob_prompt_shows_weekly_distributed_planning(self):
        prompt = self._run_and_capture(self.BOB_DOCS)
        self.assertIn("weekly_distributed", prompt)

    def test_bob_prompt_shows_concept_focused_learning(self):
        prompt = self._run_and_capture(self.BOB_DOCS)
        self.assertIn("concept_focused", prompt)

    def test_bob_instruction_mentions_weekly_distribution(self):
        prompt = self._run_and_capture(self.BOB_DOCS)
        lower = prompt.lower()
        self.assertTrue(
            "weekly" in lower or "week" in lower or "spread" in lower
            or "distribute" in lower or "2–4 week" in lower,
            "Bob prompt should contain weekly distribution instruction",
        )

    # ── Structural differentiation between Alice and Bob ────────────────────

    def test_alice_and_bob_prompts_are_different(self):
        alice_prompt = self._run_and_capture(self.ALICE_DOCS)
        bob_prompt   = self._run_and_capture(self.BOB_DOCS)
        self.assertNotEqual(alice_prompt, bob_prompt)

    def test_profile_values_are_opposite_for_alice_and_bob(self):
        """The four profile dimensions must differ between Alice and Bob."""
        alice_prompt = self._run_and_capture(self.ALICE_DOCS)
        bob_prompt   = self._run_and_capture(self.BOB_DOCS)

        # Alice has short; Bob has detailed
        self.assertIn("short",    alice_prompt)
        self.assertIn("detailed", bob_prompt)
        self.assertNotIn("detailed", alice_prompt)
        self.assertNotIn("short",    bob_prompt)

        # Alice has last_minute; Bob has regular
        self.assertIn("last_minute", alice_prompt)
        self.assertIn("regular",     bob_prompt)

        # Alice has sprint_intensive; Bob has weekly_distributed
        self.assertIn("sprint_intensive",   alice_prompt)
        self.assertIn("weekly_distributed", bob_prompt)

        # Alice has practice_focused; Bob has concept_focused
        self.assertIn("practice_focused", alice_prompt)
        self.assertIn("concept_focused",  bob_prompt)

    def test_no_user_hash_omits_persona_profile(self):
        """When user_hash is None, PERSONA PROFILE must not appear."""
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

            mock_vmem.retrieve.return_value = (
                "=== ACADEMIC ===\nVeri\n===", False
            )
            task = AgentTask(
                session_id="s", role=AgentRole.STUDENT,
                masked_input="Soru",
            )
            from src.pipeline.student_runner import run_pipeline
            run_pipeline(task, user_hash=None)

        user_msgs = [m["content"] for m in captured if m["role"] == "user"]
        self.assertTrue(user_msgs)
        self.assertNotIn("PERSONA PROFILE", user_msgs[0])
        self.assertNotIn("PROFILE INSTRUCTION", user_msgs[0])


if __name__ == "__main__":
    unittest.main()
