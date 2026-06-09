"""tests/test_persona_store.py — Unit and cross-session tests for persona_store.

Covers:
  - get_or_create_persona: defaults, idempotency
  - update_persona: EMA reinforcement, value change reset, count increment
  - Cross-session: session N+1 sees session N value
  - Convergence and oscillation behaviour
  - Independent rows per user
  - stored_to_persona_profile round-trip
  - Runner integration: stored persona used for LLM prompt; fallback on error

NOTE: chromadb and ollama are stubbed because they are not installed in the
      test environment.  All disk I/O goes to a TemporaryDirectory.
"""

from __future__ import annotations

import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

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
#  Project imports  (after stubs)
# ─────────────────────────────────────────────────────────────────────────────

import src.services.api.persona_store as _store_mod
from src.services.api.persona_store import (
    get_or_create_persona,
    serialize_persona_row,
    stored_to_persona_profile,
    update_persona,
)
from src.ingestion.persona_profiler import PersonaProfile

# ─────────────────────────────────────────────────────────────────────────────
#  Base test class: wires each test to a fresh temp SQLite file
# ─────────────────────────────────────────────────────────────────────────────

class _StoreTestBase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self._orig_db_path = _store_mod._DB_PATH
        _store_mod._DB_PATH = Path(self._tmpdir.name) / "test_personas.db"

    def tearDown(self) -> None:
        _store_mod._DB_PATH = self._orig_db_path
        self._tmpdir.cleanup()

    # ── helpers ──────────────────────────────────────────────────────────────

    @staticmethod
    def _alice_profile(**overrides) -> PersonaProfile:
        defaults = dict(
            preferred_answer_style="short",
            study_behavior="last_minute",
            planning_preference="sprint_intensive",
            learning_style="practice_focused",
        )
        defaults.update(overrides)
        return PersonaProfile(**defaults)  # type: ignore[arg-type]

    @staticmethod
    def _bob_profile(**overrides) -> PersonaProfile:
        defaults = dict(
            preferred_answer_style="detailed",
            study_behavior="regular",
            planning_preference="weekly_distributed",
            learning_style="concept_focused",
        )
        defaults.update(overrides)
        return PersonaProfile(**defaults)  # type: ignore[arg-type]


# ─────────────────────────────────────────────────────────────────────────────
#  Unit tests: store logic in isolation
# ─────────────────────────────────────────────────────────────────────────────

class TestPersonaStoreUnit(_StoreTestBase):

    def test_new_user_returns_defaults(self):
        row = get_or_create_persona("new_user_001")
        self.assertEqual(row["user_hash"],           "new_user_001")
        self.assertEqual(row["answer_style"],        "detailed")
        self.assertEqual(row["study_behavior"],      "regular")
        self.assertEqual(row["planning_pref"],       "weekly_distributed")
        self.assertEqual(row["learning_style"],      "concept_focused")
        self.assertAlmostEqual(row["answer_style_conf"],  0.5)
        self.assertEqual(row["interaction_count"],   0)
        self.assertIn("last_updated", row)

    def test_get_or_create_is_idempotent(self):
        row1 = get_or_create_persona("idempotent_user")
        row2 = get_or_create_persona("idempotent_user")
        self.assertEqual(row1["answer_style"],      row2["answer_style"])
        self.assertEqual(row1["interaction_count"], row2["interaction_count"])
        self.assertEqual(row1["last_updated"],      row2["last_updated"])

    def test_update_same_value_raises_confidence(self):
        """First update from default 'detailed' → same value: conf goes 0.5 → 0.65."""
        p = self._bob_profile()   # answer_style="detailed" matches default
        row = update_persona("conf_user", p)
        # 0.7*0.5 + 0.3*1.0 = 0.65
        self.assertAlmostEqual(row["answer_style_conf"], 0.65, places=5)
        self.assertEqual(row["answer_style"], "detailed")

    def test_update_different_value_resets_confidence(self):
        """Updating with a value that differs from stored resets conf to 0.5."""
        # Pre-seed with conf=0.65
        bob = self._bob_profile()
        update_persona("reset_user", bob)                     # detailed, conf=0.65
        alice = self._alice_profile()                         # answer_style="short"
        row = update_persona("reset_user", alice)
        self.assertEqual(row["answer_style"],     "short")
        self.assertAlmostEqual(row["answer_style_conf"], 0.5, places=5)

    def test_update_increments_interaction_count(self):
        p = self._alice_profile()
        for _ in range(3):
            row = update_persona("count_user", p)
        self.assertEqual(row["interaction_count"], 3)

    def test_update_creates_row_if_absent(self):
        """update_persona on an unknown hash must create the row (interaction_count=1)."""
        p = self._alice_profile()
        row = update_persona("brand_new_hash", p)
        self.assertEqual(row["interaction_count"], 1)
        self.assertEqual(row["answer_style"],      "short")

    def test_stored_to_persona_profile_round_trips(self):
        p = self._alice_profile()
        row = update_persona("round_trip_user", p)
        pp = stored_to_persona_profile(row)
        self.assertEqual(pp.preferred_answer_style, "short")
        self.assertEqual(pp.study_behavior,         "last_minute")
        self.assertEqual(pp.planning_preference,    "sprint_intensive")
        self.assertEqual(pp.learning_style,         "practice_focused")

    def test_serialize_persona_row_returns_none_for_none(self):
        self.assertIsNone(serialize_persona_row(None))

    def test_serialize_persona_row_omits_confidence_fields(self):
        row = get_or_create_persona("serialize_user")
        out = serialize_persona_row(row)
        self.assertIsNotNone(out)
        self.assertNotIn("answer_style_conf",   out)
        self.assertNotIn("study_behavior_conf", out)
        self.assertIn("answer_style",           out)
        self.assertIn("interaction_count",      out)
        self.assertIn("last_updated",           out)


# ─────────────────────────────────────────────────────────────────────────────
#  Cross-session tests: session N+1 awareness
# ─────────────────────────────────────────────────────────────────────────────

class TestPersonaStoreCrossSession(_StoreTestBase):

    def test_session_n_plus_1_sees_session_n_value(self):
        """After session N stores 'short', session N+1 retrieves 'short' not default."""
        p = self._alice_profile()     # answer_style="short"
        update_persona("alice_hash", p)

        row = get_or_create_persona("alice_hash")
        self.assertEqual(row["answer_style"],      "short")
        self.assertEqual(row["interaction_count"], 1)

    def test_repeated_signal_builds_confidence(self):
        """Three consistent 'short' signals should raise confidence to ~0.755."""
        p = self._alice_profile()
        for _ in range(3):
            row = update_persona("build_conf_user", p)
        # Session 1 from default 'detailed' → change → conf=0.5
        # Session 2 same 'short' → 0.7*0.5 + 0.3 = 0.65
        # Session 3 same 'short' → 0.7*0.65 + 0.3 = 0.755
        self.assertAlmostEqual(row["answer_style_conf"], 0.755, places=5)

    def test_conflicting_signals_stay_at_low_confidence(self):
        """Alternating short/detailed signals never build confidence above 0.5."""
        alice = self._alice_profile()                            # short
        bob   = self._bob_profile()                              # detailed
        for p in [alice, bob, alice]:
            row = update_persona("oscillate_user", p)
        # Each swap resets conf to 0.5; after 3 alternating calls it stays 0.5
        self.assertAlmostEqual(row["answer_style_conf"], 0.5, places=5)

    def test_different_users_are_independent(self):
        """alice and bob rows must not interfere."""
        alice_p = self._alice_profile()
        bob_p   = self._bob_profile()
        for _ in range(5):
            update_persona("alice_hash_ind", alice_p)
        for _ in range(5):
            update_persona("bob_hash_ind", bob_p)

        alice_row = get_or_create_persona("alice_hash_ind")
        bob_row   = get_or_create_persona("bob_hash_ind")
        self.assertEqual(alice_row["answer_style"], "short")
        self.assertEqual(bob_row["answer_style"],   "detailed")
        self.assertEqual(alice_row["interaction_count"], 5)
        self.assertEqual(bob_row["interaction_count"],   5)

    def test_confidence_convergence_after_ten_sessions(self):
        """Ten consistent signals should raise confidence close to 1.0."""
        p = self._bob_profile()   # 'detailed' matches default → reinforces from session 1
        for _ in range(10):
            row = update_persona("converge_user", p)
        # After 10 reinforcements from conf=0.5:
        # conf_n = 1 - 0.7^n * 0.5  (geometric series limit → 1.0)
        # After 10: 1 - 0.7^10 * 0.5 ≈ 0.9714
        self.assertGreater(row["answer_style_conf"], 0.95)


# ─────────────────────────────────────────────────────────────────────────────
#  Runner integration: stored persona used for LLM prompt
# ─────────────────────────────────────────────────────────────────────────────

class TestPersonaStoreWithRunner(_StoreTestBase):
    """Verify that run_pipeline injects the STORED persona into the LLM prompt,
    not just the fresh keyword extraction from docs."""

    def _run_pipeline_capture_prompt(
        self,
        user_hash: str,
        personal_docs: list[str],
    ) -> str:
        """Run run_pipeline with mocked I/O and return the user_message string."""
        captured: list = []

        def fake_chat(model, messages):
            captured.extend(messages)
            resp = MagicMock()
            resp.message.content = "Yanıt."
            return resp

        from src.core.schemas import AgentTask, AgentRole

        with patch("src.pipeline.student_runner._get_chat_fn", return_value=fake_chat), \
             patch("src.pipeline.student_runner.VECTOR_MEM") as mock_vmem, \
             patch("src.pipeline.student_runner.build_ontology_context", return_value=""), \
             patch("src.pipeline.student_runner.run_redo_loop",
                   return_value=("Yanıt.", False)), \
             patch("src.database.chroma_manager.db_manager.query_by_namespace",
                   return_value=personal_docs):

            mock_vmem.retrieve.return_value = ("=== ACADEMIC MEMORY ===\nOrtak veri\n===", False)

            task = AgentTask(
                session_id="test-session",
                role=AgentRole.STUDENT,
                masked_input="Matematik sınavı için çalışma planı",
            )
            from src.pipeline.student_runner import run_pipeline
            run_pipeline(task, user_hash=user_hash)

        user_msgs = [m["content"] for m in captured if m["role"] == "user"]
        return user_msgs[0] if user_msgs else ""

    def test_runner_uses_stored_persona_not_fresh_extraction(self):
        """Stored profile (detailed/regular) beats fresh-extraction signal (short/last_minute)."""
        # Pre-populate store with bob-style profile (detailed + regular)
        bob_p = PersonaProfile(
            preferred_answer_style="detailed",
            study_behavior="regular",
            planning_preference="weekly_distributed",
            learning_style="concept_focused",
        )
        update_persona("stored_test_user", bob_p)

        # Docs that would push fresh extraction toward "short" + "last_minute"
        short_docs = [
            "Kısa özetleri tercih eder.",
            "Son dakikaya bırakır her şeyi.",
        ]
        prompt = self._run_pipeline_capture_prompt("stored_test_user", short_docs)

        # The stored profile should appear in the PERSONA PROFILE block.
        # "detailed" and "regular" should be present (from stored).
        self.assertIn("detailed",  prompt.lower())
        self.assertIn("regular",   prompt.lower())

    def test_runner_falls_back_to_fresh_when_store_unavailable(self):
        """If persona_store raises, run_pipeline must fall back to fresh extraction."""
        # Docs that strongly signal "short" + "last_minute"
        short_docs = [
            "Kısa özetleri sever. Brief notlar ister.",
            "Son dakika çalışma alışkanlığı var.",
        ]
        with patch(
            "src.services.api.persona_store.get_or_create_persona",
            side_effect=RuntimeError("DB unavailable"),
        ):
            prompt = self._run_pipeline_capture_prompt("fallback_user", short_docs)

        # With fallback, fresh extraction runs and "short" appears in the block.
        self.assertIn("short", prompt.lower())

    def test_runner_with_no_user_hash_skips_store(self):
        """When user_hash is None, no persona is injected and store is not called."""
        call_count = {"n": 0}
        orig = _store_mod.get_or_create_persona

        def spy(*a, **kw):
            call_count["n"] += 1
            return orig(*a, **kw)

        with patch("src.services.api.persona_store.get_or_create_persona", side_effect=spy):
            self._run_pipeline_capture_prompt(None, [])   # type: ignore[arg-type]

        self.assertEqual(call_count["n"], 0, "store must not be called when user_hash is None")


if __name__ == "__main__":
    unittest.main()
