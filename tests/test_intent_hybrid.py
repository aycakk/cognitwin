"""Unit tests for Faz 3 — hybrid intent classification.

Covers:
  • student_intent.classify_message: regex preserved when fallback disabled;
    LLM consulted only on unconfident defaults; task-mode pins intent.
  • intent_llm: enable flag, enum constraint, defensive None on failures.

No real LLM is called — the fallback is monkeypatched / the provider stubbed.
"""

import pytest

from src.services.api import student_intent
from src.services.api import intent_llm


# ─────────────────────────────────────────────────────────────────────────────
#  Backward compatibility — traced helpers and thin wrappers
# ─────────────────────────────────────────────────────────────────────────────

class TestTracedClassifiers:
    def test_intent_matched_flag_true_on_keyword(self):
        intent, matched = student_intent._classify_intent_traced("plan my week", "ask")
        assert intent == "study_plan"
        assert matched is True

    def test_intent_matched_flag_false_on_default(self):
        intent, matched = student_intent._classify_intent_traced("xyzzy random", "ask")
        assert intent == "academic_qa"
        assert matched is False

    def test_mode_button_pins_and_marks_matched(self):
        intent, matched = student_intent._classify_intent_traced("anything", "exam_prep")
        assert intent == "exam_prep"
        assert matched is True

    def test_subintent_traced_default_flag(self):
        sub, matched = student_intent._detect_subintent_traced("hmm")
        assert sub == "concept_explanation"
        assert matched is False

    def test_thin_wrappers_return_str(self):
        assert student_intent._classify_intent("plan my week", "ask") == "study_plan"
        assert student_intent._detect_subintent("nedir bu") == "concept_explanation"


# ─────────────────────────────────────────────────────────────────────────────
#  Hybrid classify_message
# ─────────────────────────────────────────────────────────────────────────────

class TestClassifyMessage:
    @pytest.mark.parametrize("msg", [
        "haftalık çalışma planı yapalım",
        "ödev teslim tarihi ne",
        "kafam karıştı",
        "OR701 sınavına nasıl çalışırım",
    ])
    def test_disabled_matches_regex(self, monkeypatch, msg):
        # With the fallback off, the hybrid path must equal the pure regex path.
        monkeypatch.delenv("STUDENT_INTENT_LLM", raising=False)
        intent, sub = student_intent.classify_message(msg, "ask")
        assert intent == student_intent._classify_intent(msg, "ask")
        assert sub == student_intent._detect_subintent(msg)

    def test_confident_match_skips_llm(self, monkeypatch):
        # Even with the flag on, a fully-matched message must not call the LLM.
        monkeypatch.setenv("STUDENT_INTENT_LLM", "1")
        called = {"n": 0}

        def _boom(_msg):
            called["n"] += 1
            return {"intent": "email_draft", "subintent": "coding_question"}

        monkeypatch.setattr(intent_llm, "classify_intent_llm", _boom)
        # "study plan" + "ne zaman" → both regex paths match.
        intent, sub = student_intent.classify_message("study plan, ne zaman çalışayım", "ask")
        assert called["n"] == 0
        assert intent == "study_plan"
        assert sub == "planning_request"

    def test_llm_fills_unconfident_default(self, monkeypatch):
        monkeypatch.setenv("STUDENT_INTENT_LLM", "1")
        monkeypatch.setattr(
            intent_llm, "classify_intent_llm",
            lambda _m: {"intent": "exam_prep", "subintent": "exam_strategy"},
        )
        # A vague message that the regex maps to academic_qa / concept_explanation.
        intent, sub = student_intent.classify_message(" kafam karıştı yardım et", "ask")
        assert intent == "exam_prep"
        assert sub == "exam_strategy"

    def test_task_mode_pins_intent_llm_only_refines_subintent(self, monkeypatch):
        monkeypatch.setenv("STUDENT_INTENT_LLM", "1")
        monkeypatch.setattr(
            intent_llm, "classify_intent_llm",
            lambda _m: {"intent": "email_draft", "subintent": "coding_question"},
        )
        # mode pins intent=exam_prep; message has no subintent rule → default.
        intent, sub = student_intent.classify_message("belirsiz", "exam_prep")
        assert intent == "exam_prep"          # pinned, NOT overridden by LLM
        assert sub == "coding_question"        # refined by LLM

    def test_llm_none_keeps_regex(self, monkeypatch):
        monkeypatch.setenv("STUDENT_INTENT_LLM", "1")
        monkeypatch.setattr(intent_llm, "classify_intent_llm", lambda _m: None)
        intent, sub = student_intent.classify_message("belirsiz mesaj", "ask")
        assert intent == "academic_qa"
        assert sub == "concept_explanation"


# ─────────────────────────────────────────────────────────────────────────────
#  intent_llm internals
# ─────────────────────────────────────────────────────────────────────────────

class _Resp:
    def __init__(self, content):
        self.message = type("M", (), {"content": content})()


class TestIntentLLM:
    def test_disabled_returns_none(self, monkeypatch):
        monkeypatch.delenv("STUDENT_INTENT_LLM", raising=False)
        assert intent_llm.classify_intent_llm("anything") is None

    def test_is_enabled_truthy_values(self, monkeypatch):
        for v in ("1", "true", "YES"):
            monkeypatch.setenv("STUDENT_INTENT_LLM", v)
            assert intent_llm.is_enabled() is True
        monkeypatch.setenv("STUDENT_INTENT_LLM", "0")
        assert intent_llm.is_enabled() is False

    def _patch_provider(self, monkeypatch, content):
        import src.core.llm_provider as prov
        monkeypatch.setattr(prov, "get_chat_fn", lambda: (lambda **kw: _Resp(content)))

    def test_valid_json_parsed(self, monkeypatch):
        monkeypatch.setenv("STUDENT_INTENT_LLM", "1")
        self._patch_provider(monkeypatch, '{"intent": "exam_prep", "subintent": "exam_strategy"}')
        assert intent_llm.classify_intent_llm("x") == {
            "intent": "exam_prep", "subintent": "exam_strategy",
        }

    def test_json_embedded_in_prose(self, monkeypatch):
        monkeypatch.setenv("STUDENT_INTENT_LLM", "1")
        self._patch_provider(monkeypatch, 'Sure: {"intent":"study_plan","subintent":"planning_request"} done')
        assert intent_llm.classify_intent_llm("x")["intent"] == "study_plan"

    def test_off_menu_label_rejected(self, monkeypatch):
        monkeypatch.setenv("STUDENT_INTENT_LLM", "1")
        self._patch_provider(monkeypatch, '{"intent": "world_domination", "subintent": "exam_strategy"}')
        assert intent_llm.classify_intent_llm("x") is None

    def test_garbage_returns_none(self, monkeypatch):
        monkeypatch.setenv("STUDENT_INTENT_LLM", "1")
        self._patch_provider(monkeypatch, "no json here at all")
        assert intent_llm.classify_intent_llm("x") is None

    def test_provider_exception_returns_none(self, monkeypatch):
        monkeypatch.setenv("STUDENT_INTENT_LLM", "1")
        import src.core.llm_provider as prov

        def _raise():
            raise RuntimeError("provider down")

        monkeypatch.setattr(prov, "get_chat_fn", _raise)
        assert intent_llm.classify_intent_llm("x") is None
