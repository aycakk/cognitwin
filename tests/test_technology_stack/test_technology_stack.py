"""
tests/test_technology_stack/test_technology_stack.py
=====================================================
Unit tests for src/core/technology_stack.py.

All tests are pure (no I/O, no network, no filesystem, no LLM).

Test groups
-----------
  TestDefaults
      Verify the no-arg constructor produces the documented default values.

  TestFromDict
      Verify from_dict() handles complete, empty, and partial inputs and
      that unknown values are silently coerced to defaults.

  TestToDict
      Verify round-trip serialization.

  TestValidation
      Verify validate() returns correct errors for bad inputs and empty
      list for valid inputs.

  TestLabels
      Verify the label properties map keys to human-readable strings.

  TestContextBlock
      Verify to_context_block() format and content.

  TestSystemPromptRule
      Verify to_system_prompt_rule() contains the expected label strings.

  TestWorkflowAssumptionRule
      Verify to_workflow_assumption_rule() contains backend and database labels.

  TestOptionCatalogues
      Structural sanity checks on FRONTEND_OPTIONS, BACKEND_OPTIONS,
      DATABASE_OPTIONS.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.technology_stack import (  # noqa: E402
    TechnologyStack,
    FRONTEND_OPTIONS,
    BACKEND_OPTIONS,
    DATABASE_OPTIONS,
)


# ─────────────────────────────────────────────────────────────────────────────
#  1. Defaults
# ─────────────────────────────────────────────────────────────────────────────

class TestDefaults:

    def test_default_frontend(self):
        assert TechnologyStack().frontend == "html_css_js"

    def test_default_backend(self):
        assert TechnologyStack().backend == "fastapi"

    def test_default_database(self):
        assert TechnologyStack().database == "sqlite"

    def test_all_defaults_are_valid_keys(self):
        ts = TechnologyStack()
        assert ts.frontend in FRONTEND_OPTIONS
        assert ts.backend  in BACKEND_OPTIONS
        assert ts.database in DATABASE_OPTIONS


# ─────────────────────────────────────────────────────────────────────────────
#  2. from_dict
# ─────────────────────────────────────────────────────────────────────────────

class TestFromDict:

    def test_complete_dict_round_trips(self):
        data = {"frontend": "react", "backend": "flask", "database": "postgresql"}
        ts = TechnologyStack.from_dict(data)
        assert ts.frontend == "react"
        assert ts.backend  == "flask"
        assert ts.database == "postgresql"

    def test_empty_dict_returns_defaults(self):
        ts = TechnologyStack.from_dict({})
        assert ts.frontend == "html_css_js"
        assert ts.backend  == "fastapi"
        assert ts.database == "sqlite"

    def test_partial_dict_fills_missing_with_defaults(self):
        ts = TechnologyStack.from_dict({"backend": "flask"})
        assert ts.frontend == "html_css_js"  # default
        assert ts.backend  == "flask"         # provided
        assert ts.database == "sqlite"         # default

    def test_unknown_frontend_coerced_to_default(self):
        ts = TechnologyStack.from_dict({"frontend": "blazor"})
        assert ts.frontend == "html_css_js"

    def test_unknown_backend_coerced_to_default(self):
        ts = TechnologyStack.from_dict({"backend": "rails"})
        assert ts.backend == "fastapi"

    def test_unknown_database_coerced_to_default(self):
        ts = TechnologyStack.from_dict({"database": "cassandra"})
        assert ts.database == "sqlite"

    def test_all_unknown_coerced_to_defaults(self):
        ts = TechnologyStack.from_dict(
            {"frontend": "X", "backend": "Y", "database": "Z"}
        )
        assert ts.frontend == "html_css_js"
        assert ts.backend  == "fastapi"
        assert ts.database == "sqlite"

    def test_whitespace_stripped(self):
        ts = TechnologyStack.from_dict({"backend": "  flask  "})
        assert ts.backend == "flask"

    def test_case_normalised(self):
        ts = TechnologyStack.from_dict({"backend": "FASTAPI"})
        assert ts.backend == "fastapi"

    def test_none_value_coerced_to_default(self):
        ts = TechnologyStack.from_dict({"frontend": None})
        assert ts.frontend == "html_css_js"


# ─────────────────────────────────────────────────────────────────────────────
#  3. to_dict
# ─────────────────────────────────────────────────────────────────────────────

class TestToDict:

    def test_to_dict_returns_dict(self):
        assert isinstance(TechnologyStack().to_dict(), dict)

    def test_to_dict_has_three_keys(self):
        assert set(TechnologyStack().to_dict().keys()) == {"frontend", "backend", "database"}

    def test_to_dict_default_values(self):
        d = TechnologyStack().to_dict()
        assert d["frontend"] == "html_css_js"
        assert d["backend"]  == "fastapi"
        assert d["database"] == "sqlite"

    def test_round_trip_via_to_dict_and_from_dict(self):
        original = TechnologyStack(frontend="react", backend="nodejs", database="mongodb")
        restored = TechnologyStack.from_dict(original.to_dict())
        assert restored.frontend == original.frontend
        assert restored.backend  == original.backend
        assert restored.database == original.database


# ─────────────────────────────────────────────────────────────────────────────
#  4. validate
# ─────────────────────────────────────────────────────────────────────────────

class TestValidation:

    def test_valid_defaults_returns_empty_list(self):
        assert TechnologyStack().validate() == []

    def test_valid_custom_stack_returns_empty_list(self):
        ts = TechnologyStack(frontend="react", backend="flask", database="postgresql")
        assert ts.validate() == []

    def test_all_valid_options_pass(self):
        for fe in FRONTEND_OPTIONS:
            for be in BACKEND_OPTIONS:
                for db in DATABASE_OPTIONS:
                    errs = TechnologyStack(frontend=fe, backend=be, database=db).validate()
                    assert errs == [], f"Unexpected error for {fe}/{be}/{db}: {errs}"

    def test_bad_frontend_returns_one_error(self):
        ts = TechnologyStack(frontend="blazor")
        errs = ts.validate()
        assert len(errs) == 1
        assert "blazor" in errs[0]

    def test_bad_backend_returns_one_error(self):
        ts = TechnologyStack(backend="rails")
        errs = ts.validate()
        assert len(errs) == 1
        assert "rails" in errs[0]

    def test_bad_database_returns_one_error(self):
        ts = TechnologyStack(database="cassandra")
        errs = ts.validate()
        assert len(errs) == 1
        assert "cassandra" in errs[0]

    def test_all_three_bad_returns_three_errors(self):
        ts = TechnologyStack(frontend="X", backend="Y", database="Z")
        assert len(ts.validate()) == 3

    def test_error_messages_are_strings(self):
        ts = TechnologyStack(frontend="X", backend="Y", database="Z")
        for e in ts.validate():
            assert isinstance(e, str)


# ─────────────────────────────────────────────────────────────────────────────
#  5. Labels
# ─────────────────────────────────────────────────────────────────────────────

class TestLabels:

    def test_frontend_label_for_default(self):
        ts = TechnologyStack()
        assert ts.frontend_label == FRONTEND_OPTIONS["html_css_js"]

    def test_backend_label_for_default(self):
        ts = TechnologyStack()
        assert ts.backend_label == BACKEND_OPTIONS["fastapi"]

    def test_database_label_for_default(self):
        ts = TechnologyStack()
        assert ts.database_label == DATABASE_OPTIONS["sqlite"]

    def test_frontend_label_for_react(self):
        ts = TechnologyStack(frontend="react")
        assert ts.frontend_label == FRONTEND_OPTIONS["react"]

    def test_all_frontend_labels_are_nonempty(self):
        for key in FRONTEND_OPTIONS:
            assert TechnologyStack(frontend=key).frontend_label != ""

    def test_all_backend_labels_are_nonempty(self):
        for key in BACKEND_OPTIONS:
            assert TechnologyStack(backend=key).backend_label != ""

    def test_all_database_labels_are_nonempty(self):
        for key in DATABASE_OPTIONS:
            assert TechnologyStack(database=key).database_label != ""


# ─────────────────────────────────────────────────────────────────────────────
#  6. Context block
# ─────────────────────────────────────────────────────────────────────────────

class TestContextBlock:

    def test_contains_open_marker(self):
        assert "=== TECHNOLOGY STACK ===" in TechnologyStack().to_context_block()

    def test_contains_close_marker(self):
        assert "=== END TECHNOLOGY STACK ===" in TechnologyStack().to_context_block()

    def test_open_marker_before_close_marker(self):
        block = TechnologyStack().to_context_block()
        assert block.index("=== TECHNOLOGY STACK ===") < block.index("=== END TECHNOLOGY STACK ===")

    def test_contains_frontend_label(self):
        ts = TechnologyStack(frontend="react")
        assert FRONTEND_OPTIONS["react"] in ts.to_context_block()

    def test_contains_backend_label(self):
        ts = TechnologyStack(backend="flask")
        assert BACKEND_OPTIONS["flask"] in ts.to_context_block()

    def test_contains_database_label(self):
        ts = TechnologyStack(database="postgresql")
        assert DATABASE_OPTIONS["postgresql"] in ts.to_context_block()

    def test_contains_frontend_key_word(self):
        block = TechnologyStack().to_context_block()
        assert "Frontend:" in block

    def test_contains_backend_key_word(self):
        block = TechnologyStack().to_context_block()
        assert "Backend:" in block

    def test_contains_database_key_word(self):
        block = TechnologyStack().to_context_block()
        assert "Database:" in block

    def test_is_string(self):
        assert isinstance(TechnologyStack().to_context_block(), str)

    def test_default_labels_present(self):
        block = TechnologyStack().to_context_block()
        assert FRONTEND_OPTIONS["html_css_js"] in block
        assert BACKEND_OPTIONS["fastapi"] in block
        assert DATABASE_OPTIONS["sqlite"] in block

    def test_block_is_multiline(self):
        assert "\n" in TechnologyStack().to_context_block()


# ─────────────────────────────────────────────────────────────────────────────
#  7. System prompt rule
# ─────────────────────────────────────────────────────────────────────────────

class TestSystemPromptRule:

    def test_returns_string(self):
        assert isinstance(TechnologyStack().to_system_prompt_rule(), str)

    def test_contains_frontend_label(self):
        ts = TechnologyStack(frontend="vue")
        assert FRONTEND_OPTIONS["vue"] in ts.to_system_prompt_rule()

    def test_contains_backend_label(self):
        ts = TechnologyStack(backend="django")
        assert BACKEND_OPTIONS["django"] in ts.to_system_prompt_rule()

    def test_contains_database_label(self):
        ts = TechnologyStack(database="mongodb")
        assert DATABASE_OPTIONS["mongodb"] in ts.to_system_prompt_rule()

    def test_default_labels_in_rule(self):
        rule = TechnologyStack().to_system_prompt_rule()
        assert FRONTEND_OPTIONS["html_css_js"] in rule
        assert BACKEND_OPTIONS["fastapi"] in rule
        assert DATABASE_OPTIONS["sqlite"] in rule

    def test_no_raw_key_strings_in_rule_for_defaults(self):
        """Human-readable labels, not raw keys, must appear in the rule."""
        rule = TechnologyStack().to_system_prompt_rule()
        assert "html_css_js" not in rule
        assert "fastapi" not in rule   # label is "FastAPI (Python)" not "fastapi"
        assert "sqlite" not in rule    # label is "SQLite" not "sqlite"


# ─────────────────────────────────────────────────────────────────────────────
#  8. Workflow assumption rule
# ─────────────────────────────────────────────────────────────────────────────

class TestWorkflowAssumptionRule:

    def test_returns_string(self):
        assert isinstance(TechnologyStack().to_workflow_assumption_rule(), str)

    def test_contains_backend_label(self):
        ts = TechnologyStack(backend="nodejs")
        assert BACKEND_OPTIONS["nodejs"] in ts.to_workflow_assumption_rule()

    def test_contains_database_label(self):
        ts = TechnologyStack(database="mysql")
        assert DATABASE_OPTIONS["mysql"] in ts.to_workflow_assumption_rule()

    def test_default_backend_label_present(self):
        rule = TechnologyStack().to_workflow_assumption_rule()
        assert BACKEND_OPTIONS["fastapi"] in rule

    def test_default_database_label_present(self):
        rule = TechnologyStack().to_workflow_assumption_rule()
        assert DATABASE_OPTIONS["sqlite"] in rule


# ─────────────────────────────────────────────────────────────────────────────
#  9. Option catalogue sanity
# ─────────────────────────────────────────────────────────────────────────────

class TestOptionCatalogues:

    def test_frontend_options_is_dict(self):
        assert isinstance(FRONTEND_OPTIONS, dict)

    def test_backend_options_is_dict(self):
        assert isinstance(BACKEND_OPTIONS, dict)

    def test_database_options_is_dict(self):
        assert isinstance(DATABASE_OPTIONS, dict)

    def test_frontend_options_nonempty(self):
        assert len(FRONTEND_OPTIONS) > 0

    def test_backend_options_nonempty(self):
        assert len(BACKEND_OPTIONS) > 0

    def test_database_options_nonempty(self):
        assert len(DATABASE_OPTIONS) > 0

    def test_html_css_js_in_frontend(self):
        assert "html_css_js" in FRONTEND_OPTIONS

    def test_react_in_frontend(self):
        assert "react" in FRONTEND_OPTIONS

    def test_fastapi_in_backend(self):
        assert "fastapi" in BACKEND_OPTIONS

    def test_flask_in_backend(self):
        assert "flask" in BACKEND_OPTIONS

    def test_sqlite_in_database(self):
        assert "sqlite" in DATABASE_OPTIONS

    def test_postgresql_in_database(self):
        assert "postgresql" in DATABASE_OPTIONS

    def test_all_keys_are_lowercase_strings(self):
        for catalogue in (FRONTEND_OPTIONS, BACKEND_OPTIONS, DATABASE_OPTIONS):
            for key in catalogue:
                assert isinstance(key, str)
                assert key == key.lower(), f"Key {key!r} is not lowercase"

    def test_all_values_are_nonempty_strings(self):
        for catalogue in (FRONTEND_OPTIONS, BACKEND_OPTIONS, DATABASE_OPTIONS):
            for _key, val in catalogue.items():
                assert isinstance(val, str)
                assert val.strip() != ""
