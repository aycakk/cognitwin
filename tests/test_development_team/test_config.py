"""
test_config.py — Unit tests for development_team/config.py

Validates that REQUIRED_FILES has the correct structure and that any future
modification to the file lists is caught here before it reaches production.

No external I/O — imports only.
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

sys.modules.setdefault("ollama",   MagicMock())
sys.modules.setdefault("chromadb", MagicMock())

from src.agents.development_team.config import REQUIRED_FILES  # noqa: E402


class TestRequiredFilesStructure:

    def test_has_ontology_key(self):
        assert "ontology" in REQUIRED_FILES

    def test_has_other_key(self):
        assert "other" in REQUIRED_FILES

    def test_no_extra_keys(self):
        assert set(REQUIRED_FILES.keys()) == {"ontology", "other"}

    def test_ontology_list_nonempty(self):
        assert len(REQUIRED_FILES["ontology"]) > 0

    def test_other_list_nonempty(self):
        assert len(REQUIRED_FILES["other"]) > 0

    def test_all_values_are_strings(self):
        for _key, files in REQUIRED_FILES.items():
            for f in files:
                assert isinstance(f, str), f"Expected str, got {type(f)} for {f!r}"

    def test_redo_ttl_in_ontology(self):
        assert "redo_v2_4_6.ttl" in REQUIRED_FILES["ontology"]

    def test_redo_ttl_in_other(self):
        assert "redo_v2_4_6.ttl" in REQUIRED_FILES["other"]

    def test_redo_shacl_in_ontology(self):
        assert "redo_v2_shacl_shapes.ttl" in REQUIRED_FILES["ontology"]

    def test_redo_shacl_in_other(self):
        assert "redo_v2_shacl_shapes.ttl" in REQUIRED_FILES["other"]

    def test_ontology_has_more_files_than_other(self):
        # ontology mode requires more files (domain-specific TTLs + research docs)
        assert len(REQUIRED_FILES["ontology"]) > len(REQUIRED_FILES["other"])

    def test_values_are_lists_not_tuples(self):
        for _key, files in REQUIRED_FILES.items():
            assert isinstance(files, list)

    def test_no_empty_strings(self):
        for _key, files in REQUIRED_FILES.items():
            for f in files:
                assert f.strip() != "", "Empty string found in REQUIRED_FILES"
