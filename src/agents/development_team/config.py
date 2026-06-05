"""
src/agents/development_team/config.py
======================================
Shared configuration for the Development Team pipeline.

This module is the single source of truth for file-gate requirements
within the development_team package.

BusinessAnalystAgent imports REQUIRED_FILES from here.

Migration note (TD-CONFIG-001)
------------------------------
DevelopmentTeamAgent (developer_agent.py) still maintains its own inline
copy of self._required_files in __init__().  That copy must be replaced
with an import from this module when the new architecture is wired into
production (Step 5).  Until then, the two definitions must stay in sync
manually.  If the file lists need to change, update BOTH:
  1. REQUIRED_FILES below (this file)
  2. self._required_files in DevelopmentTeamAgent.__init__ (developer_agent.py)

Modification policy
-------------------
Any change to the required file lists must be made here and validated by
tests/test_development_team/test_config.py before merging.
"""

REQUIRED_FILES: dict[str, list[str]] = {
    "ontology": [
        "core_v1_1_0.ttl",
        "meta_v6_1_0.ttl",
        "oqc_v2_1_0.ttl",
        "redo_v2_4_6.ttl",
        "redo_v2_shacl_shapes.ttl",
        "chapter 3 brute force and exhaustive search.txt",
        "sen4012_brute_force_research_report.html",
    ],
    "other": [
        "redo_v2_4_6.ttl",
        "redo_v2_shacl_shapes.ttl",
    ],
}
