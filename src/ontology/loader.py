"""ontology/loader.py — lazy rdflib graph loader and SPARQL helper.

Single source of truth for ontology infrastructure.
Previously defined as module-level helpers in src/services/api/pipeline.py;
moved here so that src/gates/evaluator.py can import them without
creating a circular dependency back into pipeline.py.

The graph is loaded once on first call and cached in module-level state.

Failure policy
--------------
If COGNITWIN_ONTOLOGY_REQUIRED=1 is set in the environment, a missing or
unparseable ontology file raises OntologyLoadError immediately so the gate
fails loudly rather than issuing a provisional pass.

Default (COGNITWIN_ONTOLOGY_REQUIRED unset / "0"): the old silent-None
behaviour is preserved, but the failure is now logged at WARNING (not DEBUG)
so it is visible in production logs without breaking existing deployments.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

from src.core.exceptions import OntologyLoadError  # noqa: F401 (re-exported)

logger = logging.getLogger(__name__)

# Module-level cache — loaded once per process, never shared across requests.
_ONTOLOGY_GRAPH: Optional[object] = None
_ONTOLOGY_TRIED: bool = False
_ONTOLOGY_DIR_USED: Optional[Path] = None

# Set COGNITWIN_ONTOLOGY_REQUIRED=1 to make ontology absence a hard error.
_ONTOLOGY_REQUIRED: bool = os.environ.get("COGNITWIN_ONTOLOGY_REQUIRED", "0") == "1"


def _get_ontology_graph():
    """
    Load and cache the rdflib Graph.

    Returns the Graph if successfully loaded, None otherwise.
    Raises OntologyLoadError if COGNITWIN_ONTOLOGY_REQUIRED=1 and loading fails.
    """
    global _ONTOLOGY_GRAPH, _ONTOLOGY_TRIED
    if _ONTOLOGY_TRIED and _ONTOLOGY_GRAPH is not None:
        return _ONTOLOGY_GRAPH
    if _ONTOLOGY_TRIED and _ONTOLOGY_GRAPH is None:
        print("[ONTOLOGY_RETRY] previous load unavailable, retrying ontology load")
    _ONTOLOGY_TRIED = True

    project_root = Path(__file__).resolve().parents[2]
    candidates = [
        project_root / "ontologies",
        Path.cwd() / "ontologies",
        Path(__file__).resolve().parents[1] / "ontologies",
    ]
    # Keep order but remove duplicates.
    seen: set[Path] = set()
    onto_candidates: list[Path] = []
    for cand in candidates:
        rc = cand.resolve()
        if rc not in seen:
            seen.add(rc)
            onto_candidates.append(cand)

    expected_files = ("cognitwin-upper.ttl", "student_ontology.ttl")
    missing: list[str] = []
    global _ONTOLOGY_DIR_USED

    try:
        from rdflib import Graph
        g = Graph()
        loaded = False
        loaded_files: list[str] = []

        best_dir: Optional[Path] = None
        best_count = -1
        for cand in onto_candidates:
            count = sum(1 for fname in expected_files if (cand / fname).exists())
            print(f"[ONTOLOGY_PATH_CHECK] dir={cand} present={count}/{len(expected_files)}")
            if count > best_count:
                best_count = count
                best_dir = cand

        onto_dir = best_dir or (project_root / "ontologies")
        _ONTOLOGY_DIR_USED = onto_dir
        print(f"[ONTOLOGY_LOAD_DIR] using={onto_dir}")

        for fname in expected_files:
            p = onto_dir / fname
            print(f"[ONTOLOGY_FILE] path={p} exists={p.exists()}")
            if p.exists():
                g.parse(str(p), format="turtle")
                loaded = True
                loaded_files.append(str(p))
                logger.debug("[ONTOLOGY] Loaded: %s", p)
            else:
                missing.append(fname)
                # Changed from DEBUG to WARNING — missing ontology files must
                # be visible in production logs, not silently swallowed.
                logger.warning(
                    "[ONTOLOGY] File not found: %s — C3 gate will operate in "
                    "degraded mode. Set COGNITWIN_ONTOLOGY_REQUIRED=1 to treat "
                    "this as a hard failure.",
                    p,
                )

        if not loaded:
            msg = (
                f"[ONTOLOGY] No ontology files loaded from {onto_dir}. "
                f"Expected: {list(expected_files)}. Missing: {missing}."
            )
            logger.warning(msg)
            if _ONTOLOGY_REQUIRED:
                raise OntologyLoadError(msg)
            _ONTOLOGY_GRAPH = None
            return None

        if missing and _ONTOLOGY_REQUIRED:
            raise OntologyLoadError(
                f"Required ontology files missing: {missing}"
            )

        _ONTOLOGY_GRAPH = g
        print(
            f"[ONTOLOGY_LOAD_SUCCESS] triples={len(g)} "
            f"loaded_files={len(loaded_files)} missing={missing}"
        )

    except OntologyLoadError:
        raise  # re-raise; do not swallow hard failures
    except Exception as exc:
        msg = f"[ONTOLOGY] Load failed: {exc}"
        print(f"[ONTOLOGY_LOAD_ERROR] {msg}")
        logger.warning(msg)
        if _ONTOLOGY_REQUIRED:
            raise OntologyLoadError(msg) from exc
        _ONTOLOGY_GRAPH = None

    return _ONTOLOGY_GRAPH


def _sparql(query: str) -> list[dict]:
    g = _get_ontology_graph()
    if g is None:
        return []
    qres = g.query(query)
    return [{str(v): str(row[v]) for v in qres.vars} for row in qres]


# =============================================================================
#  Personal PO graph — pm_ontology.ttl + po_ontology.ttl
# =============================================================================

_PO_GRAPH: Optional[object] = None
_PO_GRAPH_TRIED: bool = False


def _get_po_graph():
    """Load and cache the Personal PO rdflib Graph (pm_ontology + po_ontology)."""
    global _PO_GRAPH, _PO_GRAPH_TRIED
    if _PO_GRAPH_TRIED:
        return _PO_GRAPH
    _PO_GRAPH_TRIED = True

    onto_dir = Path(__file__).resolve().parents[2] / "ontologies"
    po_files = ("pm_ontology.ttl", "po_ontology.ttl")

    try:
        from rdflib import Graph
        g = Graph()
        loaded = False
        for fname in po_files:
            p = onto_dir / fname
            if p.exists():
                g.parse(str(p), format="turtle")
                loaded = True
                logger.debug("[PO-ONTOLOGY] Loaded: %s", p)
            else:
                logger.warning("[PO-ONTOLOGY] File not found: %s", p)
        _PO_GRAPH = g if loaded else None
    except Exception as exc:
        logger.warning("[PO-ONTOLOGY] Load failed: %s", exc)
        _PO_GRAPH = None

    return _PO_GRAPH


def _sparql_po(query: str) -> list[dict]:
    """Execute a SPARQL SELECT against the PO ontology graph."""
    g = _get_po_graph()
    if g is None:
        return []
    qres = g.query(query)
    return [{str(v): str(row[v]) for v in qres.vars} for row in qres]


def build_po_ontology_context() -> str:
    """
    Build a formatted ontology context block for the Personal PO LLM path.

    Queries po_ontology.ttl for:
      1. MoSCoW priority individuals
      2. Roadmap tier individuals
      3. Core PO class definitions (UserStory, Epic, AcceptanceCriteria…)

    The result is injected into the PO LLM prompt so the model reasons
    using the ontology vocabulary.
    """
    if _get_po_graph() is None:
        return "[PO-ONTOLOGY: unavailable]"

    lines = ["=== ÜRÜN SAHİBİ ONTOLOJİ BAĞLAMI ==="]

    # ── 1. MoSCoW Priorities ─────────────────────────────────────────────────
    moscow_rows = _sparql_po("""
        PREFIX po:   <http://cognitwin.org/po#>
        PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
        SELECT ?label ?comment WHERE {
            ?ind rdf:type po:MoSCoWPriority .
            ?ind po:moscowLabel ?label .
            OPTIONAL { ?ind rdfs:comment ?comment . }
        }
        ORDER BY ?label
    """)
    if moscow_rows:
        lines.append("  [MoSCoW ÖNCELİKLENDİRME]")
        for r in moscow_rows:
            lines.append(f"  • {r.get('label','?')}: {r.get('comment','')}")

    # ── 2. Roadmap Tiers ─────────────────────────────────────────────────────
    tier_rows = _sparql_po("""
        PREFIX po:   <http://cognitwin.org/po#>
        PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
        SELECT ?label ?comment WHERE {
            ?ind rdf:type po:RoadmapTier .
            ?ind po:tierLabel ?label .
            OPTIONAL { ?ind rdfs:comment ?comment . }
        }
        ORDER BY ?label
    """)
    if tier_rows:
        lines.append("  [ROADMAP KATMANLARI]")
        for r in tier_rows:
            lines.append(f"  • {r.get('label','?')}: {r.get('comment','')}")

    # ── 3. Core class definitions ─────────────────────────────────────────────
    class_rows = _sparql_po("""
        PREFIX po:   <http://cognitwin.org/po#>
        PREFIX owl:  <http://www.w3.org/2002/07/owl#>
        PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
        SELECT ?name ?comment WHERE {
            ?cls rdf:type owl:Class .
            FILTER(STRSTARTS(STR(?cls), "http://cognitwin.org/po#"))
            BIND(STRAFTER(STR(?cls), "http://cognitwin.org/po#") AS ?name)
            OPTIONAL { ?cls rdfs:comment ?comment . }
        }
        ORDER BY ?name
    """)
    if class_rows:
        lines.append("  [TEMEL PO KAVRAMLARI]")
        for r in class_rows:
            name    = r.get("name", "?")
            comment = r.get("comment", "")
            lines.append(f"  • {name}: {comment}")

    lines.append("=== END PO ONTOLOGY CONTEXT ===")
    return "\n".join(lines)


# =============================================================================
#  Scrum Master graph — separate singleton for agile.ttl + scrum_master.ttl
#
#  Kept isolated from the student-path graph so:
#    • loading one path never blocks or pollutes the other
#    • scrum_master_runner.py can import build_scrum_master_ontology_context()
#      from here without pulling in the ChromaDB singletons in shared.py
# =============================================================================

_SM_GRAPH: Optional[object] = None
_SM_GRAPH_TRIED: bool = False


def _get_scrum_master_graph():
    """
    Load and cache the Scrum Master rdflib Graph.

    Parses agile.ttl then scrum_master.ttl into a dedicated graph instance.
    Returns the Graph on success, None on failure.
    Same failure-policy contract as _get_ontology_graph().
    """
    global _SM_GRAPH, _SM_GRAPH_TRIED
    if _SM_GRAPH_TRIED:
        return _SM_GRAPH
    _SM_GRAPH_TRIED = True

    onto_dir = Path(__file__).resolve().parents[2] / "ontologies"
    sm_files = ("agile.ttl", "scrum_master.ttl")
    missing: list[str] = []

    try:
        from rdflib import Graph
        g = Graph()
        loaded = False

        for fname in sm_files:
            p = onto_dir / fname
            if p.exists():
                g.parse(str(p), format="turtle")
                loaded = True
                logger.debug("[SM-ONTOLOGY] Loaded: %s", p)
            else:
                missing.append(fname)
                logger.warning(
                    "[SM-ONTOLOGY] File not found: %s — Scrum Master ontology "
                    "context will be unavailable. Set COGNITWIN_ONTOLOGY_REQUIRED=1 "
                    "to treat this as a hard failure.",
                    p,
                )

        if not loaded:
            msg = (
                f"[SM-ONTOLOGY] No SM ontology files loaded from {onto_dir}. "
                f"Expected: {list(sm_files)}. Missing: {missing}."
            )
            logger.warning(msg)
            if _ONTOLOGY_REQUIRED:
                raise OntologyLoadError(msg)
            _SM_GRAPH = None
            return None

        if missing and _ONTOLOGY_REQUIRED:
            raise OntologyLoadError(
                f"Required SM ontology files missing: {missing}"
            )

        _SM_GRAPH = g

    except OntologyLoadError:
        raise
    except Exception as exc:
        msg = f"[SM-ONTOLOGY] Load failed: {exc}"
        logger.warning(msg)
        if _ONTOLOGY_REQUIRED:
            raise OntologyLoadError(msg) from exc
        _SM_GRAPH = None

    return _SM_GRAPH


def _sparql_sm(query: str) -> list[dict]:
    """Execute a SPARQL SELECT against the Scrum Master graph."""
    g = _get_scrum_master_graph()
    if g is None:
        return []
    qres = g.query(query)
    return [{str(v): str(row[v]) for v in qres.vars} for row in qres]


def build_scrum_master_ontology_context() -> str:
    """
    Build a formatted ontology context block for the Scrum Master LLM path.

    Runs three SPARQL queries against agile.ttl + scrum_master.ttl:
      1. SprintHealthStatus individuals — health labels, descriptions, thresholds
      2. ImpedimentCategory individuals — blocker classification vocabulary
      3. RiskSignal individuals     — severity, description, remediation hints

    The result is a plain-text block injected into the SM LLM prompt so the
    model reasons about risks using the ontology vocabulary rather than
    freeform guessing.

    Kept in loader.py (not shared.py) so scrum_master_runner.py can import it
    without triggering the ChromaDB singletons instantiated in shared.py.
    """
    if _get_scrum_master_graph() is None:
        return "[SM-ONTOLOGY: unavailable]"

    lines = ["=== SCRUM MASTER ONTOLOGY CONTEXT ==="]

    # ── 1. Sprint health levels ───────────────────────────────────────────────
    health_rows = _sparql_sm("""
        PREFIX sm: <http://cognitwin.org/scrum_master#>
        SELECT ?label ?desc ?threshold WHERE {
            ?status sm:healthLabel ?label .
            OPTIONAL { ?status sm:healthDescription ?desc . }
            OPTIONAL { ?status sm:healthThreshold    ?threshold . }
        }
        ORDER BY ?label
    """)

    if health_rows:
        lines.append("  [SPRINT HEALTH STATES]")
        for r in health_rows:
            label     = r.get("label", "?")
            desc      = r.get("desc", "")
            threshold = r.get("threshold", "")
            lines.append(f"  • {label.upper()}: {desc}")
            if threshold:
                lines.append(f"    Koşul: {threshold}")

    # ── 2. Impediment categories ──────────────────────────────────────────────
    imp_rows = _sparql_sm("""
        PREFIX rdf:  <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
        PREFIX sm:   <http://cognitwin.org/scrum_master#>
        PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
        SELECT ?label ?comment WHERE {
            ?cat rdf:type sm:ImpedimentCategory .
            OPTIONAL { ?cat rdfs:label   ?label . }
            OPTIONAL { ?cat rdfs:comment ?comment . }
        }
    """)

    if imp_rows:
        lines.append("  [ENGEL KATEGORİLERİ]")
        for r in imp_rows:
            label   = r.get("label", "?")
            comment = r.get("comment", "")
            lines.append(f"  • {label}: {comment}")

    # ── 3. Risk signals (sorted by severity desc in Python — safer than SPARQL
    #       ORDER BY on xsd:integer with some rdflib versions) ─────────────────
    risk_rows = _sparql_sm("""
        PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
        PREFIX sm:  <http://cognitwin.org/scrum_master#>
        SELECT ?label ?severity ?desc ?hint WHERE {
            ?signal rdf:type sm:RiskSignal .
            ?signal sm:riskLabel ?label .
            OPTIONAL { ?signal sm:severityLevel   ?severity . }
            OPTIONAL { ?signal sm:riskDescription ?desc . }
            OPTIONAL { ?signal sm:remediationHint ?hint . }
        }
    """)

    if risk_rows:
        # Sort highest severity first; default to 0 if missing
        risk_rows.sort(
            key=lambda r: int(r.get("severity", "0")),
            reverse=True,
        )
        _SEV = {"3": "KRİTİK", "2": "ORTA", "1": "DÜŞÜK"}
        lines.append("  [RİSK SİNYALLERİ — severity: 3=Kritik, 2=Orta, 1=Düşük]")
        for r in risk_rows:
            label    = r.get("label", "?")
            sev_raw  = r.get("severity", "?")
            sev_text = _SEV.get(sev_raw, sev_raw)
            desc     = r.get("desc", "")
            hint     = r.get("hint", "")
            lines.append(f"  • [{sev_text}] {label}: {desc}")
            if hint:
                lines.append(f"    Aksiyon: {hint}")

    if len(lines) == 1:
        lines.append("  (SM ontoloji bireyleri bulunamadı)")

    lines.append("=== END SCRUM MASTER ONTOLOGY CONTEXT ===")
    return "\n".join(lines)


# =============================================================================
#  PO Sprint graph — product_owner.ttl + agile_core.ttl
#  Used by POLLMAgent (sprint loop) before epic/story generation.
#  Separate from _PO_GRAPH (pm_ontology + po_ontology for PersonalPO path).
# =============================================================================

_PO_SPRINT_GRAPH: Optional[object] = None
_PO_SPRINT_GRAPH_TRIED: bool = False


def _get_po_sprint_graph():
    """Load and cache the PO Sprint rdflib Graph (product_owner.ttl + agile_core.ttl)."""
    global _PO_SPRINT_GRAPH, _PO_SPRINT_GRAPH_TRIED
    if _PO_SPRINT_GRAPH_TRIED:
        return _PO_SPRINT_GRAPH
    _PO_SPRINT_GRAPH_TRIED = True

    onto_dir = Path(__file__).resolve().parents[2] / "ontologies"
    po_files = ("product_owner.ttl", "agile_core.ttl")

    try:
        from rdflib import Graph
        g = Graph()
        loaded = False
        for fname in po_files:
            p = onto_dir / fname
            if p.exists():
                g.parse(str(p), format="turtle")
                loaded = True
                logger.debug("[PO-SPRINT-ONTOLOGY] Loaded: %s", p)
            else:
                logger.warning("[PO-SPRINT-ONTOLOGY] File not found: %s", p)
        _PO_SPRINT_GRAPH = g if loaded else None
    except Exception as exc:
        logger.warning("[PO-SPRINT-ONTOLOGY] Load failed: %s", exc)
        _PO_SPRINT_GRAPH = None

    return _PO_SPRINT_GRAPH


def _sparql_po_sprint(query: str) -> list[dict]:
    """Execute a SPARQL SELECT against the PO Sprint graph."""
    g = _get_po_sprint_graph()
    if g is None:
        return []
    qres = g.query(query)
    return [{str(v): str(row[v]) for v in qres.vars} for row in qres]


def build_po_sprint_context() -> str:
    """Build a formatted ontology context block for POLLMAgent (sprint loop).

    Queries product_owner.ttl + agile_core.ttl for:
      1. Priority vocabulary (Critical/High/Medium/Low + levels)
      2. RoadmapTier individuals (Now/Next/Later/Vision)
      3. Epic/Feature/Spike class descriptions
      4. AcceptanceCriteria rdfs:comment format hint

    The result is injected into decompose_goal() and generate_stories() prompts
    so epic and story generation is grounded in the PO ontology vocabulary.
    """
    if _get_po_sprint_graph() is None:
        return "[PO-SPRINT-ONTOLOGY: unavailable]"

    lines = ["=== SPRINT PLANLAMA ONTOLOJİ BAĞLAMI ==="]

    # NOTE: Correct namespaces verified from TTL files:
    #   product_owner.ttl : po:  <http://cognitwin.org/product_owner#>
    #   agile_core.ttl    : agile: <http://cognitwin.org/agile_core#>

    # ── 1. Priority vocabulary from agile_core.ttl ────────────────────────────
    priority_rows = _sparql_po_sprint("""
        PREFIX agile: <http://cognitwin.org/agile_core#>
        PREFIX rdfs:  <http://www.w3.org/2000/01/rdf-schema#>
        SELECT ?name ?level ?comment WHERE {
            ?p rdf:type agile:Priority .
            BIND(STRAFTER(STR(?p), "http://cognitwin.org/agile_core#") AS ?name)
            OPTIONAL { ?p agile:priorityLevel ?level . }
            OPTIONAL { ?p rdfs:comment ?comment . }
        }
        ORDER BY ?level
    """)
    if priority_rows:
        lines.append("  [ÖNCELİK SEVİYELERİ]")
        for r in priority_rows:
            name    = r.get("name", "?")
            level   = r.get("level", "")
            comment = r.get("comment", "")
            suffix  = f" (seviye {level})" if level else ""
            lines.append(f"  • {name}{suffix}: {comment}" if comment else f"  • {name}{suffix}")

    # ── 2. RoadmapTier individuals from product_owner.ttl ────────────────────
    tier_rows = _sparql_po_sprint("""
        PREFIX po:   <http://cognitwin.org/product_owner#>
        PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
        SELECT ?label ?comment WHERE {
            ?t rdf:type po:RoadmapTier .
            ?t po:tierLabel ?label .
            OPTIONAL { ?t rdfs:comment ?comment . }
        }
        ORDER BY ?label
    """)
    if tier_rows:
        lines.append("  [EPİK ROADMAP TİERLERİ]")
        for r in tier_rows:
            label   = r.get("label", "?")
            comment = r.get("comment", "")
            lines.append(f"  • {label}: {comment}" if comment else f"  • {label}")

    # ── 3. Epic/Feature/Spike class descriptions from product_owner.ttl ──────
    class_rows = _sparql_po_sprint("""
        PREFIX po:   <http://cognitwin.org/product_owner#>
        PREFIX owl:  <http://www.w3.org/2002/07/owl#>
        PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
        SELECT ?name ?comment WHERE {
            ?cls rdf:type owl:Class .
            FILTER(?cls IN (po:Epic, po:Feature, po:Spike))
            BIND(STRAFTER(STR(?cls), "http://cognitwin.org/product_owner#") AS ?name)
            OPTIONAL { ?cls rdfs:comment ?comment . }
        }
    """)
    if class_rows:
        lines.append("  [EPİK HİYERARŞİSİ]")
        for r in class_rows:
            name    = r.get("name", "?")
            comment = r.get("comment", "")
            lines.append(f"  • {name}: {comment}" if comment else f"  • {name}")

    # ── 4. AcceptanceCriteria format hint from agile_core.ttl ─────────────────
    ac_rows = _sparql_po_sprint("""
        PREFIX agile: <http://cognitwin.org/agile_core#>
        PREFIX rdfs:  <http://www.w3.org/2000/01/rdf-schema#>
        SELECT ?comment WHERE {
            agile:AcceptanceCriteria rdfs:comment ?comment .
        }
    """)
    if ac_rows:
        lines.append("  [KABUL KRİTERİ FORMATI]")
        for r in ac_rows:
            lines.append(f"  • {r.get('comment', '')}")

    if len(lines) == 1:
        lines.append("  (PO sprint ontoloji bireyleri bulunamadı)")

    lines.append("=== END SPRINT PLANLAMA ONTOLOJİ ===")
    return "\n".join(lines)


# =============================================================================
#  BA graph — business_analyst.ttl
#  Used by BusinessAnalystAgent before requirement classification.
# =============================================================================

_BA_GRAPH: Optional[object] = None
_BA_GRAPH_TRIED: bool = False


def _get_ba_graph():
    """Load and cache the Business Analyst rdflib Graph (business_analyst.ttl)."""
    global _BA_GRAPH, _BA_GRAPH_TRIED
    if _BA_GRAPH_TRIED:
        return _BA_GRAPH
    _BA_GRAPH_TRIED = True

    onto_dir = Path(__file__).resolve().parents[2] / "ontologies"
    p = onto_dir / "business_analyst.ttl"

    try:
        from rdflib import Graph
        g = Graph()
        if p.exists():
            g.parse(str(p), format="turtle")
            logger.debug("[BA-ONTOLOGY] Loaded: %s", p)
            _BA_GRAPH = g
        else:
            logger.warning("[BA-ONTOLOGY] File not found: %s", p)
            _BA_GRAPH = None
    except Exception as exc:
        logger.warning("[BA-ONTOLOGY] Load failed: %s", exc)
        _BA_GRAPH = None

    return _BA_GRAPH


def _sparql_ba(query: str) -> list[dict]:
    """Execute a SPARQL SELECT against the BA ontology graph."""
    g = _get_ba_graph()
    if g is None:
        return []
    qres = g.query(query)
    return [{str(v): str(row[v]) for v in qres.vars} for row in qres]


def build_ba_ontology_context() -> str:
    """Build a formatted ontology context block for BusinessAnalystAgent.

    Queries business_analyst.ttl for:
      1. Requirement type vocabulary (functional/non-functional/constraint/business_rule)
      2. Elicitation technique values
      3. Core BA class descriptions (Need, BusinessNeed, Requirement, UseCase…)

    Returns a plain-text block. Also used by DevelopmentTeamAgent.orchestrate()
    to pass ontology vocab to BA before analyze() call.
    """
    if _get_ba_graph() is None:
        return "[BA-ONTOLOGY: unavailable]"

    lines = ["=== İŞ ANALİZİ ONTOLOJİ BAĞLAMI ==="]

    # NOTE: Correct namespace verified from TTL file:
    #   business_analyst.ttl : ba: <http://cognitwin.org/business_analyst#>

    # ── 1. Requirement types ──────────────────────────────────────────────────
    req_rows = _sparql_ba("""
        PREFIX ba:   <http://cognitwin.org/business_analyst#>
        PREFIX owl:  <http://www.w3.org/2002/07/owl#>
        PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
        SELECT ?name ?comment WHERE {
            ?cls rdf:type owl:Class .
            FILTER(?cls IN (ba:FunctionalRequirement, ba:NonFunctionalRequirement,
                            ba:BusinessRule, ba:Requirement))
            BIND(STRAFTER(STR(?cls), "http://cognitwin.org/business_analyst#") AS ?name)
            OPTIONAL { ?cls rdfs:comment ?comment . }
        }
    """)
    if req_rows:
        lines.append("  [GEREKSİNİM TİPLERİ]")
        for r in req_rows:
            name    = r.get("name", "?")
            comment = r.get("comment", "")
            lines.append(f"  • {name}: {comment}" if comment else f"  • {name}")

    # ── 2. BA core concepts ───────────────────────────────────────────────────
    concept_rows = _sparql_ba("""
        PREFIX ba:   <http://cognitwin.org/business_analyst#>
        PREFIX owl:  <http://www.w3.org/2002/07/owl#>
        PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
        SELECT ?name ?comment WHERE {
            ?cls rdf:type owl:Class .
            FILTER(?cls IN (ba:Need, ba:StakeholderNeed, ba:BusinessNeed,
                            ba:UseCase, ba:ProcessModel, ba:GapAnalysis))
            BIND(STRAFTER(STR(?cls), "http://cognitwin.org/business_analyst#") AS ?name)
            OPTIONAL { ?cls rdfs:comment ?comment . }
        }
        ORDER BY ?name
    """)
    if concept_rows:
        lines.append("  [BA TEMEL KAVRAMLAR]")
        for r in concept_rows:
            name    = r.get("name", "?")
            comment = r.get("comment", "")
            lines.append(f"  • {name}: {comment}" if comment else f"  • {name}")

    if len(lines) == 1:
        lines.append("  (BA ontoloji kavramları bulunamadı)")

    lines.append("=== END İŞ ANALİZİ ONTOLOJİ ===")
    return "\n".join(lines)


def get_ba_requirement_types() -> list[str]:
    """Return the list of valid ba:requirementType values from the ontology.

    Used by BusinessAnalystAgent._classify_to_requirement_type() to validate
    and normalise the detected requirement type against the ontology vocabulary.
    Falls back to a hardcoded default list when ontology is unavailable.
    """
    rows = _sparql_ba("""
        PREFIX ba:   <http://cognitwin.org/business_analyst#>
        PREFIX owl:  <http://www.w3.org/2002/07/owl#>
        SELECT DISTINCT ?name WHERE {
            ?cls rdf:type owl:Class .
            FILTER(?cls IN (ba:FunctionalRequirement, ba:NonFunctionalRequirement,
                            ba:BusinessRule, ba:Requirement))
            BIND(STRAFTER(STR(?cls), "http://cognitwin.org/business_analyst#") AS ?name)
        }
    """)
    if rows:
        # Map OWL class names to the requirementType data property vocabulary
        _CLASS_TO_TYPE = {
            "FunctionalRequirement":    "functional",
            "NonFunctionalRequirement": "non-functional",
            "BusinessRule":             "business_rule",
            "Requirement":              "constraint",
        }
        return [_CLASS_TO_TYPE.get(r.get("name", ""), r.get("name", "")) for r in rows]
    # Fallback if ontology unavailable — matches ba:requirementType values
    return ["functional", "non-functional", "constraint", "business_rule"]


# =============================================================================
#  Architect graph — software_architect.ttl + agile_core.ttl
#  Used by ArchitectAgent before TechnicalDesign generation.
# =============================================================================

_ARCH_GRAPH: Optional[object] = None
_ARCH_GRAPH_TRIED: bool = False


def _get_arch_graph():
    """Load and cache the Architect rdflib Graph (software_architect.ttl + agile_core.ttl)."""
    global _ARCH_GRAPH, _ARCH_GRAPH_TRIED
    if _ARCH_GRAPH_TRIED:
        return _ARCH_GRAPH
    _ARCH_GRAPH_TRIED = True

    onto_dir = Path(__file__).resolve().parents[2] / "ontologies"
    arch_files = ("software_architect.ttl", "agile_core.ttl")

    try:
        from rdflib import Graph
        g = Graph()
        loaded = False
        for fname in arch_files:
            p = onto_dir / fname
            if p.exists():
                g.parse(str(p), format="turtle")
                loaded = True
                logger.debug("[ARCH-ONTOLOGY] Loaded: %s", p)
            else:
                logger.warning("[ARCH-ONTOLOGY] File not found: %s", p)
        _ARCH_GRAPH = g if loaded else None
    except Exception as exc:
        logger.warning("[ARCH-ONTOLOGY] Load failed: %s", exc)
        _ARCH_GRAPH = None

    return _ARCH_GRAPH


def _sparql_arch(query: str) -> list[dict]:
    """Execute a SPARQL SELECT against the Architect ontology graph."""
    g = _get_arch_graph()
    if g is None:
        return []
    qres = g.query(query)
    return [{str(v): str(row[v]) for v in qres.vars} for row in qres]


def build_architect_ontology_context() -> str:
    """Build a formatted ontology context block for ArchitectAgent.

    Queries software_architect.ttl for:
      1. QualityAttribute individuals (Performance/Security/Scalability/Maintainability)
      2. Component type vocabulary
      3. ADR status vocabulary (proposed/accepted/deprecated/superseded)
      4. TechnicalDesign core class descriptions

    The result replaces the regex-based developer_ontology.ttl extraction in
    ArchitectAgent._load_ontology_constraints(). Output shape is a plain-text
    block that the agent parses into its constraint list.
    """
    if _get_arch_graph() is None:
        return "[ARCH-ONTOLOGY: unavailable]"

    lines = ["=== MİMAR ONTOLOJİ BAĞLAMI ==="]

    # NOTE: Correct namespace verified from TTL file:
    #   software_architect.ttl : arch: <http://cognitwin.org/software_architect#>
    # QualityAttribute individuals use rdfs:label (not rdfs:comment).

    # ── 1. QualityAttribute individuals ──────────────────────────────────────
    qa_rows = _sparql_arch("""
        PREFIX arch: <http://cognitwin.org/software_architect#>
        PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
        SELECT ?name ?label WHERE {
            ?qa rdf:type arch:QualityAttribute .
            BIND(STRAFTER(STR(?qa), "http://cognitwin.org/software_architect#") AS ?name)
            OPTIONAL { ?qa rdfs:label ?label . }
        }
        ORDER BY ?name
    """)
    if qa_rows:
        lines.append("  [KALİTE ÖZELLİKLERİ]")
        for r in qa_rows:
            name  = r.get("name", "?")
            label = r.get("label", "")
            lines.append(f"  • {label}" if label else f"  • {name}")

    # ── 2. Core architecture class descriptions ───────────────────────────────
    class_rows = _sparql_arch("""
        PREFIX arch: <http://cognitwin.org/software_architect#>
        PREFIX owl:  <http://www.w3.org/2002/07/owl#>
        PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
        SELECT ?name ?comment WHERE {
            ?cls rdf:type owl:Class .
            FILTER(?cls IN (arch:TechnicalDesign, arch:ADR, arch:TechnicalConstraint,
                            arch:Component, arch:ApiContract, arch:IntegrationDesign))
            BIND(STRAFTER(STR(?cls), "http://cognitwin.org/software_architect#") AS ?name)
            OPTIONAL { ?cls rdfs:comment ?comment . }
        }
        ORDER BY ?name
    """)
    if class_rows:
        lines.append("  [MİMARİ KAVRAMLAR]")
        for r in class_rows:
            name    = r.get("name", "?")
            comment = r.get("comment", "")
            lines.append(f"  • {name}: {comment}" if comment else f"  • {name}")

    if len(lines) == 1:
        lines.append("  (Mimar ontoloji kavramları bulunamadı)")

    lines.append("=== END MİMAR ONTOLOJİ ===")
    return "\n".join(lines)


def get_arch_ontology_constraints(task_type: str = "other",
                                  missing_files: list[str] | None = None) -> list[str]:
    """Return a list of ontology constraint strings for ArchitectAgent.

    Replaces the regex-based _load_ontology_constraints() in ArchitectAgent.
    Queries software_architect.ttl via rdflib to extract semantic constraints.
    Output is a list[str] identical in shape to the old regex output so that
    _generate_design_sections(ontology_constraints=...) requires no change.
    """
    missing_files = missing_files or []
    constraints: list[str] = [
        "Reuse existing ontology concepts before adding new ones.",
        "Keep the MVP minimal, testable, and role-aligned.",
    ]

    # Required files (from config — same as before)
    from src.agents.development_team.config import REQUIRED_FILES
    norm = task_type if task_type in REQUIRED_FILES else "other"
    required_list = list(REQUIRED_FILES[norm])
    if required_list:
        constraints.append("Required files for this task: " + ", ".join(required_list))

    if missing_files:
        constraints.append(
            "File gate warning — missing required files: " + ", ".join(missing_files)
        )

    # QualityAttribute individuals from software_architect.ttl
    # Namespace: http://cognitwin.org/software_architect#
    qa_rows = _sparql_arch("""
        PREFIX arch: <http://cognitwin.org/software_architect#>
        PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
        SELECT ?name WHERE {
            ?qa rdf:type arch:QualityAttribute .
            BIND(STRAFTER(STR(?qa), "http://cognitwin.org/software_architect#") AS ?name)
        }
        ORDER BY ?name
    """)
    if qa_rows:
        names = [r.get("name", "") for r in qa_rows if r.get("name")]
        constraints.append("Quality attributes to consider: " + ", ".join(names))

    # Architecture class names from software_architect.ttl
    class_rows = _sparql_arch("""
        PREFIX arch: <http://cognitwin.org/software_architect#>
        PREFIX owl:  <http://www.w3.org/2002/07/owl#>
        SELECT ?name WHERE {
            ?cls rdf:type owl:Class .
            FILTER(STRSTARTS(STR(?cls), "http://cognitwin.org/software_architect#"))
            BIND(STRAFTER(STR(?cls), "http://cognitwin.org/software_architect#") AS ?name)
        }
        ORDER BY ?name
    """)
    if class_rows:
        names = [r.get("name", "") for r in class_rows if r.get("name")][:6]
        constraints.append("Available architecture ontology classes: " + ", ".join(names))

    prop_rows = _sparql_arch("""
        PREFIX arch: <http://cognitwin.org/software_architect#>
        PREFIX owl:  <http://www.w3.org/2002/07/owl#>
        SELECT ?name WHERE {
            { ?p rdf:type owl:ObjectProperty . } UNION { ?p rdf:type owl:DatatypeProperty . }
            FILTER(STRSTARTS(STR(?p), "http://cognitwin.org/software_architect#"))
            BIND(STRAFTER(STR(?p), "http://cognitwin.org/software_architect#") AS ?name)
        }
        ORDER BY ?name
    """)
    if prop_rows:
        names = [r.get("name", "") for r in prop_rows if r.get("name")][:6]
        constraints.append("Available architecture ontology properties: " + ", ".join(names))

    # Fallback message when ontology unavailable
    if _get_arch_graph() is None:
        constraints.append(
            "Architect ontology unavailable; follow existing role library constraints."
        )

    return constraints


# =============================================================================
#  Tester graph — tester.ttl
#  Used by TesterAgent before validation and REDO enrichment.
# =============================================================================

_TEST_GRAPH: Optional[object] = None
_TEST_GRAPH_TRIED: bool = False


def _get_test_graph():
    """Load and cache the Tester rdflib Graph (tester.ttl)."""
    global _TEST_GRAPH, _TEST_GRAPH_TRIED
    if _TEST_GRAPH_TRIED:
        return _TEST_GRAPH
    _TEST_GRAPH_TRIED = True

    onto_dir = Path(__file__).resolve().parents[2] / "ontologies"
    p = onto_dir / "tester.ttl"

    try:
        from rdflib import Graph
        g = Graph()
        if p.exists():
            g.parse(str(p), format="turtle")
            logger.debug("[TEST-ONTOLOGY] Loaded: %s", p)
            _TEST_GRAPH = g
        else:
            logger.warning("[TEST-ONTOLOGY] File not found: %s", p)
            _TEST_GRAPH = None
    except Exception as exc:
        logger.warning("[TEST-ONTOLOGY] Load failed: %s", exc)
        _TEST_GRAPH = None

    return _TEST_GRAPH


def _sparql_test(query: str) -> list[dict]:
    """Execute a SPARQL SELECT against the Tester ontology graph."""
    g = _get_test_graph()
    if g is None:
        return []
    qres = g.query(query)
    return [{str(v): str(row[v]) for v in qres.vars} for row in qres]


def build_tester_ontology_context() -> str:
    """Build a formatted ontology context block for TesterAgent.

    Queries tester.ttl for:
      1. TestType named individuals (UnitTest/IntegrationTest/AcceptanceTest/RegressionTest)
      2. TestCase class description (givenWhenThen BDD format)
      3. DefectReport severity vocabulary (critical/major/minor/trivial)
      4. Traceability properties (verifiesCriteria, approvesIncrement)

    The result is injected into TesterAgent REDO base_messages so LLM revisions
    use ontology-defined test vocabulary and BDD structure.
    """
    if _get_test_graph() is None:
        return "[TEST-ONTOLOGY: unavailable]"

    lines = ["=== TEST ONTOLOJİ BAĞLAMI ==="]

    # NOTE: Correct namespace verified from TTL file:
    #   tester.ttl : test: <http://cognitwin.org/tester#>
    # TestType individuals are owl:NamedIndividual with test:testType data property.

    # ── 1. TestType individuals (UnitTest/IntegrationTest/AcceptanceTest/RegressionTest) ─
    test_type_rows = _sparql_test("""
        PREFIX test: <http://cognitwin.org/tester#>
        PREFIX owl:  <http://www.w3.org/2002/07/owl#>
        PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
        SELECT ?name ?testType ?comment WHERE {
            ?t rdf:type owl:NamedIndividual .
            ?t test:testType ?testType .
            BIND(STRAFTER(STR(?t), "http://cognitwin.org/tester#") AS ?name)
            OPTIONAL { ?t rdfs:comment ?comment . }
        }
        ORDER BY ?name
    """)
    if test_type_rows:
        lines.append("  [TEST TİPLERİ]")
        for r in test_type_rows:
            name     = r.get("name", "?")
            testType = r.get("testType", "")
            comment  = r.get("comment", "")
            lines.append(f"  • {name} ({testType}): {comment}" if comment else f"  • {name} ({testType})")

    # ── 2. givenWhenThen data property description ────────────────────────────
    bdd_rows = _sparql_test("""
        PREFIX test: <http://cognitwin.org/tester#>
        PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
        SELECT ?comment WHERE {
            test:givenWhenThen rdfs:comment ?comment .
        }
    """)
    if bdd_rows:
        lines.append("  [BDD TEST SENARYOSU FORMATI]")
        for r in bdd_rows:
            lines.append(f"  • {r.get('comment', '')}")

    # ── 3. Tester core classes ────────────────────────────────────────────────
    class_rows = _sparql_test("""
        PREFIX test: <http://cognitwin.org/tester#>
        PREFIX owl:  <http://www.w3.org/2002/07/owl#>
        PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
        SELECT ?name ?comment WHERE {
            ?cls rdf:type owl:Class .
            FILTER(STRSTARTS(STR(?cls), "http://cognitwin.org/tester#"))
            BIND(STRAFTER(STR(?cls), "http://cognitwin.org/tester#") AS ?name)
            OPTIONAL { ?cls rdfs:comment ?comment . }
        }
        ORDER BY ?name
    """)
    if class_rows:
        lines.append("  [TEST KAVRAMLARI]")
        for r in class_rows:
            name    = r.get("name", "?")
            comment = r.get("comment", "")
            lines.append(f"  • {name}: {comment}" if comment else f"  • {name}")

    if len(lines) == 1:
        lines.append("  (Test ontoloji bireyleri bulunamadı)")

    lines.append("=== END TEST ONTOLOJİ ===")
    return "\n".join(lines)
