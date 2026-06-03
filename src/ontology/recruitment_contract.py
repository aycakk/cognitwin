"""ontology/recruitment_contract.py — read-only helper for the Recruitment HR ontology.

Follows the same lazy-load + SPARQL pattern as agile_contract.py.

The graph is loaded once on first call and cached in module-level state.
The TTL file is treated as read-only.

Exported surface
----------------
load_hr_graph()                     → rdflib.Graph | None
build_recruitment_context()         → str   (plain-text block for LLM prompts)
valid_process_stages()              → dict[str, str]   code → Turkish label
valid_automation_actions()          → dict[str, bool]  code → humanApprovalRequired
out_of_scope_keywords()             → set[str]
risk_signals()                      → list[dict]        sorted by severity desc
_reset_cache_for_tests()            → None  (test hook only)
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

from src.core.exceptions import OntologyLoadError

logger = logging.getLogger(__name__)

_HR_GRAPH: Optional[object] = None
_HR_GRAPH_TRIED: bool = False

_HR_TTL_FILENAME = "hr_ontology.ttl"
_HR_NS  = "http://cognitwin.ai/hr#"
_HR_PFX = "PREFIX hr:   <http://cognitwin.ai/hr#>"
_RDF_PFX = "PREFIX rdf:  <http://www.w3.org/1999/02/22-rdf-syntax-ns#>"
_RDFS_PFX = "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>"
_XSD_PFX  = "PREFIX xsd:  <http://www.w3.org/2001/XMLSchema#>"


def _ontology_required() -> bool:
    return os.environ.get("COGNITWIN_ONTOLOGY_REQUIRED", "0") == "1"


def load_hr_graph():
    """
    Load and cache the Recruitment HR rdflib Graph.

    Returns the Graph if successfully loaded, None otherwise.
    Raises OntologyLoadError if COGNITWIN_ONTOLOGY_REQUIRED=1 and loading fails.
    """
    global _HR_GRAPH, _HR_GRAPH_TRIED
    if _HR_GRAPH_TRIED:
        return _HR_GRAPH
    _HR_GRAPH_TRIED = True

    onto_dir = Path(__file__).resolve().parents[2] / "ontologies"
    ttl_path = onto_dir / _HR_TTL_FILENAME

    try:
        from rdflib import Graph

        if not ttl_path.exists():
            msg = (
                f"[HR-ONTOLOGY] File not found: {ttl_path} — recruitment_contract "
                "helpers will return empty results. Set "
                "COGNITWIN_ONTOLOGY_REQUIRED=1 to treat this as a hard failure."
            )
            logger.warning(msg)
            if _ontology_required():
                raise OntologyLoadError(msg)
            _HR_GRAPH = None
            return None

        g = Graph()
        g.parse(str(ttl_path), format="turtle")
        logger.debug("[HR-ONTOLOGY] Loaded: %s", ttl_path)
        _HR_GRAPH = g

    except OntologyLoadError:
        raise
    except Exception as exc:
        msg = f"[HR-ONTOLOGY] Load failed: {exc}"
        logger.warning(msg)
        if _ontology_required():
            raise OntologyLoadError(msg) from exc
        _HR_GRAPH = None

    return _HR_GRAPH


def _sparql(query: str) -> list[dict]:
    g = load_hr_graph()
    if g is None:
        return []
    qres = g.query(query)
    return [{str(v): str(row[v]) for v in qres.vars} for row in qres]


def _local_name(uri: str) -> str:
    if "#" in uri:
        return uri.rsplit("#", 1)[-1]
    return uri.rsplit("/", 1)[-1]


# ─────────────────────────────────────────────────────────────────────────────
#  Public helpers
# ─────────────────────────────────────────────────────────────────────────────

def valid_process_stages() -> dict[str, str]:
    """Return {stageCode: turkishLabel} for all ProcessStage individuals."""
    rows = _sparql(f"""
        {_HR_PFX}
        {_RDF_PFX}
        {_RDFS_PFX}
        SELECT ?code ?label WHERE {{
            ?stage rdf:type hr:ProcessStage .
            ?stage hr:stageCode ?code .
            ?stage rdfs:label ?label .
            FILTER(lang(?label) = "tr")
        }}
        ORDER BY ?code
    """)
    return {r["code"]: r["label"] for r in rows if r.get("code") and r.get("label")}


def valid_automation_actions() -> dict[str, bool]:
    """Return {actionCode: humanApprovalRequired} for all AutomationAction individuals."""
    rows = _sparql(f"""
        {_HR_PFX}
        {_RDF_PFX}
        SELECT ?code ?approval WHERE {{
            ?action rdf:type hr:AutomationAction .
            ?action hr:actionCode ?code .
            OPTIONAL {{ ?action hr:humanApprovalRequired ?approval . }}
        }}
        ORDER BY ?code
    """)
    result = {}
    for r in rows:
        if not r.get("code"):
            continue
        approval_raw = r.get("approval", "false")
        result[r["code"]] = approval_raw.lower() in ("true", "1")
    return result


def out_of_scope_keywords() -> set[str]:
    """Return the set of Turkish keywords that identify out-of-scope requests."""
    rows = _sparql(f"""
        {_HR_PFX}
        {_RDF_PFX}
        SELECT ?keyword WHERE {{
            ?op rdf:type hr:OutOfScopeOperation .
            ?op hr:outOfScopeKeyword ?keyword .
        }}
    """)
    return {r["keyword"].strip().lower() for r in rows if r.get("keyword")}


def risk_signals() -> list[dict]:
    """
    Return list of risk signal dicts sorted by severity descending.

    Each dict: {code, label, severity, description, validator_check}
    """
    rows = _sparql(f"""
        {_HR_PFX}
        {_RDF_PFX}
        {_RDFS_PFX}
        SELECT ?code ?label ?severity ?desc ?check WHERE {{
            ?risk rdf:type hr:RiskSignal .
            ?risk hr:riskCode ?code .
            ?risk rdfs:label ?label .
            OPTIONAL {{ ?risk hr:riskSeverity ?severity . }}
            OPTIONAL {{ ?risk hr:riskDescription ?desc . }}
            OPTIONAL {{ ?risk hr:validatorCheckName ?check . }}
            FILTER(lang(?label) = "en")
        }}
    """)
    result = []
    for r in rows:
        if not r.get("code"):
            continue
        result.append({
            "code":            r.get("code", ""),
            "label":           r.get("label", ""),
            "severity":        int(r.get("severity", "1")),
            "description":     r.get("desc", ""),
            "validator_check": r.get("check", ""),
        })
    result.sort(key=lambda x: x["severity"], reverse=True)
    return result


def evaluation_dimensions() -> list[dict]:
    """Return list of {code, label_tr} for all EvaluationDimension individuals."""
    rows = _sparql(f"""
        {_HR_PFX}
        {_RDF_PFX}
        {_RDFS_PFX}
        SELECT ?code ?label WHERE {{
            ?dim rdf:type hr:EvaluationDimension .
            ?dim hr:dimensionCode ?code .
            ?dim rdfs:label ?label .
            FILTER(lang(?label) = "tr")
        }}
        ORDER BY ?code
    """)
    return [{"code": r["code"], "label": r["label"]} for r in rows if r.get("code")]


def decision_types() -> list[dict]:
    """Return list of {code, label_tr, requires_evidence} for DecisionType individuals."""
    rows = _sparql(f"""
        {_HR_PFX}
        {_RDF_PFX}
        {_RDFS_PFX}
        SELECT ?code ?label ?evidence WHERE {{
            ?dt rdf:type hr:DecisionType .
            ?dt hr:decisionCode ?code .
            ?dt rdfs:label ?label .
            OPTIONAL {{ ?dt hr:requiresEvidence ?evidence . }}
            FILTER(lang(?label) = "tr")
        }}
        ORDER BY ?code
    """)
    result = []
    for r in rows:
        if not r.get("code"):
            continue
        result.append({
            "code":             r["code"],
            "label":            r["label"],
            "requires_evidence": r.get("evidence", "true").lower() in ("true", "1"),
        })
    return result


# ─────────────────────────────────────────────────────────────────────────────
#  Context block builder — injected into LLM prompts where needed
# ─────────────────────────────────────────────────────────────────────────────

def build_recruitment_context() -> str:
    """
    Build a compact plain-text ontology context block for LLM prompts.

    Covers: process stages, evaluation dimensions, decision vocabulary,
    valid automation actions.  Out-of-scope operations are handled by the
    scope guard in hr_runner.py and are NOT included here to keep prompts
    short.

    Returns a string beginning with '=== İŞE ALIM ÇERÇEVESI ===' and
    ending with '=== END İŞE ALIM ÇERÇEVESI ===', or a brief unavailable
    notice if the ontology could not be loaded.
    """
    if load_hr_graph() is None:
        return "[HR-ONTOLOGY: unavailable]"

    lines = ["=== İŞE ALIM ÇERÇEVESI (Ontoloji) ==="]

    # ── Process stages ────────────────────────────────────────────────────────
    stages = valid_process_stages()
    if stages:
        lines.append("  [SÜREÇ AŞAMALARI]")
        stage_desc = _sparql(f"""
            {_HR_PFX}
            {_RDF_PFX}
            SELECT ?code ?desc WHERE {{
                ?stage rdf:type hr:ProcessStage .
                ?stage hr:stageCode ?code .
                OPTIONAL {{ ?stage hr:stageDescription ?desc . }}
            }}
        """)
        desc_map = {r["code"]: r.get("desc", "") for r in stage_desc if r.get("code")}
        for code, label in sorted(stages.items()):
            desc = desc_map.get(code, "")
            short_desc = desc[:80] if desc else ""
            lines.append(f"  • {code} → {label}: {short_desc}")

    # ── Evaluation dimensions ─────────────────────────────────────────────────
    dims = evaluation_dimensions()
    if dims:
        lines.append("  [DEĞERLENDİRME BOYUTLARI — CV kanıtı zorunlu]")
        for d in dims:
            lines.append(f"  • {d['code']}: {d['label']}")

    # ── Decision vocabulary ───────────────────────────────────────────────────
    decisions = decision_types()
    if decisions:
        lines.append("  [GEÇERLİ KARAR DEĞERLERİ]")
        for d in decisions:
            ev_note = " (CV kanıtı zorunlu)" if d["requires_evidence"] else ""
            lines.append(f"  • {d['code']} → {d['label']}{ev_note}")

    # ── Automation actions ────────────────────────────────────────────────────
    actions = valid_automation_actions()
    if actions:
        lines.append("  [İZİNLİ OTOMASYON AKSİYONLARI]")
        for code, needs_human in sorted(actions.items()):
            approval = " [İnsan onayı gerekli]" if needs_human else ""
            lines.append(f"  • {code}{approval}")

    if len(lines) == 1:
        lines.append("  (Ontoloji bireyleri bulunamadı)")

    lines.append("=== END İŞE ALIM ÇERÇEVESI ===")
    return "\n".join(lines)


def build_policy_context() -> str:
    """
    Sanitized ontology context for conversational / policy LLM prompts.

    Returns only Turkish stage labels — no internal action codes, no automation
    action names, no arrows.  This prevents Llama from echoing internal code
    identifiers (cv_analyze, outreach_draft, …) into user-facing policy answers.

    Returns "" when the ontology is unavailable so the LLM answers from
    general best-practice knowledge without any ontology grounding.
    """
    if load_hr_graph() is None:
        return ""

    stages = valid_process_stages()
    if not stages:
        return ""

    lines = ["Sürecimizde yer alan işe alım aşamaları:"]
    for label in sorted(stages.values()):
        lines.append(f"- {label}")
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
#  Test hook
# ─────────────────────────────────────────────────────────────────────────────

def _reset_cache_for_tests() -> None:
    """Clear the singleton cache. Not for production use."""
    global _HR_GRAPH, _HR_GRAPH_TRIED
    _HR_GRAPH = None
    _HR_GRAPH_TRIED = False
