"""services/api/personal_po_routes.py — Personal Product Owner Agent API.

Endpoints:
    GET  /api/po/agent/status   -> subsystem availability for header chips
    POST /api/po/agent/chat     -> structured PO agent response with memory,
                                   gates, persona, and product output
    POST /api/po/agent/note     -> persist a PO note to ChromaDB

IMPORTANT: This router is COMPLETELY INDEPENDENT from the Agile PO routes
(product_backlog_routes.py, project_routes.py). It does NOT interact with
SprintStateStore or the Agile sprint workflow.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

personal_po_router = APIRouter()

# ─────────────────────────────────────────────────────────────────────────────
#  Gate labels (PO-specific subset)
# ─────────────────────────────────────────────────────────────────────────────

_GATE_LABELS: dict[str, str] = {
    "C2": "Memory grounding",
    "C4": "Hallucination check",
    "C5": "Role compliance",
    "C7": "Blindspot disclosure",
    "A1": "Stability",
}

_GATE_FAIL_GUIDANCE: dict[str, tuple[str, str]] = {
    "C2": ("Answer is not grounded in your product memory.",
           "Add relevant notes or rephrase your question."),
    "C4": ("Possible hallucination markers detected.",
           "Cross-check the answer with your own records."),
    "C5": ("Role boundary violation in the answer.",
           "Ask only about your own product context."),
    "C7": ("Empty memory but missing blindspot disclosure.",
           "Treat the answer as unverified."),
    "A1": ("REDO loop did not close cleanly.",
           "Retry the question."),
}

# ─────────────────────────────────────────────────────────────────────────────
#  Intent classification
# ─────────────────────────────────────────────────────────────────────────────

# UI mode → intent mapping
_MODE_TO_INTENT: dict[str, str] = {
    "roadmap":       "roadmap_planning",
    "story":         "story_refinement",
    "decision":      "decision_log",
    "stakeholder":   "stakeholder_comms",
    "backlog":       "backlog_grooming",
    "ask":           "product_qa",
}

# Keyword regex per intent (Turkish + English)
_INTENT_KEYWORDS: dict[str, re.Pattern] = {
    "roadmap_planning":  re.compile(r"roadmap|yol haritas|milestone|hedef|quarter|çeyrek|vizyon|vision", re.I),
    "story_refinement":  re.compile(r"user story|kullanıcı hikaye|hikaye|story|kabul kriter|acceptance criteria|ac\b", re.I),
    "decision_log":      re.compile(r"karar|decision|tradeoff|trade.off|seçim|tercih|neden seçtik", re.I),
    "stakeholder_comms": re.compile(r"stakeholder|paydaş|mail|e.posta|toplantı notu|meeting note|brief", re.I),
    "backlog_grooming":  re.compile(r"öncelik|prioritize|groom|backlog|sıralama|sprint seç|refinement", re.I),
}

# Subintent keywords
_SUBINTENT_KEYWORDS: list[tuple[str, re.Pattern]] = [
    ("stakeholder_email",    re.compile(r"mail yaz|e.posta yaz|write.*email|draft.*email|paydaşa yaz", re.I)),
    ("roadmap_detail",       re.compile(r"roadmap detay|milestone detay|ne zaman|when is|tarih", re.I)),
    ("story_splitting",      re.compile(r"böl|split|küçült|smaller|parçala", re.I)),
    ("criteria_definition",  re.compile(r"kabul kriteri|acceptance criteria|ac tanımla|define ac", re.I)),
    ("risk_analysis",        re.compile(r"risk|tehdit|threat|engel|blocker|sorun", re.I)),
    ("summary",              re.compile(r"özetle|summarize|özet|genel bakış|overview", re.I)),
]


def _classify_intent(message: str, mode: str = "ask") -> str:
    """Map UI mode / message keywords → canonical intent."""
    # 1. UI mode takes priority if it's a known mode
    if mode in _MODE_TO_INTENT and mode != "ask":
        return _MODE_TO_INTENT[mode]
    # 2. Keyword scan on message
    for intent, rx in _INTENT_KEYWORDS.items():
        if rx.search(message):
            return intent
    return "product_qa"


def _detect_subintent(message: str) -> str:
    """Detect subintent from message text."""
    for subintent, rx in _SUBINTENT_KEYWORDS:
        if rx.search(message):
            return subintent
    return "general"


# ─────────────────────────────────────────────────────────────────────────────
#  Request / response models
# ─────────────────────────────────────────────────────────────────────────────

class POChatRequest(BaseModel):
    message:    str           = Field(..., min_length=1)
    mode:       str           = Field(default="ask")
    user_id:    Optional[str] = None
    project_id: Optional[str] = None   # slugified project key, e.g. "focusflow"


class PONoteRequest(BaseModel):
    title:          str           = Field(..., min_length=1, max_length=200)
    body:           str           = Field(..., min_length=1)
    footprint_type: str           = Field(default="product_notes")
    project_id:     Optional[str] = None   # which project this note belongs to
    project_name:   Optional[str] = None   # human-readable project label
    category:       Optional[str] = None   # artifact category: roadmap|story|decision|stakeholder|backlog


class POArtifactRequest(BaseModel):
    title:      str           = Field(..., min_length=1, max_length=200)
    content:    str           = Field(..., min_length=1)
    category:   str           = Field(...)   # roadmap|story|decision|stakeholder|backlog
    project_id: Optional[str] = None
    user_id:    Optional[str] = None


class POProjectRequest(BaseModel):
    id:   str = Field(..., min_length=1, max_length=60)   # slug, e.g. "focusflow"
    name: str = Field(..., min_length=1, max_length=100)  # display name


# ─────────────────────────────────────────────────────────────────────────────
#  Subsystem probes
# ─────────────────────────────────────────────────────────────────────────────

def _chroma_po_status() -> dict[str, Any]:
    """Check ChromaDB availability for persona_product_owner namespace."""
    try:
        from src.database.chroma_manager import db_manager
        # Try to query the PO namespace
        try:
            results = db_manager.query_by_namespace(
                question="status check",
                namespace="persona_product_owner",
                n_results=1,
            )
            doc_count = len(results)
        except Exception:
            doc_count = None
        return {"available": True, "namespace": "persona_product_owner", "doc_count": doc_count}
    except Exception as exc:
        return {"available": False, "namespace": "persona_product_owner", "doc_count": None}


def _ollama_status() -> dict[str, Any]:
    try:
        import ollama
        ollama.list()
        return {"available": True}
    except Exception:
        return {"available": False}


def _gates_po_status() -> dict[str, Any]:
    try:
        from src.governance.policy import GATE_POLICY
        active = list(GATE_POLICY.get("PersonalProductOwnerAgent", []))
        return {"available": True, "active_gates": active}
    except Exception:
        return {"available": False, "active_gates": []}


# ─────────────────────────────────────────────────────────────────────────────
#  Helpers — format pipeline output for UI
# ─────────────────────────────────────────────────────────────────────────────

def _user_hash(user_id: Optional[str]) -> Optional[str]:
    if not user_id:
        return None
    return hashlib.sha256(user_id.encode()).hexdigest()[:16]


def _structure_gates(gate_report: dict) -> list[dict[str, Any]]:
    """Convert gate report dict → UI-friendly list."""
    if not gate_report or "gates" not in gate_report:
        return []
    result: list[dict] = []
    for code, (passed, evidence) in gate_report["gates"].items():
        label = _GATE_LABELS.get(code, code)
        guidance = _GATE_FAIL_GUIDANCE.get(code, ("", "")) if not passed else ("", "")
        result.append({
            "code":        code,
            "label":       label,
            "passed":      passed,
            "evidence":    evidence,
            "warning":     guidance[0] if not passed else None,
            "action":      guidance[1] if not passed else None,
        })
    return result


def _build_product_output(answer: str, intent: str, subintent: str) -> dict[str, Any]:
    """Extract structured PO output sections from the answer text."""
    # Split answer into bullet-friendly chunks
    lines = [l.strip() for l in answer.split("\n") if l.strip()]

    # Next steps: lines that start with action verbs or bullet markers
    _action_rx = re.compile(r"^[-•*]\s*|^\d+\.\s*|^(Yap|Tanımla|Belirle|Güncelle|Ekle|Çıkar|Denetle|Oluştur|Review)", re.I)
    next_steps = [re.sub(r"^[-•*\d\.]\s*", "", l) for l in lines if _action_rx.match(l)][:5]

    # Focus topics: short phrases from the answer (≤ 4 words, not questions)
    _topic_rx = re.compile(r"([A-ZÇĞİÖŞÜ][a-zA-ZÇĞİÖŞÜçğıöşü\s]{3,30})")
    raw_topics = _topic_rx.findall(answer)
    focus_topics = list({t.strip() for t in raw_topics if 2 <= len(t.split()) <= 4})[:4]

    # Risk flags (if any risk-related language detected)
    _risk_rx = re.compile(r"\brisk\b|\btehdit\b|\bblocker\b|\bengel\b|\bsorun\b|\bdikkat\b", re.I)
    risks: list[str] = [l for l in lines if _risk_rx.search(l)][:3]

    # Intent-specific label
    intent_label = {
        "roadmap_planning":  "Roadmap Analizi",
        "story_refinement":  "Story Refinement",
        "decision_log":      "Karar Logu",
        "stakeholder_comms": "Paydaş İletişimi",
        "backlog_grooming":  "Backlog Grooming",
        "product_qa":        "Ürün Sorusu",
    }.get(intent, "Ürün Yanıtı")

    return {
        "intent_label":  intent_label,
        "subintent":     subintent,
        "focus_topics":  focus_topics,
        "next_steps":    next_steps,
        "risks":         risks,
        "summary_lines": lines[:3],
    }


def _build_why(
    answer: str,
    po_docs: list[str],
    gate_report: dict,
    intent: str,
) -> str:
    """One-sentence summary of why this answer was generated."""
    source_count = len(po_docs)
    all_pass = gate_report.get("conjunction", False) if gate_report else False
    gates_ok = "all gates passed" if all_pass else "some gates flagged"
    return (
        f"Answer grounded in {source_count} personal product record(s) "
        f"({intent.replace('_', ' ')}). {gates_ok.capitalize()}."
    )


# ─────────────────────────────────────────────────────────────────────────────
#  Routes
# ─────────────────────────────────────────────────────────────────────────────

# ─────────────────────────────────────────────────────────────────────────────
#  Project management helpers
# ─────────────────────────────────────────────────────────────────────────────

def _slugify(name: str) -> str:
    """Convert a display name to a URL-safe slug for use as project_id."""
    import re
    slug = name.lower().strip()
    slug = re.sub(r"[^a-z0-9À-ž]+", "-", slug)  # include Turkish chars
    slug = slug.strip("-")
    return slug or "project"


def _build_where_filter(
    user_hash: Optional[str],
    project_id: Optional[str],
) -> Optional[dict]:
    """Build a ChromaDB `where` filter from optional user_hash and project_id.

    - Both set  → {"$and": [...]} compound filter
    - One set   → single-field filter
    - Neither   → None (no filter, all docs)
    """
    conditions: list[dict] = []
    if user_hash:
        conditions.append({"user_hash": user_hash})
    if project_id:
        conditions.append({"project_id": project_id})

    if not conditions:
        return None
    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


@personal_po_router.get("/api/po/projects")
async def list_po_projects(user_id: Optional[str] = None):
    """List all distinct projects stored in the persona_product_owner namespace.

    Scans ChromaDB metadata for unique project_id values.
    Optionally filtered by user_id (SHA-256 hash) so each user sees only
    their own projects.
    """
    from src.database.chroma_manager import db_manager
    try:
        col = db_manager.get_collection("persona_product_owner")
        total = col.count()
        if total == 0:
            return {"projects": []}

        # Pull all metadatas (no embedding vectors needed)
        result = col.get(include=["metadatas"])
        metadatas = result.get("metadatas") or []

        uh = _user_hash(user_id) if user_id else None

        projects: dict[str, str] = {}
        for m in metadatas:
            if not m:
                continue
            # If user scoped, skip docs belonging to other users
            if uh and m.get("user_hash") and m["user_hash"] != uh:
                continue
            pid = m.get("project_id")
            if pid:
                pname = m.get("project_name") or pid
                if pid not in projects:
                    projects[pid] = pname

        return {
            "projects": [{"id": k, "name": v} for k, v in projects.items()]
        }
    except Exception as exc:
        logger.warning("[PO_PROJECTS] list error: %s", exc)
        return {"projects": []}


@personal_po_router.post("/api/po/projects", status_code=201)
async def create_po_project(req: POProjectRequest, user_id: Optional[str] = None):
    """Register a new project by writing a lightweight marker document to ChromaDB.

    The marker has footprint_type="project_descriptor" so it can be queried
    but won't pollute product memory retrieval (the retrieval query returns
    semantic neighbours, and a short descriptor won't score highly unless
    the question is about the project itself).
    """
    from src.database.chroma_manager import db_manager
    uh = _user_hash(user_id) if user_id else None
    pid = _slugify(req.id) or _slugify(req.name)

    marker_text = f"Project: {req.name}. Project ID: {pid}."
    doc_id = f"proj-descriptor-{pid}-{uuid.uuid4().hex[:8]}"

    metadata: dict = {
        "namespace":       "persona_product_owner",
        "footprint_type":  "project_descriptor",
        "project_id":      pid,
        "project_name":    req.name,
        "source":          "portal",
        "timestamp":       datetime.now(timezone.utc).isoformat(),
    }
    if uh:
        metadata["user_hash"] = uh

    try:
        db_manager.add_with_namespace(
            text=marker_text,
            namespace="persona_product_owner",
            metadata=metadata,
            doc_id=doc_id,
        )
    except Exception as exc:
        logger.exception("[PO_PROJECT_CREATE] error: %s", exc)
        raise HTTPException(status_code=500, detail=f"Storage error: {exc}")

    return {"id": pid, "name": req.name, "created": True}


@personal_po_router.get("/api/po/agent/status")
async def po_agent_status():
    """Return subsystem availability for the Personal PO Agent."""
    chroma = _chroma_po_status()
    ollama = _ollama_status()
    gates  = _gates_po_status()
    return {
        "personal_memory": chroma,
        "llm":             ollama,
        "gates":           gates,
        "namespace":       "persona_product_owner",
        "agent":           "PersonalProductOwnerAgent",
    }


@personal_po_router.post("/api/po/agent/chat")
async def po_agent_chat(req: POChatRequest):
    """
    Main Personal PO Agent chat endpoint.

    Returns structured response with:
    - answer (Turkish LLM response)
    - sources (retrieved product memory records)
    - gates (gate pass/fail per code)
    - persona (inferred PO behavioral profile)
    - product_output (intent-specific structured output)
    - why (grounding explanation)
    """
    from src.core.schemas import AgentTask, AgentRole, TaskStatus
    from src.pipeline.personal_po_runner import run_personal_po_pipeline

    user_hash_val = _user_hash(req.user_id)
    project_id    = req.project_id or None
    intent        = _classify_intent(req.message, req.mode)
    subintent     = _detect_subintent(req.message)
    task_id       = str(uuid.uuid4())

    # Build AgentTask for the pipeline
    task = AgentTask(
        task_id=task_id,
        role=AgentRole.STUDENT,          # reuse STUDENT enum for personal path
        masked_input=req.message,
        session_id=task_id,
        intent=intent,
        subintent=subintent,
    )

    # Run pipeline
    try:
        response = run_personal_po_pipeline(
            task, user_hash=user_hash_val, project_id=project_id,
        )
    except Exception as exc:
        logger.exception("[PO_AGENT] pipeline error: %s", exc)
        raise HTTPException(status_code=500, detail=f"Pipeline error: {exc}")

    answer = response.draft or ""

    # Fetch PO docs for source display (re-use runner's already-retrieved docs
    # by re-fetching here cheaply — pipeline already logged the retrieval).
    po_docs: list[str] = []
    try:
        from src.database.chroma_manager import db_manager
        fetch_kwargs: dict = {
            "question":  req.message,
            "namespace": "persona_product_owner",
            "n_results": 5,
        }
        where_filter = _build_where_filter(user_hash_val, project_id)
        if where_filter:
            fetch_kwargs["where"] = where_filter
        po_docs = db_manager.query_by_namespace(**fetch_kwargs)
    except Exception:
        pass

    # Gate report (re-run lightweight for display — pipeline already ran the
    # blocking version; this gives us the structured display dict).
    gate_report: dict = {}
    try:
        from src.agents.personal_po_agent import PersonalPOAgent
        agent = PersonalPOAgent()
        gate_report = agent.gate_report(answer, memory="\n".join(po_docs))
    except Exception:
        pass

    # POPersonaProfile
    persona_block: dict = {}
    try:
        from src.ingestion.po_persona_profiler import extract_po_persona_profile
        profile = extract_po_persona_profile(po_docs)
        if profile:
            persona_block = {
                "decision_style":      profile.decision_style,
                "planning_horizon":    profile.planning_horizon,
                "communication_style": profile.communication_style,
                "risk_appetite":       profile.risk_appetite,
            }
    except Exception:
        pass

    # Structure output
    structured_gates  = _structure_gates(gate_report)
    product_output    = _build_product_output(answer, intent, subintent)
    why_explanation   = _build_why(answer, po_docs, gate_report, intent)
    conjunction_pass  = gate_report.get("conjunction", True)

    # Format sources for UI
    sources = [
        {
            "rank":    idx + 1,
            "snippet": doc[:200] + ("…" if len(doc) > 200 else ""),
            "type":    "product_memory",
        }
        for idx, doc in enumerate(po_docs)
    ]

    return {
        "task_id":        task_id,
        "answer":         answer,
        "intent":         intent,
        "subintent":      subintent,
        "sources":        sources,
        "source_count":   len(po_docs),
        "gates":          structured_gates,
        "gate_conjunction": conjunction_pass,
        "persona":        persona_block,
        "product_output": product_output,
        "why":            why_explanation,
        "status":         response.status.value,
        "namespace":      "persona_product_owner",
    }


@personal_po_router.post("/api/po/agent/note", status_code=201)
async def po_agent_note(req: PONoteRequest):
    """
    Persist a PO note directly to ChromaDB (persona_product_owner namespace).

    Accepts footprint_type: product_notes | decision | requirement |
                            stakeholder_note | feedback
    """
    from src.ingestion.footprint_chunker import chunk

    valid_types = {"product_notes", "decision", "requirement", "stakeholder_note", "feedback"}
    ft = req.footprint_type if req.footprint_type in valid_types else "product_notes"

    content = f"{req.title}\n\n{req.body}"
    chunks = chunk(content, ft)

    if not chunks:
        raise HTTPException(status_code=422, detail="Note content is too short to store.")

    stored = 0
    try:
        from src.database.chroma_manager import db_manager
        base_meta: dict = {
            "namespace":      "persona_product_owner",
            "footprint_type": ft,
            "title":          req.title,
            "source":         "manual",
            "timestamp":      datetime.now(timezone.utc).isoformat(),
        }
        if req.project_id:
            base_meta["project_id"]   = req.project_id
            base_meta["project_name"] = req.project_name or req.project_id

        for i, text in enumerate(chunks):
            chunk_id = f"po-note-{uuid.uuid4()}-{i}"
            db_manager.add_with_namespace(
                text=text,
                namespace="persona_product_owner",
                metadata=base_meta,
                doc_id=chunk_id,
            )
            stored += 1
    except Exception as exc:
        logger.exception("[PO_NOTE] storage error: %s", exc)
        raise HTTPException(status_code=500, detail=f"Storage error: {exc}")

    return {
        "stored":          stored,
        "footprint_type":  ft,
        "namespace":       "persona_product_owner",
        "title":           req.title,
        "project_id":      req.project_id,
        "project_name":    req.project_name,
    }


# ─────────────────────────────────────────────────────────────────────────────
#  Artifact endpoints  (save chat output → category board)
# ─────────────────────────────────────────────────────────────────────────────

VALID_CATEGORIES = {"roadmap", "story", "decision", "stakeholder", "backlog"}


@personal_po_router.post("/api/po/artifacts", status_code=201)
async def save_artifact(req: POArtifactRequest):
    """
    Save a chat output as a named artifact under a category board.
    Stored in ChromaDB with footprint_type='artifact' + category metadata.
    """
    from src.database.chroma_manager import db_manager

    category = req.category if req.category in VALID_CATEGORIES else "backlog"
    user_hash_val = hashlib.sha256(req.user_id.encode()).hexdigest()[:16] if req.user_id else None
    artifact_id   = f"po-artifact-{uuid.uuid4()}"
    ts = datetime.now(timezone.utc).isoformat()

    metadata: dict = {
        "namespace":      "persona_product_owner",
        "footprint_type": "artifact",
        "category":       category,
        "title":          req.title,
        "source":         "chat_output",
        "timestamp":      ts,
    }
    if req.project_id:
        metadata["project_id"] = req.project_id
    if user_hash_val:
        metadata["user_hash"] = user_hash_val

    try:
        db_manager.add_with_namespace(
            text=req.content,
            namespace="persona_product_owner",
            metadata=metadata,
            doc_id=artifact_id,
        )
    except Exception as exc:
        logger.exception("[PO_ARTIFACT] storage error: %s", exc)
        raise HTTPException(status_code=500, detail=f"Storage error: {exc}")

    return {
        "id":         artifact_id,
        "category":   category,
        "title":      req.title,
        "project_id": req.project_id,
        "timestamp":  ts,
    }


@personal_po_router.get("/api/po/artifacts")
async def list_artifacts(
    project_id: Optional[str] = None,
    category:   Optional[str] = None,
    user_id:    Optional[str] = None,
):
    """
    List saved artifacts, optionally filtered by project_id and/or category.
    Returns items sorted newest-first.
    """
    from src.database.chroma_manager import db_manager

    user_hash_val = hashlib.sha256(user_id.encode()).hexdigest()[:16] if user_id else None

    # Build where filter
    conditions: list[dict] = [{"footprint_type": "artifact"}]
    if project_id:
        conditions.append({"project_id": project_id})
    if user_hash_val:
        conditions.append({"user_hash": user_hash_val})
    if category:
        conditions.append({"category": category})

    where = {"$and": conditions} if len(conditions) > 1 else conditions[0]

    try:
        col = db_manager.get_collection("persona_product_owner")
        result = col.get(where=where, include=["documents", "metadatas"])
    except Exception as exc:
        logger.exception("[PO_ARTIFACT] list error: %s", exc)
        return {"artifacts": [], "total": 0}

    ids       = result.get("ids") or []
    docs      = result.get("documents") or []
    metas     = result.get("metadatas") or []

    items = []
    for aid, doc, meta in zip(ids, docs, metas):
        items.append({
            "id":         aid,
            "title":      meta.get("title", ""),
            "content":    doc,
            "category":   meta.get("category", ""),
            "project_id": meta.get("project_id"),
            "timestamp":  meta.get("timestamp", ""),
        })

    # Sort newest-first
    items.sort(key=lambda x: x["timestamp"], reverse=True)

    return {"artifacts": items, "total": len(items)}


@personal_po_router.delete("/api/po/artifacts/{artifact_id}", status_code=200)
async def delete_artifact(artifact_id: str):
    """Delete a single artifact by its ChromaDB document ID."""
    from src.database.chroma_manager import db_manager
    try:
        col = db_manager.get_collection("persona_product_owner")
        col.delete(ids=[artifact_id])
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    return {"deleted": artifact_id}
