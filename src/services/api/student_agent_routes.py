"""services/api/student_agent_routes.py — Student Agent HTTP endpoints.

Business logic lives in:
    student_intent.py          — intent / subintent classification
    student_formatter.py       — response formatting and sanitization
    student_output_builder.py  — output composers and builders
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import uuid
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Optional, TYPE_CHECKING

import time

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from src.ingestion.persona_profiler import PersonaProfile

from src.services.api.student_intent import (
    _classify_intent,
    _detect_subintent,
    classify_message,
    _resolve_output_policy,
    _SUBINTENT_DEFAULT,
)
from src.services.api.student_agenda import is_deadline_query
from src.services.api.student_formatter import (
    GATE_LABELS,
    GATE_FAIL_GUIDANCE,
    _split_vector_context,
    _sanitize_answer,
    _split_ontology,
    _structure_gates,
    _build_footprint_summary,
    _detect_language,
    _sanitize_student_output,
    _clean_snippet,
    _make_source_card,
)
from src.services.api.student_output_builder import (
    _empty_student_output,
    _build_study_output,
    _build_student_output,
    _compose_study_plan,
    _compose_exam_prep,
    _compose_assignment_help,
    _compose_resources,
    _compose_course_memory,
    _compose_academic_qa,
    _compose_email_draft,
    _risks_from_gates,
    _brief_risks,
    _bump_confidence_for_brief,
    _build_study_output_from_brief,
    _is_self_contained_brief,
    _parse_self_contained_task_brief,
    _filter_irrelevant_memory_for_student_output,
    _build_why,
    _build_why_for_brief,
    _compose_answer_from_brief,
)

logger = logging.getLogger(__name__)

student_agent_router = APIRouter()

_NO_MEMORY_PHRASE = "Bunu hafızamda bulamadım."
_FALLBACK_NOTE = "I found related memory records, but some details may be incomplete."


# ─────────────────────────────────────────────────────────────────────────────
#  Request / response models
# ─────────────────────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    mode: str = Field(default="ask")
    topic_hint: Optional[str] = None
    user_id: Optional[str] = None  # optional student identifier for personalization
    session_id: Optional[str] = None  # optional; threads multi-turn conversation context


class NoteRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)
    body: str = Field(..., min_length=1)


# ─────────────────────────────────────────────────────────────────────────────
#  Subsystem probes (each fully isolated; never raise)
# ─────────────────────────────────────────────────────────────────────────────


# ─────────────────────────────────────────────────────────────────────────────
#  Subsystem probes
# ─────────────────────────────────────────────────────────────────────────────

def _project_root() -> Path:
    # src/services/api/student_agent_routes.py → project root is 3 levels up.
    return Path(__file__).resolve().parents[3]


def _footprint_status() -> dict[str, Any]:
    root = _project_root()
    masked = root / "src" / "data" / "masked" / "footprints_masked.txt"
    raw = root / "src" / "data" / "footprints.txt"
    chosen: Optional[Path] = None
    is_masked = False
    if masked.exists():
        chosen, is_masked = masked, True
    elif raw.exists():
        chosen, is_masked = raw, False
    if chosen is None:
        return {"available": False, "file": None, "record_count": 0, "masked": False}
    try:
        with chosen.open("r", encoding="utf-8", errors="replace") as f:
            count = sum(1 for line in f if line.strip())
    except Exception:
        count = 0
    return {
        "available": True,
        "file": str(chosen.relative_to(root)),
        "record_count": count,
        "masked": is_masked,
    }


def _chroma_status() -> dict[str, Any]:
    try:
        from src.database.chroma_manager import db_manager
        try:
            doc_count = db_manager.collection.count()
        except Exception:
            doc_count = None
        return {"available": True, "namespace": "academic", "doc_count": doc_count}
    except Exception as exc:
        logger.info("Chroma probe failed: %s", exc)
        return {"available": False, "namespace": "academic", "doc_count": None}


def _ontology_status() -> dict[str, Any]:
    try:
        from src.pipeline.shared import build_ontology_context
        block = build_ontology_context()
        if not block or "[ONTOLOGY: unavailable]" in block:
            return {"available": False, "blocks_detected": 0}
        # Count individual entries (each starts with a "  [" prefix).
        detected = sum(1 for line in block.splitlines() if line.startswith("  ["))
        return {"available": True, "blocks_detected": detected}
    except Exception as exc:
        logger.info("Ontology probe failed: %s", exc)
        return {"available": False, "blocks_detected": 0}


def _gates_status() -> dict[str, Any]:
    try:
        from src.gates.evaluator import GATE_POLICY
        active = list(GATE_POLICY.get("StudentAgent", []))
        return {"available": True, "active_gates": active}
    except Exception as exc:
        logger.info("Gates probe failed: %s", exc)
        return {"available": False, "active_gates": []}


# ─────────────────────────────────────────────────────────────────────────────
#  Helpers — parsing pipeline outputs into UI-friendly shapes
# ─────────────────────────────────────────────────────────────────────────────


# ─────────────────────────────────────────────────────────────────────────────
#  History helpers
# ─────────────────────────────────────────────────────────────────────────────

_HISTORY_LIMIT = 20


def _history_path() -> Path:
    return _project_root() / "data" / "student_agent_history.json"


def _load_history() -> list[dict[str, Any]]:
    path = _history_path()
    if not path.exists():
        return []
    try:
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw) if raw.strip() else []
    except (OSError, ValueError) as exc:
        logger.info("history file unreadable (%s); treating as empty", exc)
        return []
    if not isinstance(data, list):
        return []
    # Drop entries that aren't dicts so downstream code can rely on shape.
    return [item for item in data if isinstance(item, dict)]


def _save_history(items: list[dict[str, Any]]) -> None:
    path = _history_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(items, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except OSError as exc:
        logger.warning("could not write history file: %s", exc)


def _append_history(item: dict[str, Any]) -> None:
    items = _load_history()
    items.insert(0, item)
    if len(items) > _HISTORY_LIMIT:
        items = items[:_HISTORY_LIMIT]
    _save_history(items)


def _build_history_item(message: str, mode: Optional[str],
                        response: dict[str, Any]) -> dict[str, Any]:
    """Wrap a chat response with workspace-history metadata.

    The response payload is preserved verbatim (so click-to-restore can repaint
    every evidence panel) and supplemented with: a stable `id`, `created_at`
    aliasing `timestamp`, and `intent` / `title` / `status` for the Activity
    Story and Agenda views.
    """
    student_out = response.get("student_output") or {}
    title = (student_out.get("title") or "").strip()
    if not title:
        title = (message or "").strip()[:80]
    intent = student_out.get("intent") or "academic_qa"
    timestamp = datetime.now(timezone.utc).isoformat()
    item: dict[str, Any] = {
        "id":         uuid.uuid4().hex[:12],
        "created_at": timestamp,
        "timestamp":  timestamp,  # back-compat with earlier tests/UI
        "mode":       mode,
        "intent":     intent,
        "title":      title,
        "status":     "saved",
        "message":    message,
    }
    item.update(response)
    return item


# ─────────────────────────────────────────────────────────────────────────────
#  Agenda — derive the Dashboard surface from history
# ─────────────────────────────────────────────────────────────────────────────

_AGENDA_INTENT_BUCKET: dict[str, str] = {
    "study_plan":              "study_blocks",
    "exam_prep":               "study_blocks",
    "assignment_help":         "assignment_tasks",
    "email_draft":             "saved_drafts",
    "resource_recommendation": "resources",
}


def _agenda_card(item: dict[str, Any]) -> Optional[dict[str, Any]]:
    if not item.get("id"):
        return None
    so = item.get("student_output") or {}
    gate = item.get("gate_report") or {}
    focus = so.get("focus_topics") or []
    subtitle = focus[0] if focus else None
    return {
        "id":         item.get("id"),
        "intent":     item.get("intent") or so.get("intent") or "academic_qa",
        "title":      item.get("title") or "",
        "subtitle":   subtitle,
        "status":     item.get("status", "saved"),
        "created_at": item.get("created_at") or item.get("timestamp"),
        "confidence": gate.get("overall_confidence", "low"),
        "extras":     {},
    }


def _build_agenda(items: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    today_iso = date.today().isoformat()
    out: dict[str, list[dict[str, Any]]] = {
        "today": [], "upcoming": [], "study_blocks": [],
        "assignment_tasks": [], "saved_drafts": [],
        "resources": [], "completed": [],
    }
    for item in items:
        card = _agenda_card(item)
        if not card:
            continue
        created = (item.get("created_at") or item.get("timestamp") or "")[:10]
        status = item.get("status") or "saved"
        intent = item.get("intent") or "academic_qa"
        if created == today_iso:
            out["today"].append(card)
        if status == "planned":
            out["upcoming"].append(card)
        if status == "done":
            out["completed"].append(card)
        bucket_name = _AGENDA_INTENT_BUCKET.get(intent)
        if bucket_name:
            so = item.get("student_output") or {}
            extras: dict[str, Any] = {}
            if bucket_name == "study_blocks":
                extras["blocks"] = list(so.get("schedule_blocks") or [])[:5]
            elif bucket_name == "assignment_tasks":
                extras["checklist"] = list(so.get("checklist") or [])[:6]
            elif bucket_name == "saved_drafts":
                email = so.get("email") or {}
                extras["subject"] = email.get("subject", "")
                extras["tone"] = email.get("tone", "")
            elif bucket_name == "resources":
                extras["resources"] = list(so.get("resources") or [])[:6]
            out[bucket_name].append({**card, "extras": extras})
    return out


# ─────────────────────────────────────────────────────────────────────────────
#  Activity-status PATCH model
# ─────────────────────────────────────────────────────────────────────────────


# ─────────────────────────────────────────────────────────────────────────────
#  Endpoints
# ─────────────────────────────────────────────────────────────────────────────

class HistoryStatusPatch(BaseModel):
    status: str = Field(..., pattern=r"^(saved|planned|done)$")


# ─────────────────────────────────────────────────────────────────────────────
#  Routes
# ─────────────────────────────────────────────────────────────────────────────

@student_agent_router.get("/api/student/agent/status")
async def get_status() -> dict[str, Any]:
    return {
        "footprints": _footprint_status(),
        "chroma":     _chroma_status(),
        "ontology":   _ontology_status(),
        "gates":      _gates_status(),
    }


@student_agent_router.post("/api/student/agent/chat")
async def post_chat(req: ChatRequest, request: Request = None) -> dict[str, Any]:
    # Per-request trace id so the whole turn is followable from the logs even
    # when something fails. Reuses the id the middleware set (X-Trace-Id) when
    # present so the header, the JSONL trace, and the response all agree.
    _t0 = time.time()
    trace_id = getattr(getattr(request, "state", None), "trace_id", None) or uuid.uuid4().hex[:8]

    masked_input = req.message.strip()
    # PII-mask via the existing masker; never crash on masker failure.
    try:
        from src.utils.masker import PIIMasker
        masked_input = PIIMasker().mask_data(masked_input)
    except Exception as exc:
        logger.info("PIIMasker failed; using raw input. (%s)", exc)

    # Derive a stable, anonymous user identifier from the optional user_id.
    user_hash: Optional[str] = None
    if req.user_id and req.user_id.strip():
        user_hash = hashlib.sha256(req.user_id.strip().encode("utf-8")).hexdigest()[:16]

    # Resolve a stable conversation id so multi-turn context survives across
    # requests. When the client doesn't supply one we mint it and echo it back
    # in the response so the next turn can thread it.
    session_id = (req.session_id or "").strip() or f"sess-{uuid.uuid4().hex[:12]}"
    try:
        from src.services.api.conversation_store import load_recent_turns
        conversation_history = load_recent_turns(session_id, n=6)
    except Exception as exc:
        logger.info("conversation history load failed (%s); proceeding stateless", exc)
        conversation_history = []

    degraded_details = {
        "chroma": False, "ontology": False, "gates": False,
        "ollama": False, "footprints": False,
    }
    answer = ""
    redo_log: list[dict] = []

    # ── Source-priority gate ────────────────────────────────────────────────
    # If the user's message is itself a self-contained task brief, treat that
    # message as the primary truth: skip the LLM round-trip entirely so no
    # raw VECTOR MEMORY / ONTOLOGY CONTEXT can be injected into a model
    # prompt and echoed back. The Evidence drawer (sources) is still
    # populated below from the independent vector retrieve so memory remains
    # auditable.
    is_self_contained = _is_self_contained_brief(req.message)
    parsed_brief: dict[str, Any] = {}
    if is_self_contained:
        parsed_brief = _parse_self_contained_task_brief(req.message)
        if parsed_brief.get("has_brief"):
            answer = _compose_answer_from_brief(req.message, parsed_brief)

    # ── Deadline / agenda path ──────────────────────────────────────────────
    # "What's due / upcoming / what should I prioritise?" needs aggregation
    # across every deadline, sorted by date — a job for the structured profile,
    # not semantic retrieval (which returns a top-k similarity match and misses
    # the full list). Answer these deterministically from the Lumi profile so
    # the most-useful question is also the most reliable.
    deadline_digest: Optional[dict[str, Any]] = None
    brief_answered = bool(is_self_contained and parsed_brief.get("has_brief"))
    if not brief_answered and is_deadline_query(req.message, req.mode):
        try:
            from src.services.api.student_agenda import (
                build_deadline_digest, compose_deadline_answer,
            )
            from src.services.api.student_profile_store import load_profile
            deadline_digest = build_deadline_digest(load_profile(), req.message)
            answer = compose_deadline_answer(deadline_digest)
        except Exception as exc:
            logger.warning("deadline digest failed: %s", exc)
            deadline_digest = None

    # ── Pipeline / LLM call ─────────────────────────────────────────────────
    # Both intent and subintent are classified here — before run_pipeline — so
    # the pipeline can gate retrieval (email_draft skips academic namespace),
    # choose the right system prompt, and allow tutoring answers when empty.
    # Hybrid: regex fast-path, LLM fallback only when unconfident + opted in.
    _pre_intent, _pre_subintent = classify_message(req.message, req.mode)

    if not brief_answered and deadline_digest is None:
        try:
            from src.core.schemas import AgentTask, AgentRole
            from src.pipeline.student_runner import run_pipeline
            task = AgentTask(
                session_id=f"student-agent-{uuid.uuid4().hex[:8]}",
                role=AgentRole.STUDENT,
                masked_input=masked_input,
                intent=_pre_intent,
                subintent=_pre_subintent,
            )
            response = run_pipeline(
                task, user_hash=user_hash, history=conversation_history,
            )
            answer = (response.draft or "").strip()
            redo_log = list(response.redo_log or [])
        except Exception as exc:
            logger.warning("run_pipeline failed: %s", exc)
            degraded_details["ollama"] = True
            answer = "The agent is temporarily unavailable. Please try again."

    # ── Vector memory (independent surface for the UI) ──────────────────────
    sources: list[dict[str, Any]] = []
    vector_context = ""
    is_empty = True
    if deadline_digest is not None:
        # Deadline path: evidence comes from the structured profile, not vector
        # memory. Surface the digest items as source cards so the answer is
        # grounded/auditable and the "not grounded" risk never fires.
        from src.services.api.student_agenda import deadline_sources
        cards = deadline_sources(deadline_digest)
        sources = [
            _make_source_card(c["rank"], c["body"], c["meta"]) for c in cards
        ]
        vector_context = "\n".join(c["body"] for c in cards)
        is_empty = not cards
    else:
        try:
            from src.pipeline.shared import VECTOR_MEM
            vector_context, is_empty = VECTOR_MEM.retrieve(masked_input, k=5, namespace="academic")
            if vector_context.startswith("[ChromaDB query error"):
                degraded_details["chroma"] = True
            else:
                sources = _split_vector_context(vector_context)
        except Exception as exc:
            logger.warning("VectorMemory.retrieve failed: %s", exc)
            degraded_details["chroma"] = True

    # ── Ontology context ────────────────────────────────────────────────────
    # Use the query-aware variant so that generic/conceptual messages do not
    # receive exam/deadline SPARQL triples that would bleed into composers.
    # This mirrors the guard already applied in student_runner.py:130.
    ontology_block = ""
    try:
        from src.pipeline.shared import build_query_aware_ontology_context
        ontology_block = build_query_aware_ontology_context(req.message)
    except Exception as exc:
        logger.warning("build_query_aware_ontology_context failed: %s", exc)
        degraded_details["ontology"] = True
    ontology_ctx = _split_ontology(ontology_block)
    # An empty ontology block is the NORMAL case for conceptual queries — the
    # query-aware builder deliberately suppresses exam/deadline triples that
    # aren't relevant. Only a genuine graph-load failure (signalled by the
    # "[ONTOLOGY: unavailable]" marker) is a degraded subsystem; an empty but
    # healthy ontology must not raise "subsystems unavailable" on every answer.
    if "[ONTOLOGY: unavailable]" in (ontology_block or ""):
        degraded_details["ontology"] = True

    # ── Personal footprint context for gate grounding + persona profiling ──────
    # One DB call feeds three things: SOURCE C string for the C2 gate context,
    # persona extraction for adaptive output builders, and the JSONL audit log.
    # Personal source cards are also appended to `sources` so that `_build_why`
    # and `_risks_from_gates` correctly report retrieved memory count.
    personal_gate_ctx = ""
    persona_profile = None
    _persona_store_row: Optional[dict] = None   # v0.5: set when store update succeeds
    if user_hash:
        try:
            from src.pipeline.student_runner import _fetch_personal_docs, _format_source_c
            from src.ingestion.persona_profiler import extract_persona_profile
            _personal_docs = _fetch_personal_docs(user_hash, masked_input, n_results=5)
            personal_gate_ctx = _format_source_c(_personal_docs)
            persona_profile = extract_persona_profile(_personal_docs)
            # v0.5: persist and EMA-update stored persona with fresh extraction.
            # Re-assign persona_profile from the stored row so output templates
            # reflect the running confidence history, not just this one turn.
            if persona_profile is not None:
                try:
                    from src.services.api.persona_store import (
                        update_persona,
                        stored_to_persona_profile,
                        serialize_persona_row,
                    )
                    _updated_row = update_persona(user_hash, persona_profile)
                    _persona_store_row = _updated_row          # capture for response
                    persona_profile = stored_to_persona_profile(_updated_row)
                except Exception as _store_exc:
                    logger.warning("persona_store.update_persona failed: %s", _store_exc)
                    # persona_profile remains as freshly extracted — safe fallback
            # Convert personal docs to source cards so grounding counts include
            # personal footprints, not just the academic namespace.
            if _personal_docs:
                for _pdoc in _personal_docs:
                    _pbody, _pmeta = _clean_snippet(_pdoc)
                    if _pbody and len(_pbody.strip()) >= 8:
                        sources.append(_make_source_card(
                            len(sources) + 1, _pbody,
                            {**_pmeta, "source_type": "personal_footprint"},
                        ))
        except Exception as exc:
            logger.warning("personal context retrieval failed: %s", exc)

    # ── Gate evaluation ─────────────────────────────────────────────────────
    # Two cases where we pass an empty vector_context + gate_is_empty=True:
    #   1. Self-contained brief: answer came from the user's message, not memory.
    #   2. email_draft: answer was generated by the ghostwriter prompt with no
    #      retrieval — grounding the email against academic records is incorrect
    #      and would always trigger a false C2 fail.
    _bypass_grounding = (
        (is_self_contained and parsed_brief.get("has_brief"))
        or _pre_intent == "email_draft"
    )
    raw_gate_report: dict[str, Any] = {}
    combined_vector_ctx = vector_context + ("\n" + personal_gate_ctx if personal_gate_ctx else "")
    gate_vector_ctx = "" if _bypass_grounding else combined_vector_ctx
    gate_is_empty = (
        True if _bypass_grounding
        else (is_empty and not personal_gate_ctx)
    )
    try:
        from src.gates.evaluator import evaluate_all_gates
        raw_gate_report = evaluate_all_gates(
            answer, gate_vector_ctx, gate_is_empty, "StudentAgent", redo_log,
            subintent=_pre_subintent,
            ontology_context=ontology_block,
        )
    except Exception as exc:
        logger.warning("evaluate_all_gates failed: %s", exc)
        degraded_details["gates"] = True
    gate_report = _structure_gates(raw_gate_report)

    # ── Footprint summary ───────────────────────────────────────────────────
    fp_status = _footprint_status()
    if not fp_status.get("available"):
        degraded_details["footprints"] = True
    footprint_summary = _build_footprint_summary(fp_status)

    # ── Aggregate flags + outputs ───────────────────────────────────────────
    degraded = any(degraded_details.values())
    fallback_mode = None
    if degraded:
        flagged = [k for k, v in degraded_details.items() if v]
        fallback_mode = "Degraded subsystems: " + ", ".join(flagged)

    # Defense-in-depth: scrub any pipeline-leak artifacts. For the
    # self-contained brief path the answer is already deterministic English;
    # for the LLM path this strips raw retrieval labels, ontology brackets,
    # BLOKLANDI literals, course IDs, agent aliases, footprint event leaks,
    # and Turkish prompt-echo phrases.
    answer = _sanitize_answer(answer, has_sources=bool(sources))

    brief_mode = bool(is_self_contained and parsed_brief.get("has_brief"))

    if brief_mode:
        # Brief mode: confidence is not penalised for skipped memory.
        bumped = _bump_confidence_for_brief(
            parsed_brief, gate_report.get("overall_confidence", "low"),
        )
        gate_report["overall_confidence"] = bumped

    if brief_mode:
        study_output = _build_study_output_from_brief(
            parsed_brief, req.message, gate_report["overall_confidence"],
        )
    else:
        study_output = _build_study_output(
            answer, sources, ontology_ctx, footprint_summary,
            gate_report["overall_confidence"],
            persona=persona_profile,
        )
    intent = _pre_intent           # classified before run_pipeline (avoids duplicate call)
    subintent = _pre_subintent     # already computed before run_pipeline
    student_output = _build_student_output(
        intent, req.message, answer, sources, ontology_ctx,
        footprint_summary, gate_report, degraded,
        brief=parsed_brief if brief_mode else None,
        persona=persona_profile,
        subintent=subintent,
    )
    first_next = (study_output.get("suggested_next_steps") or [None])[0]
    if brief_mode:
        why = _build_why_for_brief(
            parsed_brief, sources, ontology_ctx, gate_report,
            degraded, fallback_mode,
        )
    else:
        why = _build_why(
            answer, sources, ontology_ctx, gate_report,
            degraded, fallback_mode, next_step=first_next,
        )
    language = _detect_language(answer)

    from src.services.api.persona_store import serialize_persona_row as _srp
    response = {
        "answer":            answer,
        "session_id":        session_id,   # echo so the client can thread next turn
        "language_detected": language,
        "sources":           sources,
        "footprint_summary": footprint_summary,
        "ontology_context":  ontology_ctx,
        "gate_report":       gate_report,
        "study_output":      study_output,
        "student_output":    student_output,
        "degraded":          degraded,
        "degraded_details":  degraded_details,
        "fallback_mode":     fallback_mode,
        "why":               why,
        "persona_profile":   _srp(_persona_store_row),   # v0.5: stored persona row
    }

    # Persist to workspace history so a page refresh can restore the latest
    # result. Failure must never block the response.
    history_item: dict[str, Any] = {}
    try:
        history_item = _build_history_item(req.message, req.mode, response)
        _append_history(history_item)
    except Exception as exc:
        logger.warning("history append failed: %s", exc)

    # Persist this turn to the per-session conversation store so the next
    # request can thread the context. Store the PII-masked user message and
    # the gate-cleaned answer. Failure must never block the response.
    try:
        from src.services.api.conversation_store import append_turn
        append_turn(session_id, "user", masked_input)
        if answer:
            append_turn(session_id, "assistant", answer)
    except Exception as exc:
        logger.info("conversation turn append failed: %s", exc)

    # Emit a live footprint event so this turn is reachable through the
    # academic Chroma memory on later retrievals. Never break the response.
    try:
        from src.services.api.student_live_footprint import record_live_footprint
        so = response.get("student_output") or {}
        intent = so.get("intent") or "academic_qa"
        title = (so.get("title") or "").strip() or (req.message or "").strip()[:80]
        record_live_footprint(
            text=(
                f"Student created {intent} output: {title}. "
                f"Original request: {masked_input}"
            ),
            kind="chat_turn",
            source="student_agent_chat",
            occurred_at=history_item.get("created_at"),
            derived_from=history_item.get("id"),
            metadata={"intent": intent, "mode": req.mode or ""},
        )
    except Exception as exc:
        logger.info("live footprint (chat_turn) emit failed: %s", exc)

    # ── Per-request trace (success path) ─────────────────────────────────────
    # One structured, grep-able line summarising the whole turn. Surfacing the
    # trace_id in the response lets the UI / a demo operator correlate a visible
    # answer with its log line. Never break the response over telemetry.
    response["trace_id"] = trace_id
    try:
        from src.observability.request_trace import write_trace
        gates = (gate_report.get("gates") or {}) if isinstance(gate_report, dict) else {}
        write_trace({
            "trace_id":        trace_id,
            "user_hash":       user_hash,
            "session_id":      session_id,
            "message":         (masked_input or "")[:120],
            "intent":          _pre_intent,
            "subintent":       _pre_subintent,
            "path":            ("deadline" if deadline_digest is not None
                                else "brief" if brief_answered else "pipeline"),
            "sources":         len(sources),
            "gate_conjunction": bool(raw_gate_report.get("conjunction")) if isinstance(raw_gate_report, dict) and raw_gate_report else None,
            "failing_gates":   [k for k, v in gates.items() if v.get("status") == "FAIL"],
            "confidence":      gate_report.get("overall_confidence") if isinstance(gate_report, dict) else None,
            "redo_count":      len(redo_log),
            "degraded":        degraded,
            "degraded_details": {k: v for k, v in degraded_details.items() if v},
            "duration_ms":     round((time.time() - _t0) * 1000),
            "status":          "ok",
        })
    except Exception as _trace_exc:  # pragma: no cover - defensive
        logger.info("success trace write failed: %s", _trace_exc)

    return response


@student_agent_router.get("/api/student/agent/history")
async def get_history() -> dict[str, Any]:
    items = _load_history()
    return {"items": items[:_HISTORY_LIMIT]}


@student_agent_router.get("/api/student/agent/history/latest")
async def get_history_latest() -> Optional[dict[str, Any]]:
    items = _load_history()
    return items[0] if items else None


@student_agent_router.delete("/api/student/agent/history")
async def delete_history() -> dict[str, Any]:
    _save_history([])
    return {"ok": True}


@student_agent_router.patch("/api/student/agent/history/{item_id}")
async def patch_history(item_id: str, req: HistoryStatusPatch) -> dict[str, Any]:
    items = _load_history()
    for item in items:
        if item.get("id") == item_id:
            item["status"] = req.status
            _save_history(items)
            if req.status in ("planned", "done"):
                try:
                    from src.services.api.student_live_footprint import record_live_footprint
                    title = (item.get("title") or "(untitled)").strip()
                    record_live_footprint(
                        text=f"Student marked {title} as {req.status}.",
                        kind="agenda_event",
                        source="student_agent_history",
                        occurred_at=datetime.now(timezone.utc).isoformat(),
                        derived_from=item_id,
                        metadata={
                            "status": req.status,
                            "intent": item.get("intent") or "",
                        },
                    )
                except Exception as exc:
                    logger.info("live footprint (agenda_event) emit failed: %s", exc)
            return {"ok": True, "item": item}
    raise HTTPException(status_code=404, detail="not found")


@student_agent_router.get("/api/student/agent/agenda")
async def get_agenda() -> dict[str, list[dict[str, Any]]]:
    return _build_agenda(_load_history())


@student_agent_router.post("/api/student/agent/footprints")
async def post_footprints(
    user_id: str = Form(...),
    footprint_type: str = Form(default="study_notes"),
    file: UploadFile = File(...),
) -> dict[str, Any]:
    """Ingest a personal study footprint file for *user_id*.

    The file content is PII-masked, chunked, and embedded into the
    ``persona_student_memory`` ChromaDB collection so subsequent chat
    requests with the same *user_id* receive personalized SOURCE C context.

    Args (multipart/form-data):
        user_id:        Student identifier (hashed before storage).
        footprint_type: study_notes | assignment | preference | behavioral
        file:           Text file (.txt, .md, .py, etc.)

    Returns:
        {"ok": true, "chunks_stored": N, "user_hash": "..."}
    """
    _valid_types = {"study_notes", "assignment", "preference", "behavioral"}
    if footprint_type not in _valid_types:
        raise HTTPException(
            status_code=400,
            detail=f"footprint_type must be one of {sorted(_valid_types)}",
        )

    raw_bytes = await file.read()
    filename_lower = (file.filename or "").lower()

    # File-type extraction: PDF → pdfplumber, DOCX → python-docx, else UTF-8 text
    if filename_lower.endswith(".pdf"):
        try:
            import io
            import pdfplumber  # noqa: PLC0415
            with pdfplumber.open(io.BytesIO(raw_bytes)) as pdf:
                pages = [p.extract_text() or "" for p in pdf.pages]
            content = "\n\n".join(pages)
        except ImportError:
            raise HTTPException(
                status_code=422,
                detail="PDF support requires pdfplumber. Run: pip install pdfplumber",
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Could not parse PDF: {exc}") from exc
    elif filename_lower.endswith(".docx"):
        try:
            import io
            from docx import Document  # noqa: PLC0415
            doc = Document(io.BytesIO(raw_bytes))
            content = "\n\n".join(p.text for p in doc.paragraphs if p.text.strip())
        except ImportError:
            raise HTTPException(
                status_code=422,
                detail="DOCX support requires python-docx. Run: pip install python-docx",
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Could not parse DOCX: {exc}") from exc
    else:
        # Plain text / Markdown / Python / etc.
        try:
            content = raw_bytes.decode("utf-8", errors="replace")
        except Exception as exc:
            raise HTTPException(status_code=400, detail="File must be UTF-8 text.") from exc

    # PII masking
    try:
        from src.utils.masker import PIIMasker
        content = PIIMasker().mask_data(content) or ""
    except Exception as exc:
        logger.info("PIIMasker unavailable during footprint ingestion (%s)", exc)

    if not content.strip():
        raise HTTPException(status_code=400, detail="File is empty after masking.")

    from src.ingestion.footprint_chunker import chunk as do_chunk
    from src.ingestion.footprint_embedder import embed_and_store, make_user_hash

    user_hash = make_user_hash(user_id)
    chunks = do_chunk(content, footprint_type)
    if not chunks:
        return {"ok": True, "chunks_stored": 0, "user_hash": user_hash}

    stored = embed_and_store(user_hash, chunks, footprint_type)
    return {"ok": True, "chunks_stored": stored, "user_hash": user_hash}


@student_agent_router.post("/api/student/agent/note")
async def post_note(req: NoteRequest) -> dict[str, Any]:
    notes_path = _project_root() / "data" / "student_notes.json"
    notes_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        if notes_path.exists():
            existing = json.loads(notes_path.read_text(encoding="utf-8") or "[]")
            if not isinstance(existing, list):
                existing = []
        else:
            existing = []
    except Exception:
        existing = []
    note = {
        "id": f"note-{uuid.uuid4().hex[:10]}",
        "title": req.title.strip(),
        "body": req.body.strip(),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    existing.append(note)
    try:
        notes_path.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as exc:
        logger.warning("Failed to write student note: %s", exc)
        raise HTTPException(status_code=500, detail="Could not persist note.") from exc
    return {"ok": True, "id": note["id"]}


# ── Feedback endpoint ──────────────────────────────────────────────────────────

class FeedbackRequest(BaseModel):
    user_id: str = Field(..., min_length=1)
    message_id: str = Field(default="", description="session_id or stable response ID")
    accepted: bool
    comment: str = Field(default="", max_length=500)


@student_agent_router.post("/api/student/agent/feedback")
async def post_feedback(req: FeedbackRequest) -> dict[str, Any]:
    """Record user accept/reject feedback for the last StudentAgent response.

    Updates ChromaDB metadata (feedback_score) on the most recent personal
    footprint chunks for this user.  Does NOT re-embed — metadata patch only.

    Args (JSON):
        user_id:    Student identifier (hashed before any DB access).
        message_id: Session or response ID (used for log correlation).
        accepted:   True = helpful, False = not helpful.
        comment:    Optional free-text note (not stored raw — only presence logged).

    Returns:
        {"ok": true, "feedback_score_delta": int, "docs_updated": int, "persona_updated": bool}
    """
    from src.ingestion.footprint_embedder import (
        make_user_hash,
        update_feedback_score,
        get_recent_doc_ids,
    )
    from src.ingestion.persona_log import log_feedback

    user_hash = make_user_hash(req.user_id)
    delta = +1 if req.accepted else -2

    # Find the most recent footprint chunks for this user to update
    doc_ids = get_recent_doc_ids(user_hash, n=5)
    docs_updated = update_feedback_score(user_hash, doc_ids, delta) if doc_ids else 0

    # Persona contradiction signal: on rejection, loosen confidence on
    # high-confidence dimensions so the EMA can recalibrate next interaction.
    persona_updated = False
    if not req.accepted and doc_ids:
        try:
            from src.services.api.persona_store import nudge_confidence_down  # noqa: PLC0415
            persona_updated = nudge_confidence_down(user_hash)
        except Exception as exc:
            logger.warning("[FEEDBACK] persona confidence reset failed: %s", exc)

    log_feedback(
        user_hash=user_hash,
        message_id=req.message_id or "unknown",
        accepted=req.accepted,
        docs_updated=docs_updated,
        persona_updated=persona_updated,
        comment=req.comment,
    )

    return {
        "ok": True,
        "feedback_score_delta": delta,
        "docs_updated": docs_updated,
        "persona_updated": persona_updated,
    }
