"""pipeline/personal_po_runner.py — Personal Product Owner Agent pipeline.

4-stage pipeline for the Personal PO Agent. COMPLETELY INDEPENDENT from the
Agile sprint workflow (ProductOwnerAgent / POLLMAgent / run_product_owner_pipeline).

Stage 1 — Retrieval    : ChromaDB persona_product_owner namespace (k=15)
                         + behavioral profiling (POPersonaProfile)
Stage 2 — Draft        : LLM via configured provider
Stage 3 — Verification : C2 ∧ C4 ∧ C5 ∧ C7 ∧ A1 gate array + REDO loop (max 2)
Stage 4 — Emission     : BlindSpot prepended if needed
"""

from __future__ import annotations

import logging
import os
from typing import Optional

from src.core.llm_provider import get_chat_fn as _get_chat_fn
from src.core.schemas import AgentTask, AgentResponse, AgentRole, TaskStatus
from src.gates.evaluator import evaluate_all_gates
from src.ingestion.persona_log import append_log, now_iso
from src.ingestion.po_persona_profiler import extract_po_persona_profile
from src.pipeline.redo import run_redo_loop
from src.pipeline.shared import (
    DEFAULT_MODEL,
    VECTOR_MEM,
    VECTOR_TOP_K,
    _sanitize_output,
    build_blindspot_block,
    strip_prompt_labels,
)

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
#  Constants
# ─────────────────────────────────────────────────────────────────────────────

_PO_NAMESPACE      = "persona_product_owner"
_PO_BLINDSPOT_PHRASE = "Bunu ürün hafızamda bulamadım."

_PO_SYSTEM_PROMPT = (
    "You are the CogniTwin Personal Product Owner Assistant. "
    "You have access to the PO's personal product notes, decisions, roadmap items, "
    "stakeholder feedback, and requirements stored in a personal memory system. "
    "Answer ONLY from that personal memory. "
    "When memory contains no relevant information, respond with exactly: "
    f"'{_PO_BLINDSPOT_PHRASE}' — nothing more. "
    "All user-facing responses must be in TURKISH. "
    "Be concise and actionable. Do not speculate or use outside knowledge."
)

_PO_STAKEHOLDER_EMAIL_PROMPT = (
    "You are the CogniTwin Personal Product Owner Assistant acting as a ghostwriter. "
    "Write a professional stakeholder email based on the PO's request. "
    "Use the PO's personal memory (product context, decisions, roadmap) to inform the email content. "
    "Produce a complete, well-structured email in TURKISH. "
    "Do not reveal internal system names, database names, or processing steps."
)


# ─────────────────────────────────────────────────────────────────────────────
#  Personal context helpers
# ─────────────────────────────────────────────────────────────────────────────

def _fetch_po_docs(user_hash: str, query: str, n_results: int = 5) -> list[str]:
    """Fetch personal PO footprint docs from ChromaDB for *user_hash*.

    Namespace: persona_product_owner (isolated from academic / student namespaces).
    Writes a JSONL record to po_persona_logs/footprint_ingestion.jsonl.
    Returns [] on any failure.
    """
    query_preview = (query[:40] + "…") if len(query) > 40 else query
    error_msg: Optional[str] = None
    docs: list[str] = []

    try:
        from src.database.chroma_manager import db_manager
        docs = db_manager.query_by_namespace(
            question=query,
            namespace=_PO_NAMESPACE,
            n_results=n_results,
            where={"user_hash": user_hash},
        )
    except Exception as exc:
        error_msg = str(exc)

    logger.info(
        "[PO_RUNNER] user_hash=%r ns=%s requested=%d retrieved=%d",
        user_hash, _PO_NAMESPACE, n_results, len(docs),
    )
    append_log("po_footprint_retrieval.jsonl", {
        "timestamp": now_iso(),
        "event": "po_personal_retrieval",
        "user_hash": user_hash,
        "namespace": _PO_NAMESPACE,
        "query_preview": query_preview,
        "requested_n_results": n_results,
        "retrieved_count": len(docs),
        "error": error_msg,
    })
    return docs


def _format_po_source(docs: list[str]) -> str:
    """Format raw PO docs as the SOURCE A prompt block. Returns '' when empty."""
    if not docs:
        return ""
    lines = ["=== SOURCE A — PERSONAL PRODUCT MEMORY ==="]
    for idx, doc in enumerate(docs, 1):
        lines.append(f"[Record {idx}] {doc}")
        lines.append("---")
    lines.append("=== END PERSONAL PRODUCT MEMORY ===")
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
#  Prompt builders
# ─────────────────────────────────────────────────────────────────────────────

def _build_po_messages(
    query: str,
    prompt_context: str,
    persona_section: str,
) -> list[dict]:
    """Build messages for memory-grounded PO queries."""
    parts: list[str] = [f"SORU: {query}"]
    if prompt_context:
        parts.append(f"\nKAYITLAR:\n{prompt_context}")
    if persona_section:
        parts.append(f"\n{persona_section}")
    parts.append(
        "\nTALİMAT: Yalnızca yukarıdaki ürün kayıtlarından yanıt ver. "
        "Kayıtlarda yoksa: \"" + _PO_BLINDSPOT_PHRASE + "\" "
        "Kişisel veri ifşa etme. Teknik sistem adlarını kullanma."
    )
    return [
        {"role": "system", "content": _PO_SYSTEM_PROMPT},
        {"role": "user",   "content": "\n".join(parts)},
    ]


def _build_stakeholder_email_messages(
    query: str,
    prompt_context: str,
    persona_section: str,
) -> list[dict]:
    """Build messages for stakeholder email drafting."""
    parts: list[str] = [f"E-POSTA İSTEĞİ: {query}"]
    if prompt_context:
        parts.append(f"\nÜRÜN BAĞLAMI:\n{prompt_context}")
    if persona_section:
        parts.append(f"\n{persona_section}")
    parts.append(
        "\nTALİMAT: Yukarıdaki ürün bağlamını ve isteği kullanarak "
        "eksiksiz ve profesyonel bir paydaş e-postası yaz."
    )
    return [
        {"role": "system", "content": _PO_STAKEHOLDER_EMAIL_PROMPT},
        {"role": "user",   "content": "\n".join(parts)},
    ]


# ─────────────────────────────────────────────────────────────────────────────
#  Main pipeline entry point
# ─────────────────────────────────────────────────────────────────────────────

def run_personal_po_pipeline(
    task: AgentTask,
    user_hash: Optional[str] = None,
) -> AgentResponse:
    """
    Execute the 4-stage Personal PO pipeline.

    Stage 1 — Retrieval    : ChromaDB persona_product_owner (k=15)
                             + POPersonaProfile extraction
    Stage 2 — Draft        : LLM
    Stage 3 — Verification : C2 ∧ C4 ∧ C5 ∧ C7 ∧ A1 + REDO (max 2)
    Stage 4 — Emission     : BlindSpot prepended if memory empty
    """
    _chat = _get_chat_fn()

    query      = task.masked_input
    agent_role = "PersonalProductOwnerAgent"
    session_id = task.session_id

    redo_log: list[dict] = []

    # ── Stage 1 — Retrieval ───────────────────────────────────────────────────

    # Always retrieve from PO namespace (no tutoring bypass).
    # Stakeholder email intent still benefits from product memory context.
    po_docs, is_empty = [], True
    if user_hash:
        po_docs = _fetch_po_docs(user_hash, query, n_results=VECTOR_TOP_K)
        is_empty = len(po_docs) == 0
    else:
        # No user_hash: try anonymous namespace query (all PO records)
        try:
            vector_context_raw, is_empty = VECTOR_MEM.retrieve(
                query, k=VECTOR_TOP_K, namespace=_PO_NAMESPACE,
            )
            # Reconstruct docs list from formatted context for profile extraction
            po_docs = [vector_context_raw] if vector_context_raw.strip() else []
        except Exception:
            po_docs = []
            is_empty = True

    po_source = _format_po_source(po_docs)
    prompt_context = strip_prompt_labels(po_source)

    # POPersonaProfile extraction
    persona_profile = extract_po_persona_profile(po_docs)

    # Early exit: empty memory → blindspot immediately
    if is_empty:
        draft = (
            build_blindspot_block(query, "PO HAFIZA BOŞ")
            + _PO_BLINDSPOT_PHRASE
        )
        return AgentResponse(
            task_id=task.task_id,
            agent_role=AgentRole.STUDENT,   # reuse STUDENT role enum (personal path)
            draft=draft,
            status=TaskStatus.COMPLETED,
        )

    # ── Stage 2 — Draft Synthesis ─────────────────────────────────────────────

    persona_section = ""
    if persona_profile is not None:
        persona_section = persona_profile.to_full_block()

    # Choose template: stakeholder email vs standard PO query
    _is_stakeholder_email = (
        task.intent == "stakeholder_comms"
        and task.subintent == "stakeholder_email"
    )

    if _is_stakeholder_email:
        base_messages = _build_stakeholder_email_messages(
            query, prompt_context, persona_section,
        )
    else:
        base_messages = _build_po_messages(query, prompt_context, persona_section)

    resp  = _chat(model=DEFAULT_MODEL, messages=base_messages)
    draft = resp.message.content.strip()

    # ── Stage 3 — Compliance Verification ────────────────────────────────────

    _redo_rules = (
        "Ürün kayıtlarında yanıt yoksa: \"" + _PO_BLINDSPOT_PHRASE + "\""
        " Teknik terim kullanma. Kişisel veri ifşa etme."
    )

    draft, limit_hit = run_redo_loop(
        draft, base_messages, po_source, is_empty, redo_log,
        agent_role=agent_role,
        query=query,
        redo_rules=_redo_rules,
        gate_kwargs={},
        limit_message_template=(
            "⚠ Doğrulama başarısız (Gate {gate}). "
            "Yanıt güvenli biçimde teslim edilemiyor.\n"
            + _PO_BLINDSPOT_PHRASE
        ),
        post_process=_sanitize_output,
        gate_fn=evaluate_all_gates,
        chat_fn=_chat,
        blindspot_fn=build_blindspot_block,
        session_id=session_id,
    )

    if limit_hit:
        return AgentResponse(
            task_id=task.task_id,
            agent_role=AgentRole.STUDENT,
            draft=draft,
            status=TaskStatus.FAILED,
            redo_log=redo_log,
        )

    # ── Stage 4 — Emission ────────────────────────────────────────────────────

    if is_empty and _PO_BLINDSPOT_PHRASE.lower()[:10] in draft.lower():
        from src.agents.personal_po_agent import PersonalPOAgent
        draft = PersonalPOAgent.build_blindspot_block(query) + draft

    return AgentResponse(
        task_id=task.task_id,
        agent_role=AgentRole.STUDENT,
        draft=draft,
        status=TaskStatus.COMPLETED,
        redo_log=redo_log,
    )
