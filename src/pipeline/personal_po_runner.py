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

def _build_where_filter(
    user_hash: Optional[str],
    project_id: Optional[str],
) -> Optional[dict]:
    """Compose a ChromaDB ``where`` filter from optional user_hash / project_id.

    Returns None when neither is set (retrieve all docs in namespace).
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


def _fetch_po_docs(
    query: str,
    n_results: int = 5,
    user_hash: Optional[str] = None,
    project_id: Optional[str] = None,
) -> list[str]:
    """Fetch personal PO footprint docs from ChromaDB.

    Filters by user_hash and/or project_id when provided.
    When neither is set, retrieves all docs in the namespace (anonymous / single-user mode).
    Writes a JSONL audit record. Returns [] on any failure.
    """
    query_preview = (query[:40] + "…") if len(query) > 40 else query
    error_msg: Optional[str] = None
    docs: list[str] = []

    where_filter = _build_where_filter(user_hash, project_id)

    try:
        from src.database.chroma_manager import db_manager
        kwargs: dict = {
            "question":  query,
            "namespace": _PO_NAMESPACE,
            "n_results": n_results,
        }
        if where_filter:
            kwargs["where"] = where_filter
        docs = db_manager.query_by_namespace(**kwargs)
    except Exception as exc:
        error_msg = str(exc)

    logger.info(
        "[PO_RUNNER] user_hash=%r project_id=%r ns=%s requested=%d retrieved=%d",
        user_hash, project_id, _PO_NAMESPACE, n_results, len(docs),
    )
    append_log("po_footprint_retrieval.jsonl", {
        "timestamp": now_iso(),
        "event": "po_personal_retrieval",
        "user_hash": user_hash,
        "project_id": project_id,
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
    project_id: Optional[str] = None,
) -> AgentResponse:
    """
    Execute the 4-stage Personal PO pipeline.

    Stage 1 — Retrieval    : ChromaDB persona_product_owner (k=15)
                             + POPersonaProfile extraction
    Stage 2 — Draft        : LLM
    Stage 3 — Verification : C2 ∧ C4 ∧ C5 ∧ C7 ∧ A1 + REDO (max 2)
    Stage 4 — Emission     : BlindSpot prepended if memory empty

    Args:
        user_hash:  SHA-256[:16] of user_id (None = anonymous / single-user mode)
        project_id: Slugified project key (None = all projects in namespace)
    """
    _chat = _get_chat_fn()

    query      = task.masked_input
    agent_role = "PersonalProductOwnerAgent"
    session_id = task.session_id

    redo_log: list[dict] = []

    # ── Stage 1 — Retrieval ───────────────────────────────────────────────────

    # Always retrieve from PO namespace (no tutoring bypass).
    # Stakeholder email intent still benefits from product memory context.
    po_docs = _fetch_po_docs(
        query,
        n_results=VECTOR_TOP_K,
        user_hash=user_hash,
        project_id=project_id,
    )
    is_empty = len(po_docs) == 0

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

    # Inject PO ontology context (MoSCoW, roadmap tiers, story format)
    from src.ontology.loader import build_po_ontology_context as _po_onto
    onto_context = _po_onto()

    # schema is populated in the template path (else branch below).
    # Initialised here so Stage 3 can reference it regardless of which
    # branch was taken (email path leaves it None).
    schema = None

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
        from src.ontology.po_template_engine import (
            detect_po_concept,
            get_artifact_schema,
            build_constrained_messages as _build_constrained,
        )
        concept = detect_po_concept(query)
        schema  = get_artifact_schema(concept) if concept else None
        if schema:
            base_messages = _build_constrained(
                query, schema, prompt_context, persona_section, _PO_SYSTEM_PROMPT,
            )
        else:
            onto_section = f"\n{onto_context}" if "[PO-ONTOLOGY: unavailable]" not in onto_context else ""
            base_messages = _build_po_messages(query, prompt_context, persona_section + onto_section)

    resp  = _chat(model=DEFAULT_MODEL, messages=base_messages)
    draft = resp.message.content.strip()

    # ── Stage 3 — Compliance Verification ────────────────────────────────────

    if schema is not None:
        # Template mode: REDO must fill every required section.
        # Blindspot phrase is wrong here — memory exists, the template
        # provides the structure. Invalid field values must be silently
        # replaced with the nearest ontology-valid value.
        # The story-format rule is stated explicitly so C3_PO passes:
        # "Kullanıcı Cümlesi" must contain "Bir [ROL] olarak…" even
        # when the feature name is unknown — use a generic placeholder.
        _section_list = ", ".join(schema.required_sections)
        _redo_rules = (
            f"Şablonu eksiksiz doldur. Zorunlu bölümler: {_section_list}. "
            "Kullanıcı Cümlesi bölümünü MUTLAKA "
            "'Bir [ROL] olarak, [HEDEF] yapmak istiyorum, böylece [FAYDA] sağlarım.' "
            "formatıyla yaz; özellik adı bilinmiyorsa ürün hafızasından uygun bir yer tutucu seç. "
            "Geçersiz değerleri sessizce düzelt: "
            "Story Points için en yakın Fibonacci değerini (1,2,3,5,8,13) kullan, "
            "MoSCoW önceliği için yalnızca Must/Should/Could/Won't seç. "
            "Teknik terim ve kişisel veri kullanma."
        )
    else:
        _redo_rules = (
            "Ürün kayıtlarında yanıt yoksa: \"" + _PO_BLINDSPOT_PHRASE + "\""
            " Teknik terim kullanma. Kişisel veri ifşa etme."
        )

    _gate_kwargs = (
        {"schema_sections": schema.required_sections}
        if schema is not None else {}
    )

    draft, limit_hit = run_redo_loop(
        draft, base_messages, po_source, is_empty, redo_log,
        agent_role=agent_role,
        query=query,
        redo_rules=_redo_rules,
        gate_kwargs=_gate_kwargs,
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
    elif not is_empty:
        # Memory has content — strip any spurious blindspot phrase the LLM
        # may have appended (Claude tends to add it as a "safety hedge" even
        # when it has already answered from memory).
        # Only strip when something substantive remains; if the draft IS the
        # blindspot phrase (LLM legitimately could not answer), keep it.
        stripped = draft.replace(_PO_BLINDSPOT_PHRASE, "").rstrip()
        if stripped:
            draft = stripped

    return AgentResponse(
        task_id=task.task_id,
        agent_role=AgentRole.STUDENT,
        draft=draft,
        status=TaskStatus.COMPLETED,
        redo_log=redo_log,
    )
