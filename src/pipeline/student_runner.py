"""pipeline/student_runner.py — 4-stage ZT4SWE student pipeline.

Extracted from src/services/api/pipeline.py (run_pipeline).
pipeline.py re-imports and re-exports run_pipeline for backward compat.
"""

from __future__ import annotations

import logging
from typing import Optional

from src.core.llm_provider import get_chat_fn as _get_chat_fn

logger = logging.getLogger(__name__)

from src.core.schemas import AgentTask, AgentResponse, AgentRole, TaskStatus
from src.gates.evaluator import evaluate_all_gates, evaluate_all_gates_rich
from src.observability.gate_metrics import record_gate_metrics
from src.ingestion.persona_log import append_log, now_iso
from src.ingestion.persona_profiler import extract_persona_profile
from src.pipeline.redo import run_redo_loop
from src.pipeline.shared import (
    DEFAULT_MODEL,
    VECTOR_MEM,
    VECTOR_TOP_K,
    SYSTEM_PROMPT,           # backward-compat alias (= SYSTEM_PROMPT_MEMORY)
    SYSTEM_PROMPT_MEMORY,
    SYSTEM_PROMPT_TUTORING,
    ACTIVE_SYSTEM_PROMPT_MEMORY,
    ACTIVE_SYSTEM_PROMPT_TUTORING,
    ACTIVE_SYSTEM_PROMPT_EMAIL,
    STUDENT_RESPONSE_LANGUAGE,
    BLINDSPOT_TRIGGERS,
    _sanitize_output,
    build_ontology_context,
    build_blindspot_block,
    build_query_aware_ontology_context,
    strip_prompt_labels,
)


# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------

# Subintents that should answer from LLM training knowledge even when
# retrieval is empty — memory gates the *grounding quality* of these
# answers, not whether an answer is generated at all.
_TUTORING_SUBINTENTS: frozenset[str] = frozenset({
    "concept_explanation",
    "coding_question",
})


# ---------------------------------------------------------------------------
# Personal context helpers
# ---------------------------------------------------------------------------

def _fetch_personal_docs(user_hash: str, query: str, n_results: int = 5) -> list[str]:
    """Fetch raw personal footprint docs from ChromaDB for *user_hash*.

    Writes a JSONL record to personal_retrieval.jsonl regardless of outcome.
    Returns [] on any failure so callers never need to guard.
    """
    query_preview = (query[:40] + "…") if len(query) > 40 else query
    error_msg: Optional[str] = None
    docs: list[str] = []

    try:
        from src.database.chroma_manager import db_manager
        docs = db_manager.query_by_namespace(
            question=query,
            namespace="persona_student",
            n_results=n_results,
            where={"user_hash": user_hash},
        )
    except Exception as exc:
        error_msg = str(exc)

    logger.info(
        "[PERSONAL] user_hash=%r ns=persona_student requested=%d retrieved=%d",
        user_hash, n_results, len(docs),
    )
    append_log("personal_retrieval.jsonl", {
        "timestamp": now_iso(),
        "event": "personal_retrieval",
        "user_hash": user_hash,
        "namespace": "persona_student",
        "query_preview": query_preview,
        "requested_n_results": n_results,
        "retrieved_count": len(docs),
        "used_in_prompt": len(docs) > 0,
        "error": error_msg,
    })
    return docs


def _format_source_c(docs: list[str]) -> str:
    """Format raw docs as the SOURCE C prompt block.  Returns '' when empty."""
    if not docs:
        return ""
    lines = ["=== SOURCE C — PERSONAL STUDY PROFILE ==="]
    for idx, doc in enumerate(docs, 1):
        lines.append(f"[Profile {idx}] {doc}")
        lines.append("---")
    lines.append("=== END PERSONAL STUDY PROFILE ===")
    return "\n".join(lines)


def _retrieve_personal_context(user_hash: str, query: str, n_results: int = 5) -> str:
    """Backward-compatible wrapper: fetch docs and format as SOURCE C block.

    Existing tests and the legacy route handler call this function and expect
    a plain string (empty or a SOURCE C block).  New code should call
    _fetch_personal_docs() directly and use extract_persona_profile() for
    the behavioral steering layer.
    """
    return _format_source_c(_fetch_personal_docs(user_hash, query, n_results))


# ---------------------------------------------------------------------------
# Prompt builders (P6) — separate templates per query type
# ---------------------------------------------------------------------------

def _history_turns(history: Optional[list[dict]]) -> list[dict]:
    """Normalise prior conversation turns for splicing into base_messages.

    Accepts the [{role, content}, …] shape from conversation_store and keeps
    only well-formed user/assistant turns.  Returns [] when history is absent
    so callers can unconditionally concatenate.
    """
    if not history:
        return []
    out: list[dict] = []
    for turn in history:
        role = turn.get("role")
        content = (turn.get("content") or "").strip()
        if role in ("user", "assistant") and content:
            out.append({"role": role, "content": content})
    return out


def _build_memory_messages(
    query: str,
    prompt_context: str,
    ontology_context: str,
    personal_section: str,
    history: Optional[list[dict]] = None,
) -> list[dict]:
    """Build base_messages for memory-grounded queries (planning, records, deadlines).

    Uses ACTIVE_SYSTEM_PROMPT_MEMORY — selected at import time from
    STUDENT_RESPONSE_LANGUAGE env var (tr=Turkish, en=English).
    prompt_context must already have diagnostic labels stripped (via
    strip_prompt_labels) so the LLM only sees raw document content.
    """
    _lang = STUDENT_RESPONSE_LANGUAGE
    parts: list[str] = [f"QUERY: {query}" if _lang == "en" else f"SORU: {query}"]
    if prompt_context:
        label = "RECORDS" if _lang == "en" else "KAYITLAR"
        parts.append(f"\n{label}:\n{prompt_context}")
    if ontology_context:
        label = "ONTOLOGY" if _lang == "en" else "ONTOLOJİ"
        parts.append(f"\n{label}:\n{ontology_context}")
    if personal_section:
        parts.append(f"\n{personal_section}")
    if _lang == "en":
        parts.append(
            "\nINSTRUCTION: Answer only from the records above. "
            "If not found: \"I couldn't find this in my memory.\" "
            "Do not reveal personal data. "
            "Earlier conversation turns are context only — do not invent facts from them. "
            "If using ontology, start with 'According to the academic structure…'."
        )
    else:
        parts.append(
            "\nTALİMAT: Yalnızca yukarıdaki kayıtlardan yanıt ver. "
            "Kayıtlarda yoksa: \"Bunu hafızamda bulamadım.\" "
            "Kişisel veri ifşa etme. "
            "Önceki konuşma turları yalnızca bağlamdır — onlardan olgu uydurma. "
            "Ontoloji verisini kullanıyorsan 'Akademik yapıya göre…' ile başla."
        )
    return [
        {"role": "system", "content": ACTIVE_SYSTEM_PROMPT_MEMORY},
        *_history_turns(history),
        {"role": "user",   "content": "\n".join(parts)},
    ]


def _build_tutoring_messages(
    query: str,
    personal_section: str,
    history: Optional[list[dict]] = None,
) -> list[dict]:
    """Build base_messages for tutoring queries (concept explanations, code examples).

    Uses ACTIVE_SYSTEM_PROMPT_TUTORING — selected at import time from
    STUDENT_RESPONSE_LANGUAGE env var.  No retrieval context is injected — the
    LLM answers from training knowledge.  personal_section (persona profile) is
    included when present so behavioral steering (answer style, depth) still works.
    """
    _lang = STUDENT_RESPONSE_LANGUAGE
    parts: list[str] = [f"QUERY: {query}" if _lang == "en" else f"SORU: {query}"]
    if personal_section:
        parts.append(f"\n{personal_section}")
    if _lang == "en":
        parts.append(
            "\nINSTRUCTION: Answer this question from your training knowledge. "
            "Give a clear, concise, educational response in English. "
            "Do not reveal personal data."
        )
    else:
        parts.append(
            "\nTALİMAT: Bu soruyu eğitim bilginle yanıtla. "
            "Türkçe, öz ve öğretici bir yanıt ver. "
            "Kişisel veri ifşa etme."
        )
    return [
        {"role": "system", "content": ACTIVE_SYSTEM_PROMPT_TUTORING},
        *_history_turns(history),
        {"role": "user",   "content": "\n".join(parts)},
    ]


def _build_email_messages(
    query: str,
    personal_section: str,
    history: Optional[list[dict]] = None,
) -> list[dict]:
    """Build base_messages for email_draft queries.

    Uses ACTIVE_SYSTEM_PROMPT_EMAIL — a ghostwriter prompt that tells the LLM
    to WRITE A NEW email from scratch.  No retrieval context is injected
    because academic records are irrelevant to email composition.
    The personal_section (persona profile) is included for tone/style steering
    when a user_hash is present.
    """
    _lang = STUDENT_RESPONSE_LANGUAGE
    parts: list[str] = [f"EMAIL REQUEST: {query}" if _lang == "en" else f"E-POSTA İSTEĞİ: {query}"]
    if personal_section:
        parts.append(f"\n{personal_section}")
    if _lang == "en":
        parts.append(
            "\nINSTRUCTION: Compose a new, complete email based on the request above. "
            "Do not search for existing emails. Write from scratch."
        )
    else:
        parts.append(
            "\nTALİMAT: Yukarıdaki isteğe göre yeni ve eksiksiz bir e-posta yaz. "
            "Mevcut e-posta arama. Sıfırdan oluştur."
        )
    return [
        {"role": "system", "content": ACTIVE_SYSTEM_PROMPT_EMAIL},
        *_history_turns(history),
        {"role": "user",   "content": "\n".join(parts)},
    ]


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def run_pipeline(
    task: AgentTask,
    user_hash: Optional[str] = None,
    history: Optional[list[dict]] = None,
) -> AgentResponse:
    """
    Execute the 4-stage ZT4SWE verification pipeline.

    Stage 1 — Retrieval & Grounding  : ChromaDB (k=15) + ontology context
                                       + personal footprints (SOURCE C)
                                       + behavioral profiling (PERSONA PROFILE)
    Stage 2 — Draft Synthesis        : LLM via Ollama llama3.2
    Stage 3 — Compliance Verification: C1–C8 gate array + REDO loop (max 2)
    Stage 4 — Emission               : BlindSpot prepended if needed

    redo_log is per-request (thread-safe — no shared mutable state).
    """
    _chat = _get_chat_fn()   # provider selected by LLM_PROVIDER env var

    query      = task.masked_input
    agent_role = task.role.value
    session_id = task.session_id

    redo_log: list[dict] = []

    # ── Stage 1 — Retrieval & Grounding ──────────────────────────────────────

    # P7: email_draft queries don't benefit from academic namespace retrieval.
    # Personal footprints (persona_student) are still fetched for persona steering.
    _is_email = task.intent == "email_draft"

    if _is_email:
        # Skip academic retrieval; email composition is not grounded in
        # course/assignment records — those would only contaminate the prompt.
        vector_context = ""
        is_empty       = True
    else:
        # namespace="academic" isolates student queries from developer/agile data.
        vector_context, is_empty = VECTOR_MEM.retrieve(
            query, k=VECTOR_TOP_K, namespace="academic",
        )

    logger.debug("[STUDENT_RUNNER] vector_retrieve: is_empty=%s, query=%r…", is_empty, query[:60])

    # P2: Build a clean prompt copy of the vector context — no diagnostic
    # headers, no [Result N] markers, no (relevance=XX%) annotations.
    # The gate copy (vector_context, full format) is kept for C2 overlap checks.
    prompt_context = strip_prompt_labels(vector_context)

    # Query-aware ontology: suppress exam→course triples for generic queries
    # (e.g. "teach me C pointers") to avoid contaminating the LLM prompt with
    # stale course codes.  Full ontology is returned when the query contains a
    # course code or exam keyword.
    ontology_context = build_query_aware_ontology_context(query)

    # Personal footprint context (SOURCE C + PERSONA PROFILE)
    # Fetch raw docs once; derive both the SOURCE C block and the behavioral
    # profile from the same result — no second DB round-trip.
    personal_docs    = _fetch_personal_docs(user_hash, query) if user_hash else []
    personal_context = _format_source_c(personal_docs)
    # Fresh extraction still runs so the route handler can update the store.
    # For the LLM prompt, prefer the stored profile (cross-session stability).
    _fresh_persona = extract_persona_profile(personal_docs)  # None when no docs
    if user_hash:
        try:
            from src.services.api.persona_store import (
                get_or_create_persona,
                stored_to_persona_profile,
            )
            _stored_row = get_or_create_persona(user_hash)
            # First-ever interaction (interaction_count == 0): the stored row
            # holds only defaults — prefer the fresh extraction for the LLM
            # prompt so behavioural steering is accurate from session 1.
            # Repeat visitors (count > 0): use the stored (EMA-reinforced)
            # profile for cross-session stability.
            if _stored_row["interaction_count"] == 0 and _fresh_persona is not None:
                persona_profile = _fresh_persona
            else:
                persona_profile = stored_to_persona_profile(_stored_row)
        except Exception as _pstore_exc:
            logger.warning(
                "persona_store unavailable, falling back to fresh extraction: %s",
                _pstore_exc,
            )
            persona_profile = _fresh_persona
    else:
        persona_profile = _fresh_persona

    # Skip to blindspot only when BOTH shared and personal memory are empty
    # AND the query is NOT a tutoring request.  Concept and coding questions
    # fall through to the LLM so the student gets a real explanation rather
    # than a "not found" disclosure.
    if is_empty and not personal_context and task.subintent not in _TUTORING_SUBINTENTS:
        draft = (
            build_blindspot_block(query, "VEKTÖR HAFIZA BOŞ")
            + "Bunu hafızamda bulamadım."
        )
        return AgentResponse(
            task_id=task.task_id,
            agent_role=task.role,
            draft=draft,
            status=TaskStatus.COMPLETED,
        )

    # ── Stage 2 — Draft Synthesis ─────────────────────────────────────────────
    # Build the personal context section: SOURCE C + PERSONA PROFILE block.
    # The profile block contains both the structured profile and explicit
    # adaptation instructions, making behavioral steering deterministic.
    personal_section = ""
    if personal_context:
        personal_section = f"\n{personal_context}\n"
    if persona_profile is not None:
        personal_section += f"\n{persona_profile.to_full_block()}\n"

    # P6: Choose the appropriate prompt template based on query type.
    #
    # email_draft  → _build_email_messages (ghostwriter prompt; never retrieval)
    # tutoring     → _build_tutoring_messages (LLM knowledge; concept/coding only)
    #                Conditions: retrieval empty AND subintent in _TUTORING_SUBINTENTS
    #                            AND intent is NOT course_memory
    #                (course_memory is always memory-grounded even when retrieval
    #                 returns 0 results — the LLM must report "nothing found" from
    #                 the memory path, not generate from training knowledge.)
    # all others   → _build_memory_messages (grounded on retrieved records)
    _is_tutoring = (
        is_empty
        and task.subintent in _TUTORING_SUBINTENTS
        and task.intent != "course_memory"   # Bug 2 fix: memory queries never skip to LLM knowledge
    )

    if _is_email:
        base_messages = _build_email_messages(query, personal_section, history)
    elif _is_tutoring:
        base_messages = _build_tutoring_messages(query, personal_section, history)
    else:
        base_messages = _build_memory_messages(
            query, prompt_context, ontology_context, personal_section, history,
        )

    resp  = _chat(model=DEFAULT_MODEL, messages=base_messages)
    draft = resp.message.content.strip()

    # Combined context for grounding checks: academic + personal footprints.
    # Gates receive the full vector_context (with diagnostic labels) because
    # the C2 overlap checker relies on word-boundary matching across the block.
    combined_context = vector_context
    if personal_context:
        combined_context = vector_context + "\n" + personal_context

    # ── Stage 3 — Compliance Verification ────────────────────────────────────
    # REDO rules vary by path:
    #   email_draft  → tell the LLM to rewrite the email (not look up records)
    #   tutoring     → tell the LLM to answer from training knowledge (not "bulamadım")
    #   memory/other → enforce strict grounding ("kayıtlarda yoksa bulamadım")
    if _is_email:
        _redo_rules = (
            "Compose a complete, polite email based on the student's request. "
            "Do NOT say you cannot find records — write the email from scratch."
        )
    elif task.subintent in _TUTORING_SUBINTENTS:
        _redo_rules = (
            "Answer the conceptual/coding question from training knowledge. "
            "Do NOT say 'Bunu hafızamda bulamadım.' — give the actual answer."
        )
    else:
        _redo_rules = (
            "Kayıtlarda yanıt yoksa: \"Bunu hafızamda bulamadım.\""
        )
    combined_is_empty = is_empty and not personal_context
    draft, limit_hit = run_redo_loop(
        draft, base_messages, combined_context, combined_is_empty, redo_log,
        agent_role=agent_role,
        query=query,
        redo_rules=_redo_rules,
        gate_kwargs={"subintent": task.subintent, "ontology_context": ontology_context},
        limit_message_template=(
            # No internal gate codes in user-facing text — {gate} is intentionally
            # not referenced so terms like "C_STAB" never reach the student.
            "Bu soruya şu an güvenilir bir yanıt üretemedim. "
            "Lütfen soruyu biraz farklı ifade ederek tekrar dener misin?"
        ),
        # P4: sanitize each REDO draft before re-evaluation so vector memory
        # headers accumulated across attempts never reach the next gate check.
        post_process=_sanitize_output,
        gate_fn=evaluate_all_gates,
        chat_fn=_chat,
        blindspot_fn=build_blindspot_block,
        session_id=session_id,
    )
    if limit_hit:
        return AgentResponse(
            task_id=task.task_id,
            agent_role=task.role,
            draft=draft,
            status=TaskStatus.FAILED,
            redo_log=redo_log,
        )

    # ── Metrics — one rich snapshot of the final draft ───────────────────────
    # The REDO loop uses evaluate_all_gates for its decisions; we re-evaluate
    # once here with the rich variant to capture avg_confidence + per-gate pass
    # for observability.  Failure must never affect the response.
    try:
        _rich = evaluate_all_gates_rich(
            draft, combined_context, combined_is_empty, agent_role, redo_log,
            subintent=task.subintent, ontology_context=ontology_context,
        )
        record_gate_metrics(
            agent_role=agent_role,
            intent=task.intent or "",
            subintent=task.subintent or "",
            gate_report=_rich,
            redo_count=len(redo_log),
            blindspot=is_empty,
            session_id=session_id,
        )
    except Exception as _metrics_exc:  # pragma: no cover - defensive
        logger.info("gate metrics snapshot failed: %s", _metrics_exc)

    # ── Stage 4 — Emission ────────────────────────────────────────────────────
    # Only prepend a blindspot block when retrieval was genuinely empty.
    # Checking draft text alone is wrong: the LLM may say "Bunu hafızamda
    # bulamadım" for a sub-topic it couldn't resolve even though memory docs
    # *were* retrieved, which should not produce the blindspot wrapper.
    if is_empty and BLINDSPOT_TRIGGERS.search(draft):
        draft = build_blindspot_block(query) + draft

    return AgentResponse(
        task_id=task.task_id,
        agent_role=task.role,
        draft=draft,
        status=TaskStatus.COMPLETED,
        redo_log=redo_log,
    )
