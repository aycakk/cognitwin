"""pipeline/shared.py — shared infrastructure for both pipeline runners.

Contains the singletons, constants, and utility functions needed by
both student_runner.py and developer_runner.py. Extracted from
src/services/api/pipeline.py so those runner modules can import
without creating a circular dependency back into pipeline.py.

Exported names used by pipeline.py and main_cli.py are re-imported
in pipeline.py at module level to preserve all existing call-sites.
"""

from __future__ import annotations

import logging
import os
import re

from src.core.llm_provider import get_chat_fn as _get_chat_fn, get_agile_chat_fn as _get_agile_chat_fn

# Provider-agnostic chat callable — selected by LLM_PROVIDER env var.
# Falls back to ollama if provider is not configured.
def chat(model: str, messages: list, **kwargs):  # type: ignore[override]
    return _get_chat_fn()(model=model, messages=messages, **kwargs)

# Agile-specific chat callable — selected by AGILE_LLM_PROVIDER env var.
# Falls back to LLM_PROVIDER when not set.  Used by all Agile team agents.
def agile_chat(model: str, messages: list, **kwargs):  # type: ignore[override]
    return _get_agile_chat_fn()(model=model, messages=messages, **kwargs)

logger = logging.getLogger(__name__)

from src.core.llm_config import DEFAULT_MODEL  # noqa: F401 (re-exported)
from src.database.chroma_manager import db_manager
from src.ontology.loader import _get_ontology_graph, _sparql

# ─────────────────────────────────────────────────────────────────────────────
#  CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────

# DEFAULT_MODEL is re-exported above from src.core.llm_config so existing
# imports (`from src.pipeline.shared import DEFAULT_MODEL`) continue to work.
# New code should prefer importing directly from src.core.llm_config to avoid
# pulling the ollama client at import time.

VECTOR_TOP_K = 15

# Maximum cosine/L2 distance for a retrieved chunk to be included in the
# LLM prompt.  ChromaDB's default embedder uses cosine distance in [0, 2]:
#   0.0  = identical vectors
#   1.0  = orthogonal (unrelated)
#   2.0  = opposite
# 0.85 corresponds to cosine similarity ≈ 0.575 — keeps topically related
# content, rejects clearly off-topic chunks (e.g. OR701 exam records when
# user asks about C pointers).  Raise toward 1.0 if relevant content is
# being filtered; lower toward 0.7 for stricter relevance.
VECTOR_MAX_DISTANCE: float = 0.85

# Exclude only the agent's own previous responses from academic retrieval.
#
# IMPORTANT — why this is a Python text check and not a ChromaDB `where` filter:
# The old filter was {"source": {"$ne": "live"}}. But source="live" is shared by
# TWO very different document kinds:
#   • kind="academic_task"/origin="gmail_sync"  → REAL academic data (assignments,
#     exams synced from Gmail). These MUST be retrievable.
#   • kind="chat_turn"/origin="student_agent_chat" → previous agent answers echoed
#     back into memory. These are the pollution we actually want to drop.
# Excluding all source="live" therefore hid the entire Gmail-synced knowledge
# base (130+ records), so every query fell through to "Bunu hafızamda bulamadım."
# A ChromaDB $ne on kind/origin would also wrongly drop docs that simply lack
# that metadata field, so we filter in Python on the agent-echo text marker,
# which every chat_turn footprint carries verbatim.
_AGENT_ECHO_PREFIX = "student created"


def _is_agent_echo(doc: str) -> bool:
    """True for the agent's own previous-response footprints (retrieval pollution)."""
    return doc.lstrip().lower().startswith(_AGENT_ECHO_PREFIX)

BLINDSPOT_TRIGGERS = re.compile(
    r"hafızamda\s+bulamadım|bilmiyorum|emin\s+değilim|kayıt\s+yok",
    re.I,
)

# Strip internal retrieval labels that must never leak to end users
_LABEL_RE = re.compile(
    r"\[Result\s+\d+\]\s*"
    r"|=== VECTOR MEMORY.*?===\s*"
    r"|=== END VECTOR MEMORY ===\s*"
    r"|=== ONTOLOGY CONTEXT ===\s*"
    r"|=== END ONTOLOGY CONTEXT ===\s*",
    re.I,
)

# ── Student Agent system prompts ──────────────────────────────────────────────
# Two behavioral variants.  Neither names internal gate codes, architecture
# components, or prohibition labels — those are system-only metadata and must
# never be model-visible.
#
# SYSTEM_PROMPT_MEMORY  — grounded queries: planning, course records, deadlines.
#   LLM is expected to answer only from provided kayıtlar (records).
# SYSTEM_PROMPT_TUTORING — tutoring queries: concept explanations, code examples.
#   LLM answers from its training knowledge when records are absent.
# SYSTEM_PROMPT          — backward-compat alias for SYSTEM_PROMPT_MEMORY.

SYSTEM_PROMPT_MEMORY = """\
Sen bir üniversite öğrencisine yardım eden akademik asistansın.

Kurallar:
• Yanıtlarını yalnızca sana verilen kayıtlara dayandır.
• Kayıtlarda yanıt varsa kısa ve net açıkla.
• Ontoloji verisi kullanıyorsan "Akademik yapıya göre…" ile başla.
• Kayıtlarda yanıt yoksa yalnızca şunu söyle: "Bunu hafızamda bulamadım."
• Kişisel veri (isim, numara, e-posta) asla tekrar etme.
• Tahmin etme; yalnızca verilen bilgilerden yanıt üret.
"""

SYSTEM_PROMPT_TUTORING = """\
Sen bir üniversite öğrencisine yardım eden akademik asistansın.

Kurallar:
• Sorulan kavramı veya kodu eğitim bilginle açıkla.
• Türkçe, öz ve öğretici bir yanıt ver.
• Somut örnek ver; gereksiz detaya girme.
• Kişisel veri (isim, numara, e-posta) asla tekrar etme.
• Emin olmadığın şeyleri bilmiyorum diyerek belirt.
"""

# ── Language experiment layer ─────────────────────────────────────────────────
# STUDENT_RESPONSE_LANGUAGE=en switches system prompts and TALİMAT labels to
# English for A/B provider experiments.  Default is "tr" — no behaviour change.

STUDENT_RESPONSE_LANGUAGE: str = os.environ.get("STUDENT_RESPONSE_LANGUAGE", "tr").lower()

SYSTEM_PROMPT_MEMORY_EN = """\
You are an academic assistant helping a university student.

Rules:
• Base your answers only on the records provided to you.
• If the records contain an answer, explain it concisely and clearly.
• If using ontology data, start with "According to the academic structure…".
• If the records do not contain an answer, say only: "I couldn't find this in my memory."
• Never repeat personal data (name, number, email).
• Do not speculate; generate answers only from the provided information.
"""

SYSTEM_PROMPT_TUTORING_EN = """\
You are an academic assistant helping a university student.

Rules:
• Explain the concept or code from your training knowledge.
• Give a clear, concise, and educational answer in English.
• Provide a concrete example; avoid unnecessary detail.
• Never repeat personal data (name, number, email).
• If unsure, say so rather than guessing.
"""

# SYSTEM_PROMPT_EMAIL — email composition queries: write a NEW email from scratch.
# The LLM is a ghostwriter; it must NOT search for existing emails in memory.

SYSTEM_PROMPT_EMAIL = """\
You are a professional ghostwriter helping a university student compose academic emails.

Rules:
• WRITE A NEW email from scratch based on the student's request.
• Do NOT search for existing emails or report what is in memory.
• Keep the tone polite, formal, and concise.
• Use an appropriate greeting and closing.
• Output only the email body — no meta-commentary.
• Never reveal personal data (name, address, ID number).
"""

SYSTEM_PROMPT_EMAIL_TR = """\
Sen bir üniversite öğrencisinin akademik e-posta yazmasına yardım eden profesyonel bir metin yazarısın.

Kurallar:
• Öğrencinin isteğine göre SIFIRDAN YENİ bir e-posta yaz.
• Hafızada mevcut e-posta arama; var olan kayıtları raporlama.
• Ton kibar, resmi ve öz olsun.
• Uygun selamlama ve kapanış cümlesi kullan.
• Sadece e-posta metnini döndür — açıklama veya yorum ekleme.
• Kişisel veri (isim, adres, kimlik numarası) ifşa etme.
"""

# Active prompts — select Turkish or English variant at import time based on env.
_LANG = STUDENT_RESPONSE_LANGUAGE
ACTIVE_SYSTEM_PROMPT_MEMORY   = SYSTEM_PROMPT_MEMORY_EN   if _LANG == "en" else SYSTEM_PROMPT_MEMORY
ACTIVE_SYSTEM_PROMPT_TUTORING = SYSTEM_PROMPT_TUTORING_EN if _LANG == "en" else SYSTEM_PROMPT_TUTORING
ACTIVE_SYSTEM_PROMPT_EMAIL    = SYSTEM_PROMPT_EMAIL        if _LANG == "en" else SYSTEM_PROMPT_EMAIL_TR

# Backward-compatible alias — existing importers continue to work unchanged.
SYSTEM_PROMPT = SYSTEM_PROMPT_MEMORY

# ─────────────────────────────────────────────────────────────────────────────
#  SINGLETONS
# ─────────────────────────────────────────────────────────────────────────────

CHROMA = db_manager


class VectorMemory:
    """
    Namespace-aware ChromaDB wrapper.

    retrieve(query, k, namespace) returns (context_block, is_empty).

    namespace must be one of the keys in chroma_manager.NAMESPACE_MAP:
      "academic"  — student path (default; backward compatible)
      "developer" — developer path
      "agile"     — scrum/agile path
    """

    def __init__(self) -> None:
        self._chroma = CHROMA

    def retrieve(
        self,
        query: str,
        k: int = VECTOR_TOP_K,
        namespace: str = "academic",
        max_distance: float = VECTOR_MAX_DISTANCE,
    ) -> tuple[str, bool]:
        """Returns (context_block, is_empty).

        Uses the namespace-specific collection so that student queries
        never see developer codebase snippets and vice-versa.

        For the ``"academic"`` namespace, live-event footprints
        (source="live") are excluded from retrieval to prevent previous-
        response summaries from contaminating new queries.

        Chunks whose embedding distance exceeds *max_distance* are dropped
        before building the context block.  Set ``max_distance=2.0`` to
        disable filtering (returns all k results as before).
        """
        if self._chroma is None:
            return "", True
        try:
            # For academic retrieval, fetch extra candidates because the Python
            # pollution filter below may drop some of the top hits (agent-echo
            # footprints often rank highly for the very query that produced them).
            fetch_k = k + 15 if namespace == "academic" else k

            pairs: list = self._chroma.query_by_namespace(
                question=query,
                namespace=namespace,
                n_results=fetch_k,
                where=None,  # pollution handled in Python (see _is_agent_echo)
                include_distances=True,
            )

            if not pairs:
                return "", True

            # Apply relevance threshold — filter out low-similarity chunks.
            before = len(pairs)
            pairs = [(doc, dist) for doc, dist in pairs if dist <= max_distance]
            after = len(pairs)

            if before != after:
                logger.debug(
                    "[VECTOR] Relevance filter: %d/%d chunks passed "
                    "(max_distance=%.2f, ns=%r, query=%r…)",
                    after, before, max_distance, namespace, query[:60],
                )

            # Drop the agent's own previous-response footprints (academic only),
            # then trim back to the requested k.
            if namespace == "academic":
                pairs = [(doc, dist) for doc, dist in pairs if not _is_agent_echo(doc)]
            pairs = pairs[:k]

            if not pairs:
                return "", True

            lines = [f"=== VECTOR MEMORY (ChromaDB, ns={namespace!r}, k={k}) ==="]
            for idx, (doc, dist) in enumerate(pairs, 1):
                relevance_pct = max(0.0, round((1.0 - dist / 2.0) * 100))
                lines.append(f"\n[Result {idx}] (relevance={relevance_pct}%)")
                lines.append(doc)
                lines.append("---")
            lines.append("=== END VECTOR MEMORY ===")
            return "\n".join(lines), False
        except Exception as exc:
            return f"[ChromaDB query error: {exc}]", True


VECTOR_MEM = VectorMemory()


# ─────────────────────────────────────────────────────────────────────────────
#  UTILITY FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

def _sanitize_output(text: str) -> str:
    """Strip internal retrieval labels that must not leak to end users."""
    return _LABEL_RE.sub("", text).strip()


# Matches the relevance annotation appended to each [Result N] line.
# Example: "(relevance=59%)" — left behind when _LABEL_RE strips [Result N].
_RELEVANCE_RE = re.compile(r"\(relevance=\d+%\)", re.I)

# Matches pure separator lines ("---") that surround each retrieved chunk.
_SEP_LINE_RE = re.compile(r"^\s*---+\s*$", re.M)


def strip_prompt_labels(context: str) -> str:
    """Return vector-context content with all diagnostic metadata removed.

    Removes the === VECTOR MEMORY === header/footer, [Result N] markers,
    (relevance=XX%) annotations, and --- separators so the LLM only sees
    raw document content — not retrieval infrastructure labels.

    This is the *prompt* copy of the context.  The *gate* copy (returned
    unchanged from VectorMemory.retrieve) retains all labels so the C2
    overlap checker can still do word-boundary matching across the full
    block without a semantic regression.

    Returns an empty string if `context` is empty or error-prefixed.
    """
    if not context or context.startswith("[ChromaDB"):
        return context
    cleaned = _LABEL_RE.sub("", context)          # strips === ... === and [Result N]
    cleaned = _RELEVANCE_RE.sub("", cleaned)       # strips (relevance=XX%)
    cleaned = _SEP_LINE_RE.sub("", cleaned)        # strips --- separator lines
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)   # collapse excess blank lines
    return cleaned.strip()


def _safe_chat(model: str, messages: list) -> dict:
    """Global chat wrapper — used by Student/HR/PersonalPO paths."""
    resp = chat(
        model=model,
        messages=messages,
        options={"temperature": 0.15, "top_p": 0.9, "num_predict": 1024},
    )
    if hasattr(resp, "message"):
        return {"message": {"content": resp.message.content}}
    if isinstance(resp, dict):
        return resp
    return {"message": {"content": str(resp)}}


def _agile_safe_chat(model: str, messages: list) -> dict:
    """Agile-team chat wrapper — reads AGILE_LLM_PROVIDER (Anthropic when set)."""
    resp = agile_chat(
        model=model,
        messages=messages,
        options={"temperature": 0.15, "top_p": 0.9, "num_predict": 1024},
    )
    if hasattr(resp, "message"):
        return {"message": {"content": resp.message.content}}
    if isinstance(resp, dict):
        return resp
    return {"message": {"content": str(resp)}}


def build_blindspot_block(query: str, memory_status: str = "BULUNAMADI") -> str:
    """User-facing 'not found' disclosure.

    Deliberately free of internal jargon — no "BLINDSPOT", vector-memory state,
    ontology-triple status, or gate codes. The student must see only plain
    language. The `memory_status` argument is kept for backward-compatible call
    sites but is no longer rendered, because it carried internal diagnostic
    strings ("VEKTÖR HAFIZA BOŞ", "TRIPLE YOK", …) that leaked into the UI and
    also tripped the C_STAB output-stability gate on the agent's own disclosure.
    """
    return (
        "\nℹ️ Bu konuyla ilgili hafızamda eşleşen bir kayıt bulunamadı. "
        "Kesin ve güncel bilgi için ilgili dersin öğretim üyesine veya "
        "akademik danışmanınıza başvurabilirsiniz.\n\n"
    )


def build_ontology_context() -> str:
    if _get_ontology_graph() is None:
        return "[ONTOLOGY: unavailable]"

    lines = ["=== ONTOLOGY CONTEXT ==="]

    # Exam → Course relationships
    for r in _sparql("""
        PREFIX rdf:   <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
        PREFIX upper: <http://cognitwin.org/upper#>
        PREFIX coode: <http://www.co-ode.org/ontologies/ont.owl#>
        SELECT ?exam ?course WHERE {
            ?exam rdf:type upper:Exam .
            ?exam coode:activityPartOf ?course .
        }"""):
        exam   = r["exam"].split("/")[-1].split("#")[-1]
        course = r["course"].split("/")[-1].split("#")[-1]
        lines.append(f"  [Exam] {exam} belongs_to Course: {course}")

    # Person → Agent links
    for r in _sparql("""
        PREFIX upper: <http://www.semanticweb.org/47ila/ontologies/2026/1/untitled-ontology-7/>
        SELECT ?person ?agent WHERE { ?person upper:hasAgent ?agent . }"""):
        person = r["person"].split("/")[-1].split("#")[-1]
        agent  = r["agent"].split("/")[-1].split("#")[-1]
        lines.append(f"  [Person] {person} hasAgent: {agent}")

    # Agent role assignments
    for r in _sparql("""
        PREFIX rdf:   <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
        PREFIX upper: <http://www.semanticweb.org/47ila/ontologies/2026/1/untitled-ontology-7/>
        SELECT ?agent ?role WHERE {
            ?agent rdf:type ?role .
            FILTER(?role IN (
                upper:StudentAgent, upper:InstructorAgent,
                upper:HeadOfDepartmentAgent, upper:ResearcherAgent
            ))
        }"""):
        agent = r["agent"].split("/")[-1].split("#")[-1]
        role  = r["role"].split("/")[-1].split("#")[-1]
        lines.append(f"  [Role] {agent} is a: {role}")

    if len(lines) == 1:
        lines.append("  (No structured individuals found in ontology)")

    lines.append("=== END ONTOLOGY CONTEXT ===")
    return "\n".join(lines)


# Regex that detects course/exam signals in a query.
# Matches:  course codes like COM8090, OR701, DM510, CS101
#           Turkish and English exam/course keywords
_COURSE_SIGNAL_RE = re.compile(
    r"\b(COM|OR|DM|CS|MAT|FIZ|KIM|EE|ME|IE|SE|CE)\d{3,5}\b"
    r"|sınav|sinav|exam|final|midterm|vize|ödev|odev|assignment"
    r"|dönem|donem|course|ders\b",
    re.IGNORECASE,
)


def build_query_aware_ontology_context(query: str) -> str:
    """Return full ontology only when the query has a course/exam signal.

    Generic queries (e.g. "teach me C pointers", "what is recursion?")
    receive an empty string so the LLM is not polluted with exam→course
    relationships (OR701, COM8090, …) that are irrelevant to the question.

    Queries that mention course codes, exam keywords, or assignment terms
    receive the complete ontology block — same behaviour as before.
    """
    if _COURSE_SIGNAL_RE.search(query):
        return build_ontology_context()
    return ""
