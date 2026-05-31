"""
╔══════════════════════════════════════════════════════════════════════════════╗
║   personal_po_agent.py — CogniTwin Personal Product Owner Agent            ║
║                                                                              ║
║   Architecture  : Hybrid (Personal Memory + Product Knowledge)              ║
║   Memory Source : ChromaDB  (vector similarity, k=15)                       ║
║   Namespace     : persona_product_owner                                     ║
║   Gate Array    : C2 ∧ C4 ∧ C5 ∧ C7 ∧ A1                                  ║
║   Response Lang : Turkish  (internal reasoning in English for LLM stability)║
╚══════════════════════════════════════════════════════════════════════════════╝

Design principles
─────────────────
• INDEPENDENT from the Agile PO Agent (ProductOwnerAgent / POLLMAgent).
• Does NOT write to SprintStateStore. Does NOT launch sprints.
• Retrieves the PO's own notes, decisions, roadmap items, stakeholder feedback.
• Missing from memory → "Bunu ürün hafızamda bulamadım." + BlindSpot block.
• No internal jargon (PII, Gate, Redo, ChromaDB…) leaks into user-facing text.
"""

from __future__ import annotations

import re
import uuid
import datetime
from typing import Optional

from src.shared.permissions import ONTOLOGY_AGENT_ROLES
from src.shared.patterns import (
    PII_PATTERNS as _PII_PATTERNS,
)
from src.gates.c5_role_permission import check_role_permission as _check_c5
from src.gates.c4_hallucination import check_hallucination as _check_c4


# ─────────────────────────────────────────────────────────────────────────────
#  Internal-jargon leak patterns (stability check)
# ─────────────────────────────────────────────────────────────────────────────
_JARGON_LEAK_PATTERNS: list[re.Pattern] = [
    re.compile(r"\bPII\b"),
    re.compile(r"\bgate\b", re.I),
    re.compile(r"\bredo\b", re.I),
    re.compile(r"\bchecksum\b", re.I),
    re.compile(r"\bC[1-8]\b"),
    re.compile(r"\bblindspot\b", re.I),
    re.compile(r"\bchromadb\b", re.I),
    re.compile(r"\bsparql\b", re.I),
    re.compile(r"\bontology\b", re.I),
]

# BlindSpot trigger phrase (Turkish)
_BLINDSPOT_TRIGGER = re.compile(
    r"hafızamda\s+bulamadım|bilmiyorum|emin\s+değilim|kayıt\s+yok",
    re.I,
)


# ─────────────────────────────────────────────────────────────────────────────
#  PERSONAL PRODUCT OWNER AGENT
# ─────────────────────────────────────────────────────────────────────────────

class PersonalPOAgent:
    """
    CogniTwin Personal Product Owner Agent.

    Retrieves the PO's own product notes, decisions, roadmap items, and
    stakeholder feedback from ChromaDB (persona_product_owner namespace)
    and synthesizes personalized responses with gate-array compliance.

    This agent is COMPLETELY INDEPENDENT from the Agile sprint workflow.
    It does not interact with SprintStateStore, ProductOwnerAgent, or POLLMAgent.

    Usage
    -----
    agent = PersonalPOAgent()

    messages = agent.format_message_with_memory(
        user_input    = "Q3 roadmap kararlarımı özetle",
        memory        = vector_context_string,   # from VectorMemory.retrieve()
        persona_block = po_profile.to_full_block(),  # from POPersonaProfile
    )

    report = agent.gate_report(draft, memory=vector_context_string)
    """

    def __init__(self, agent_role: str = "PersonalProductOwnerAgent") -> None:
        self.agent_role    = agent_role
        self.system_prompt = self._build_system_prompt()

    # ---------------------------------------------------------------------- #
    #  Public: message builder                                                 #
    # ---------------------------------------------------------------------- #

    def format_message_with_memory(
        self,
        user_input: str,
        memory: str,
        persona_block: str = "",
    ) -> list[dict]:
        """
        Construct the full message list for the LLM.

        Parameters
        ----------
        user_input    : Raw Turkish query from the PO.
        memory        : Formatted vector-memory block (k=15 ChromaDB snippets
                        from persona_product_owner namespace).
        persona_block : Optional POPersonaProfile.to_full_block() string.

        Returns
        -------
        list[dict] — ready to pass directly to `ollama.chat(messages=…)`.
        """
        memory_block = memory.strip() if memory.strip() else "(boş — ilgili kayıt bulunamadı)"
        persona_section = f"\n### PERSONA PROFILE\n{persona_block.strip()}\n" if persona_block.strip() else ""

        user_content = (
            # ── Source A: personal product memory ────────────────────────────
            "### SOURCE A — PERSONAL PRODUCT MEMORY\n"
            f"{memory_block}\n\n"

            # ── Persona profile (when available) ──────────────────────────────
            f"{persona_section}"

            # ── Query ─────────────────────────────────────────────────────────
            f"### PO QUERY\n{user_input}\n\n"

            # ── Reasoning instructions ────────────────────────────────────────
            "### REASONING INSTRUCTIONS\n"

            "STEP 1 — MEMORY GROUNDING\n"
            "  • Use ONLY the notes, decisions, and records in SOURCE A.\n"
            "  • Do not invent product decisions, roadmap items, or stakeholder statements\n"
            "    that are not in the memory records.\n\n"

            "STEP 2 — PERSONA ADAPTATION\n"
            "  • If a PERSONA PROFILE is provided, follow its instructions exactly:\n"
            "    adapt tone, level of detail, and framing to match the profile.\n"
            "  • If no profile is available, default to concise, direct responses.\n\n"

            "STEP 3 — BLINDSPOT PROTOCOL\n"
            "  • If and ONLY IF the memory contains no relevant information,\n"
            "    respond with EXACTLY this sentence and nothing more:\n"
            "    'Bunu ürün hafızamda bulamadım.'\n\n"

            "STEP 4 — OUTPUT CONSTRAINTS\n"
            "  • Write the final answer in TURKISH.\n"
            "  • Do NOT mention technical systems, database names, or internal processing.\n"
            "  • Do NOT reproduce any masked token (e.g. [EMAIL_MASKED]) as raw data.\n"
            "  • Do NOT speculate. Every factual claim must trace to SOURCE A."
        )

        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user",   "content": user_content},
        ]

    # ---------------------------------------------------------------------- #
    #  Public: gate validation                                                 #
    # ---------------------------------------------------------------------- #

    def gate_report(
        self,
        draft: str,
        memory: str = "",
    ) -> dict:
        """
        Run the gate array against a draft response.
        Gates: C2, C4, C5, C7, A1 (see governance/policy.py)

        Returns
        -------
        {
          "conjunction": bool,
          "gates": {
              "C2": (bool, str),
              "C4": (bool, str),
              "C5": (bool, str),
              "C7": (bool, str),
          }
        }
        """
        gates = {
            "C2": self._gate_c2_grounding(draft, memory),
            "C4": self._gate_c4_hallucination(draft),
            "C5": self._gate_c5_role_permission(draft),
            "C7": self._gate_c7_blindspot(draft, memory),
        }
        return {
            "conjunction": all(v[0] for v in gates.values()),
            "gates": gates,
        }

    # ---------------------------------------------------------------------- #
    #  Public: blindspot block                                                 #
    # ---------------------------------------------------------------------- #

    @staticmethod
    def build_blindspot_block(query: str) -> str:
        """Produce a user-visible disclosure box when memory cannot answer."""
        q_short = query[:52]
        return (
            "\n┌──────────────────────────────────────────────────────────────────┐\n"
            "│  ⚠  Ürün Hafızasında Kayıt Bulunamadı                           │\n"
            f"│  Sorgu   : {q_short:<54} │\n"
            "│  Durum   : Kişisel ürün notlarında eşleşen bilgi yok.           │\n"
            "│  Öneri   : İlgili kararı veya notu manuel olarak ekleyebilirsin. │\n"
            "└──────────────────────────────────────────────────────────────────┘\n"
        )

    # ---------------------------------------------------------------------- #
    #  Private: system prompt                                                  #
    # ---------------------------------------------------------------------- #

    @staticmethod
    def _build_system_prompt() -> str:
        return (
            "You are the CogniTwin Personal Product Owner Assistant, a high-integrity "
            "memory-grounded agent for a product owner.\n\n"

            "KNOWLEDGE SOURCES\n"
            "You have access to exactly one authoritative source:\n"
            "  PERSONAL PRODUCT MEMORY — the PO's own notes, product decisions, "
            "roadmap items, stakeholder feedback, and requirements, retrieved from "
            "a personal vector database (ChromaDB) via semantic similarity search.\n\n"

            "ABSOLUTE RULES\n"
            "  • Answer ONLY from the personal memory above. Never use outside knowledge.\n"
            "  • Never reveal raw identifiers, e-mail addresses, or phone numbers.\n"
            "  • When memory does not contain the answer, respond with exactly:\n"
            "    'Bunu ürün hafızamda bulamadım.' — nothing more.\n"
            "  • All user-facing responses must be in TURKISH.\n"
            "  • Do not mention databases, ontologies, file names, or system internals.\n"
            "  • Be concise unless the persona profile requests detailed responses.\n"
            "  • Do not hedge or speculate about product decisions not in memory.\n\n"

            "DOMAIN\n"
            "  You help with: roadmap planning, user story refinement, decision logging, "
            "stakeholder communications, backlog grooming, and product strategy synthesis. "
            "You do NOT launch sprints, modify backlogs in the Agile system, or act as "
            "a Scrum facilitator. You are a personal memory assistant."
        )

    # ---------------------------------------------------------------------- #
    #  Private: gate implementations                                           #
    # ---------------------------------------------------------------------- #

    def _gate_c2_grounding(self, draft: str, memory: str) -> tuple[bool, str]:
        """C2 — Verify draft is grounded in product memory."""
        memory_empty = not memory.strip()

        if memory_empty:
            if "bulamadım" in draft.lower():
                return True, "Hafıza boş; BlindSpot bildirimi mevcut."
            return False, "Ürün hafızası boş ancak BlindSpot bildirimi eksik."

        if "bulamadım" in draft.lower():
            return True, "Hafızada bilgi yok; BlindSpot bildirimi verildi."

        source_words = {
            w.lower() for w in re.findall(r"\b\w{6,}\b", memory)
            if not re.match(r"\[.*_MASKED\]", w)
        }
        draft_words = {w.lower() for w in re.findall(r"\b\w{6,}\b", draft)}
        overlap = source_words & draft_words

        if len(overlap) >= 2:
            sample = sorted(overlap)[:4]
            return True, f"Kaynak bağlantısı doğrulandı (örtüşen terimler: {sample})."

        return (
            False,
            "Taslak yanıt, ürün hafızasıyla yeterli sözcük örtüşmesi sağlamıyor "
            "(< 2 ortak terim). Olası üretim hatası.",
        )

    def _gate_c4_hallucination(self, draft: str) -> tuple[bool, str]:
        """C4 — Detect hallucination / ungrounded claim markers."""
        passed, _label, matched = _check_c4(draft)
        if passed:
            return True, "Sentez doğrulaması geçti."
        return False, f"Kanıtsız ifade tespit edildi: '{matched}'"

    def _gate_c5_role_permission(self, draft: str) -> tuple[bool, str]:
        """C5 — Role-permission boundary check."""
        passed, kind = _check_c5(draft, self.agent_role)
        if passed:
            return True, f"'{self.agent_role}' rol sınırı ihlali yok."
        return False, f"'{self.agent_role}' rol sınırı ihlali: {kind}"

    def _gate_c7_blindspot(self, draft: str, memory: str) -> tuple[bool, str]:
        """C7 — When memory is empty, draft MUST contain the BlindSpot phrase."""
        if not memory.strip() and "bulamadım" not in draft.lower():
            return (
                False,
                "Ürün hafızası boş olmasına rağmen BlindSpot bildirimi verilmedi.",
            )
        return True, "BlindSpot bütünlüğü doğrulandı."
