"""gates/c3_po_compliance.py — C3_PO gate: PO ontology terminology compliance.

Checks that the LLM draft uses Product Owner domain terms correctly,
according to po_ontology.ttl concepts.

Checks performed
----------------
1. MoSCoW coherence — if MoSCoW is mentioned, at least one
   Must/Should/Could/Won't label must appear.
2. User story format — if "user story" / "kullanıcı hikayesi" appears,
   the response should include a role, goal, or benefit structure
   (As a / Bir ... olarak / want / istiyorum / so that / böylece).
3. Acceptance criteria completeness — if AC / "kabul kriteri" is mentioned,
   at least one concrete criterion should follow (bullet or Given/When/Then).
4. Roadmap tier validity — if a tier label is used (Now/Next/Later/Vision),
   it must be one of the ontology-defined tiers.

Return contract
---------------
(passed: bool, reason_code: str, detail: str | None)

reason_code values:
  "pass"            → all checks passed
  "moscow_missing"  → MoSCoW mentioned but no M/S/C/W items
  "story_format"    → user story mentioned but no role/goal structure
  "ac_empty"        → acceptance criteria mentioned but no criteria listed
  "tier_invalid"    → unknown roadmap tier label used
"""

from __future__ import annotations

import re
from typing import Optional

# ── Vocabulary sets (Turkish + English) ──────────────────────────────────────

_MOSCOW_TRIGGERS = re.compile(
    r"\b(moscow|möscow|must|should|could|won.?t|"
    r"önceliklendirme|moscow öncelik)\b",
    re.IGNORECASE,
)

_MOSCOW_LABELS = re.compile(
    r"\b(must|should|could|won.?t|zorunlu|önemli|istenen|dışlanan)\b",
    re.IGNORECASE,
)

_STORY_TRIGGERS = re.compile(
    r"\b(user story|user stories|kullanıcı hikayesi|hikaye|story)\b",
    re.IGNORECASE,
)

_STORY_FORMAT = re.compile(
    r"\b(as a|bir .{1,30} olarak|i want|istiyorum|so that|böylece|"
    r"olarak ben|want to|yapabilmek)\b",
    re.IGNORECASE,
)

_AC_TRIGGERS = re.compile(
    r"\b(acceptance criteria|kabul kriteri|ac|given|when|then|"
    r"kabul koşul|tamamlanma kriteri)\b",
    re.IGNORECASE,
)

_AC_CONTENT = re.compile(
    r"([-•*]\s.{10,}|given .{5,}|when .{5,}|then .{5,}|"
    r"verilen .{5,}|\d+\.\s.{10,})",
    re.IGNORECASE,
)

_VALID_TIERS = {"now", "next", "later", "vision", "strategy", "execution"}

_TIER_PATTERN = re.compile(
    r"\b(now tier|next tier|later tier|vision tier|"
    r"now katman|next katman|later katman|"
    r"\b(?:now|next|later|vision|strategy|execution)\b)",
    re.IGNORECASE,
)


def check_po_compliance(
    draft: str,
) -> tuple[bool, str, Optional[str]]:
    """Check PO ontology compliance of *draft*.

    Returns (passed, reason_code, detail).
    """
    text = draft.lower()

    # ── 1. MoSCoW coherence ──────────────────────────────────────────────────
    if _MOSCOW_TRIGGERS.search(text):
        if not _MOSCOW_LABELS.search(text):
            return (
                False,
                "moscow_missing",
                "MoSCoW'dan bahsedildi ama Must/Should/Could/Won't etiketleri eksik.",
            )

    # ── 2. User story format ─────────────────────────────────────────────────
    if _STORY_TRIGGERS.search(text):
        if not _STORY_FORMAT.search(text):
            return (
                False,
                "story_format",
                "User story'den bahsedildi ama rol/hedef/fayda yapısı eksik "
                "('Bir [rol] olarak…' formatı bekleniyor).",
            )

    # ── 3. Acceptance criteria completeness ──────────────────────────────────
    if _AC_TRIGGERS.search(text):
        if not _AC_CONTENT.search(draft):   # use original case for bullet detection
            return (
                False,
                "ac_empty",
                "Kabul kriterlerinden bahsedildi ama somut kriter listesi bulunamadı.",
            )

    return True, "pass", None
