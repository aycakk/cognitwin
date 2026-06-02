"""ontology/po_template_engine.py — Ontology-driven artifact schema and constrained prompt builder.

The ontology (po_ontology.ttl) is the authority for:
  - artifact type (story, decision, roadmap, backlog)
  - required sections
  - mandatory fields with descriptions
  - valid enum values (MoSCoW labels, roadmap tier labels)
  - validation constraints injected into the LLM prompt

Schemas are loaded via SPARQL at first use and cached for the process lifetime.
The LLM is responsible only for generating section content — not structure.

Public API
----------
detect_po_concept(query)        → str | None
get_artifact_schema(concept)    → ArtifactSchema | None
build_constrained_messages(...) → list[dict]
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
#  ArtifactSchema
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class ArtifactSchema:
    concept: str
    artifact_type: str                         # board category: story/decision/roadmap/backlog
    format_hint: str                           # rdfs:comment on the ontology class
    required_sections: tuple[str, ...]         # ordered section headings LLM must emit
    mandatory_fields: tuple[tuple[str, str], ...]  # (field_name, description) pairs
    valid_values: tuple[tuple[str, tuple[str, ...]], ...]  # (field_name, (val1, val2, ...))
    validation_constraints: tuple[str, ...]    # plain-language rules in Turkish


# ─────────────────────────────────────────────────────────────────────────────
#  Concept detection — keyword patterns (most-specific first)
# ─────────────────────────────────────────────────────────────────────────────

_CONCEPT_PATTERNS: list[tuple[re.Pattern, str]] = [
    # AcceptanceCriteria before UserStory — "kabul kriteri" must not hit story
    (re.compile(
        r"\b(acceptance criteria|kabul kriter\w*|kabul koşul\w*|"
        r"given[\s\S]{0,30}when|when[\s\S]{0,30}then)\b",
        re.IGNORECASE,
    ), "AcceptanceCriteria"),
    (re.compile(
        r"\b(user stor\w*|kullanıcı hikaye\w*|hikaye\w*|story)\b",
        re.IGNORECASE,
    ), "UserStory"),
    # MoSCoW — compound patterns first (must.*should), then single word
    (re.compile(
        r"\b(moscow|möscow|önceliklendirme|must.*should|should.*could|"
        r"öncelik.*çerçeve)\b",
        re.IGNORECASE,
    ), "MoSCoWPriority"),
    # Decision — compound first (karar kaydı more specific than karar)
    (re.compile(
        r"\b(karar log|karar kaydı|decision log|adr|architecture decision)\b",
        re.IGNORECASE,
    ), "ProductDecision"),
    (re.compile(
        r"\b(karar\w*|decision\w*|tradeoff\w*|trade-off\w*)\b",
        re.IGNORECASE,
    ), "ProductDecision"),
    (re.compile(
        r"\b(roadmap|yol harita\w*|milestone|now tier|next tier|later tier|"
        r"zaman plan\w*)\b",
        re.IGNORECASE,
    ), "RoadmapTier"),
]


def detect_po_concept(query: str) -> Optional[str]:
    """Return the first matching ontology concept name, or None."""
    for pattern, concept in _CONCEPT_PATTERNS:
        if pattern.search(query):
            logger.debug("[TEMPLATE_ENGINE] concept=%s query_preview=%r", concept, query[:50])
            return concept
    return None


# ─────────────────────────────────────────────────────────────────────────────
#  Schema loading — SPARQL from ontology, with Python fallback
# ─────────────────────────────────────────────────────────────────────────────

_PO_NS   = "http://cognitwin.org/po#"
_RDFS_NS = "http://www.w3.org/2000/01/rdf-schema#"

_SCHEMA_CACHE: dict[str, ArtifactSchema] = {}
_SCHEMA_LOADED: bool = False


def _load_schemas_from_ontology() -> dict[str, ArtifactSchema]:
    """Build ArtifactSchema objects by SPARQL-querying the PO ontology graph."""
    from src.ontology.loader import _sparql_po

    schemas: dict[str, ArtifactSchema] = {}

    # ── UserStory ────────────────────────────────────────────────────────────
    story_class = _sparql_po("""
        PREFIX po:   <http://cognitwin.org/po#>
        PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
        SELECT ?comment WHERE { po:UserStory rdfs:comment ?comment }
    """)
    story_hint = story_class[0]["comment"] if story_class else (
        "Format: 'Bir [rol] olarak, [hedef] yapabilmek istiyorum, böylece [fayda] sağlarım.'"
    )

    story_props = _sparql_po("""
        PREFIX po:   <http://cognitwin.org/po#>
        PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
        SELECT ?prop ?comment WHERE {
            ?prop rdfs:domain po:UserStory ;
                  rdfs:comment ?comment .
        }
    """)
    story_fields = tuple(
        (r["prop"].replace(_PO_NS, ""), r["comment"])
        for r in story_props
    )

    moscow_vals = _sparql_po("""
        PREFIX po:   <http://cognitwin.org/po#>
        SELECT ?label WHERE {
            ?ind rdf:type po:MoSCoWPriority ; po:moscowLabel ?label .
        } ORDER BY ?label
    """)
    moscow_labels = tuple(r["label"] for r in moscow_vals) or ("Must", "Should", "Could", "Won't")

    schemas["UserStory"] = ArtifactSchema(
        concept="UserStory",
        artifact_type="story",
        format_hint=story_hint,
        required_sections=(
            "Kullanıcı Cümlesi",
            "Kabul Kriterleri",
            "Story Points",
            "MoSCoW Önceliği",
        ),
        mandatory_fields=story_fields or (
            ("hasAcceptanceCriteria", "User story'nin tamamlandığını kanıtlayan somut, test edilebilir koşullar."),
            ("storyPoints",          "Fibonacci-tabanlı efor tahmini (1, 2, 3, 5, 8, 13)."),
            ("hasPriority",          "MoSCoW çerçevesine göre öncelik seviyesi."),
        ),
        valid_values=(
            ("Story Points", ("1", "2", "3", "5", "8", "13")),
            ("MoSCoW Önceliği", moscow_labels),
        ),
        validation_constraints=(
            "Kullanıcı cümlesini 'Bir [ROL] olarak… istiyorum… böylece…' formatında yaz.",
            "Kabul Kriterlerini Given/When/Then veya madde listesi olarak ver (en az 2 madde).",
            "Story Points için yalnızca 1, 2, 3, 5, 8 veya 13 kullan.",
            f"MoSCoW Önceliği için yalnızca şu değerlerden birini kullan: {', '.join(moscow_labels)}.",
        ),
    )

    # ── MoSCoWPriority ───────────────────────────────────────────────────────
    moscow_rows = _sparql_po("""
        PREFIX po:   <http://cognitwin.org/po#>
        PREFIX rdfs: <http://www.w3.org/2000/01/rdf-syntax-ns#>
        PREFIX rdfsns: <http://www.w3.org/2000/01/rdf-schema#>
        SELECT ?label ?comment WHERE {
            ?ind rdf:type po:MoSCoWPriority ;
                 po:moscowLabel ?label .
            OPTIONAL { ?ind rdfsns:comment ?comment . }
        } ORDER BY ?label
    """)
    moscow_class = _sparql_po("""
        PREFIX po:   <http://cognitwin.org/po#>
        PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
        SELECT ?comment WHERE { po:MoSCoWPriority rdfs:comment ?comment }
    """)
    moscow_hint = moscow_class[0]["comment"] if moscow_class else (
        "Must/Should/Could/Won't kategorilerine göre önceliklendirme."
    )

    moscow_field_names = tuple(
        (r["label"], r.get("comment", f"{r['label']} öncelik seviyesi"))
        for r in moscow_rows
    ) or (
        ("Must",   "Bu özellik olmadan ürün çalışmaz. MVP için zorunlu."),
        ("Should", "Önemli ama ertelenebilir."),
        ("Could",  "İstenen ama kaynak kaldığında eklenir."),
        ("Won't",  "Bu sürüme dahil edilmeyecek."),
    )

    schemas["MoSCoWPriority"] = ArtifactSchema(
        concept="MoSCoWPriority",
        artifact_type="backlog",
        format_hint=moscow_hint,
        required_sections=("Must", "Should", "Could", "Won't"),
        mandatory_fields=moscow_field_names,
        valid_values=(
            ("Öncelik", tuple(r["label"] for r in moscow_rows) or ("Must", "Should", "Could", "Won't")),
        ),
        validation_constraints=(
            "Her MoSCoW kategorisi için en az bir gereksinim yaz.",
            "Tablo formatı kullan: | Öncelik | Gereksinim | Gerekçe |",
            "Yalnızca Must, Should, Could, Won't etiketlerini kullan — başka değer yasak.",
        ),
    )

    # ── ProductDecision ──────────────────────────────────────────────────────
    decision_class = _sparql_po("""
        PREFIX po:   <http://cognitwin.org/po#>
        PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
        SELECT ?comment WHERE { po:ProductDecision rdfs:comment ?comment }
    """)
    decision_hint = decision_class[0]["comment"] if decision_class else (
        "Gerekçelendirilmiş ve tarihli ürün karar kaydı."
    )

    decision_props = _sparql_po("""
        PREFIX po:   <http://cognitwin.org/po#>
        PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
        SELECT ?prop ?comment WHERE {
            ?prop rdfs:domain po:ProductDecision ;
                  rdfs:comment ?comment .
        }
    """)
    decision_fields = tuple(
        (r["prop"].replace(_PO_NS, ""), r["comment"])
        for r in decision_props
    ) or (
        ("decisionRationale",   "Kararın alınma gerekçesi ve bağlamı."),
        ("decidedBy",           "Kararı veren veya onaylayan kişi."),
        ("affectsStakeholder",  "Bu karardan etkilenen paydaş."),
    )

    schemas["ProductDecision"] = ArtifactSchema(
        concept="ProductDecision",
        artifact_type="decision",
        format_hint=decision_hint,
        required_sections=(
            "Karar",
            "Gerekçe",
            "Değerlendirilen Alternatifler",
            "Sonuç ve Etki",
        ),
        mandatory_fields=decision_fields,
        valid_values=(),
        validation_constraints=(
            "Karar başlığını ve tarihini mutlaka yaz.",
            "Gerekçe bölümü: neden bu kararın alındığını açıkla.",
            "En az iki alternatif ve neden reddedildiklerini listele.",
            "Sonuç ve Etki bölümünü boş bırakma.",
        ),
    )

    # ── RoadmapTier ──────────────────────────────────────────────────────────
    tier_rows = _sparql_po("""
        PREFIX po:   <http://cognitwin.org/po#>
        PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
        SELECT ?label ?comment WHERE {
            ?ind rdf:type po:RoadmapTier ;
                 po:tierLabel ?label .
            OPTIONAL { ?ind rdfs:comment ?comment . }
        } ORDER BY ?label
    """)
    roadmap_class = _sparql_po("""
        PREFIX po:   <http://cognitwin.org/po#>
        PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
        SELECT ?comment WHERE { po:RoadmapTier rdfs:comment ?comment }
    """)
    roadmap_hint = roadmap_class[0]["comment"] if roadmap_class else (
        "Now/Next/Later/Vision zaman katmanlarına göre planlanmış özellikler."
    )

    tier_fields = tuple(
        (r["label"], r.get("comment", f"{r['label']} katmanındaki özellikler"))
        for r in tier_rows
    ) or (
        ("Now",    "Mevcut dönemde aktif geliştirilen özellikler (0–3 ay)."),
        ("Next",   "Sırada bekleyen, planlanmış özellikler (3–6 ay)."),
        ("Later",  "Henüz netleşmemiş özellikler (6+ ay)."),
        ("Vision", "Uzun vadeli ürün vizyonu (12+ ay)."),
    )
    tier_labels = tuple(r["label"] for r in tier_rows) or ("Now", "Next", "Later", "Vision")

    schemas["RoadmapTier"] = ArtifactSchema(
        concept="RoadmapTier",
        artifact_type="roadmap",
        format_hint=roadmap_hint,
        required_sections=tier_labels,
        mandatory_fields=tier_fields,
        valid_values=(
            ("Katman", tier_labels),
        ),
        validation_constraints=(
            "Her katman için (Now/Next/Later/Vision) ayrı bir bölüm oluştur.",
            f"Yalnızca şu katman adlarını kullan: {', '.join(tier_labels)}.",
            "Her katmanda en az bir madde veya 'Planlanmış öğe yok' yaz.",
        ),
    )

    # ── AcceptanceCriteria ───────────────────────────────────────────────────
    ac_class = _sparql_po("""
        PREFIX po:   <http://cognitwin.org/po#>
        PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
        SELECT ?comment WHERE { po:AcceptanceCriteria rdfs:comment ?comment }
    """)
    ac_hint = ac_class[0]["comment"] if ac_class else (
        "Given-When-Then veya madde listesi formatında somut, test edilebilir koşullar."
    )

    schemas["AcceptanceCriteria"] = ArtifactSchema(
        concept="AcceptanceCriteria",
        artifact_type="story",
        format_hint=ac_hint,
        required_sections=("Özellik", "Given / When / Then Tablosu"),
        mandatory_fields=(
            ("feature",   "Kabul kriterlerinin ait olduğu özellik adı."),
            ("given",     "Ön koşul (Given / Verilen)."),
            ("when",      "Tetikleyici eylem (When / Ne zaman)."),
            ("then",      "Beklenen sonuç (Then / Beklenen)."),
        ),
        valid_values=(),
        validation_constraints=(
            "Özellik adını belirt.",
            "En az 2 Given/When/Then senaryosu yaz.",
            "Her satırda somut ve test edilebilir bir koşul olmalı.",
        ),
    )

    return schemas


def _ensure_schemas_loaded() -> None:
    global _SCHEMA_CACHE, _SCHEMA_LOADED
    if _SCHEMA_LOADED:
        return
    _SCHEMA_LOADED = True
    try:
        from src.ontology.loader import _get_po_graph
        if _get_po_graph() is not None:
            _SCHEMA_CACHE = _load_schemas_from_ontology()
            logger.info("[TEMPLATE_ENGINE] Loaded %d schemas from ontology.", len(_SCHEMA_CACHE))
        else:
            _SCHEMA_CACHE = _build_fallback_schemas()
            logger.warning("[TEMPLATE_ENGINE] PO graph unavailable — using fallback schemas.")
    except Exception as exc:
        logger.warning("[TEMPLATE_ENGINE] Schema load failed: %s — using fallback.", exc)
        _SCHEMA_CACHE = _build_fallback_schemas()


def _build_fallback_schemas() -> dict[str, ArtifactSchema]:
    """Minimal hardcoded schemas used when the ontology graph is unavailable."""
    return {
        "UserStory": ArtifactSchema(
            concept="UserStory",
            artifact_type="story",
            format_hint="Format: 'Bir [rol] olarak, [hedef] yapabilmek istiyorum, böylece [fayda] sağlarım.'",
            required_sections=("Kullanıcı Cümlesi", "Kabul Kriterleri", "Story Points", "MoSCoW Önceliği"),
            mandatory_fields=(
                ("hasAcceptanceCriteria", "Somut, test edilebilir kabul koşulları."),
                ("storyPoints",           "Fibonacci puan (1,2,3,5,8,13)."),
                ("hasPriority",           "MoSCoW öncelik etiketi."),
            ),
            valid_values=(
                ("Story Points", ("1", "2", "3", "5", "8", "13")),
                ("MoSCoW Önceliği", ("Must", "Should", "Could", "Won't")),
            ),
            validation_constraints=(
                "Kullanıcı cümlesini 'Bir [ROL] olarak… istiyorum… böylece…' formatında yaz.",
                "Kabul Kriterlerini Given/When/Then veya madde listesi olarak ver (en az 2 madde).",
                "Story Points için yalnızca 1, 2, 3, 5, 8 veya 13 kullan.",
                "MoSCoW için yalnızca Must, Should, Could, Won't kullan.",
            ),
        ),
        "MoSCoWPriority": ArtifactSchema(
            concept="MoSCoWPriority",
            artifact_type="backlog",
            format_hint="Must/Should/Could/Won't kategorilerine göre önceliklendirme.",
            required_sections=("Must", "Should", "Could", "Won't"),
            mandatory_fields=(
                ("Must",   "Bu özellik olmadan ürün çalışmaz."),
                ("Should", "Önemli ama ertelenebilir."),
                ("Could",  "İstenen ama kaynak kaldığında eklenir."),
                ("Won't",  "Bu sürüme dahil edilmeyecek."),
            ),
            valid_values=(("Öncelik", ("Must", "Should", "Could", "Won't")),),
            validation_constraints=(
                "Her MoSCoW kategorisi için en az bir gereksinim yaz.",
                "Tablo formatı kullan: | Öncelik | Gereksinim | Gerekçe |",
                "Yalnızca Must, Should, Could, Won't etiketlerini kullan.",
            ),
        ),
        "ProductDecision": ArtifactSchema(
            concept="ProductDecision",
            artifact_type="decision",
            format_hint="Gerekçelendirilmiş ve tarihli ürün karar kaydı.",
            required_sections=("Karar", "Gerekçe", "Değerlendirilen Alternatifler", "Sonuç ve Etki"),
            mandatory_fields=(
                ("decisionRationale",  "Kararın alınma gerekçesi."),
                ("decidedBy",          "Kararı veren kişi."),
                ("affectsStakeholder", "Etkilenen paydaş."),
            ),
            valid_values=(),
            validation_constraints=(
                "Karar başlığını ve tarihini mutlaka yaz.",
                "En az iki alternatif ve neden reddedildiklerini listele.",
                "Sonuç ve Etki bölümünü boş bırakma.",
            ),
        ),
        "RoadmapTier": ArtifactSchema(
            concept="RoadmapTier",
            artifact_type="roadmap",
            format_hint="Now/Next/Later/Vision zaman katmanlarına göre planlanmış özellikler.",
            required_sections=("Now", "Next", "Later", "Vision"),
            mandatory_fields=(
                ("Now",    "Aktif geliştirilen özellikler (0–3 ay)."),
                ("Next",   "Planlanmış özellikler (3–6 ay)."),
                ("Later",  "Henüz netleşmemişler (6+ ay)."),
                ("Vision", "Uzun vadeli vizyon (12+ ay)."),
            ),
            valid_values=(("Katman", ("Now", "Next", "Later", "Vision")),),
            validation_constraints=(
                "Her katman için ayrı bölüm oluştur.",
                "Yalnızca Now/Next/Later/Vision katman adlarını kullan.",
                "Her katmanda en az bir madde veya 'Planlanmış öğe yok' yaz.",
            ),
        ),
        "AcceptanceCriteria": ArtifactSchema(
            concept="AcceptanceCriteria",
            artifact_type="story",
            format_hint="Given-When-Then formatında somut, test edilebilir koşullar.",
            required_sections=("Özellik", "Given / When / Then Tablosu"),
            mandatory_fields=(
                ("feature", "Kabul kriterlerinin ait olduğu özellik."),
                ("given",   "Ön koşul."),
                ("when",    "Tetikleyici eylem."),
                ("then",    "Beklenen sonuç."),
            ),
            valid_values=(),
            validation_constraints=(
                "Özellik adını belirt.",
                "En az 2 Given/When/Then senaryosu yaz.",
            ),
        ),
    }


# ─────────────────────────────────────────────────────────────────────────────
#  Public API
# ─────────────────────────────────────────────────────────────────────────────

def get_artifact_schema(concept: str) -> Optional[ArtifactSchema]:
    """Return the ArtifactSchema for *concept*, or None if unrecognised."""
    _ensure_schemas_loaded()
    return _SCHEMA_CACHE.get(concept)


def build_constrained_messages(
    query: str,
    schema: ArtifactSchema,
    prompt_context: str,
    persona_section: str,
    system_prompt: str,
) -> list[dict]:
    """Build LLM messages where the ontology schema governs output structure.

    The user message declares the artifact type, lists required sections,
    specifies mandatory fields, enumerates valid enum values, and provides
    plain-language validation constraints. The LLM fills content only.
    """
    lines: list[str] = [
        f"ARTİFAKT TİPİ: {schema.concept}",
        f"KULLANICI SORUSU: {query}",
        "",
        "ZORUNLU BÖLÜMLER (hepsini üretmek zorundasın, sırayı koru):",
    ]
    for i, section in enumerate(schema.required_sections, 1):
        lines.append(f"  {i}. {section}")

    if schema.mandatory_fields:
        lines.append("")
        lines.append("ZORUNLU ALANLAR (hiçbirini atlama):")
        for fname, fdesc in schema.mandatory_fields:
            lines.append(f"  • {fname}: {fdesc}")

    if schema.valid_values:
        lines.append("")
        lines.append("GEÇERLİ DEĞERLER (yalnızca bu değerleri kullan):")
        for field_name, vals in schema.valid_values:
            lines.append(f"  • {field_name}: {', '.join(vals)}")

    lines.append("")
    lines.append("KISITLAMALAR:")
    for constraint in schema.validation_constraints:
        lines.append(f"  - {constraint}")
    lines.extend([
        "  - Eksik bilgi varsa: ilgili alana 'Bilgi bulunamadı' yaz, alanı silme.",
        "  - Şablon dışı içerik ekleme.",
        "  - Teknik sistem adları veya kişisel veriler yazma.",
    ])

    if prompt_context:
        lines.append("")
        lines.append("ÜRÜN HAFIZASI:")
        lines.append(prompt_context)

    if persona_section:
        lines.append("")
        lines.append(persona_section)

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user",   "content": "\n".join(lines)},
    ]
