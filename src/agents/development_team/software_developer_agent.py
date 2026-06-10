"""
src/agents/development_team/software_developer_agent.py
=========================================================
SoftwareDeveloperAgent — owns implementation generation, direct technical
responses, workflow sprint task generation, and SourceCode production.

Step 3 status: DORMANT.
  Not imported by any production code path.
  Wired into DevelopmentTeamAgent.orchestrate() in Step 5.

Responsibilities
----------------
  - Direct technical / debug response generation (LLM call)
  - Workflow sprint task generation from SM plan
  - Structured JSON debug output extraction
  - SourceCode artifact production (typed handoff to TesterAgent)

MUST NOT
--------
  - Build codebase context (infrastructure; injected by runner — Step 3 Correction 2)
  - Inject memory instruction blocks (orchestration — Step 3 Correction 3)
  - Handle execution-phase path (raises ValueError; orchestrator's concern)
  - Handle rules-path strategy (raises ValueError; orchestrator's concern)
  - Evaluate gates (C1-C8) or run REDO loop (TesterAgent — Step 4)
  - Access sprint state
  - Produce AcceptanceCriteria
  - Import from product_owner module

Source mapping — functions copied from existing files
------------------------------------------------------
Every private helper documents its origin file and line number so the
originals can be cleanly removed in Step 5.

  _WORKFLOW_SYSTEM_PROMPT    ← developer_runner.py:216   _DEVELOPER_WORKFLOW_SYSTEM
  _CODEBASE_SYSTEM_PROMPT    ← developer_runner.py:277   _DEVELOPER_SYSTEM_PROMPT
  _generate_workflow_draft() ← developer_runner.py:506   _run_workflow_developer()
  _DEBUG_SCHEMA              ← developer_orchestrator.py:16   _DEBUG_SCHEMA
  _extract_json_block()      ← developer_orchestrator.py:319  _extract_json_block()
  _generate_direct_draft()   ← developer_orchestrator.py:363  _generate_direct_solution()

Source mapping — new capability (does not exist in any existing file)
----------------------------------------------------------------------
  implement()                NEW — main public entry point
  _is_debug_request()        NEW — debug keyword detector

Structural changes from source
-------------------------------
  _generate_workflow_draft():
    - Return type: tuple[str, bool] = (draft, has_fallback) not AgentResponse
    - scope_boundary: from ba_artifact.scope_boundary (tuple → joined str) instead
      of calling _extract_out_of_scope(sm_output, po_output)
    - specialist_block: from technical_design.specialist_block instead of
      calling select_developer_specialist()
    - LLM call: self.chat_fn(model=self.default_model, ...) instead of
      _safe_chat(DEFAULT_MODEL, ...)

  _generate_direct_draft():
    - Return type: tuple[str, bool, bool] = (draft, is_debug_analysis, has_fallback)
      not str
    - codebase_context: explicit parameter instead of memory_context sentinel-guarded
    - system_prompt: from technical_design.system_prompt with _CODEBASE_SYSTEM_PROMPT
      fallback instead of selected inline
    - No system_prompt_override parameter (removed — orchestration concern)
    - No model parameter (removed — uses self.default_model)
    - Includes design_ref block from TechnicalDesign when has_design_sections is True

  _extract_json_block():
    - Promoted from instance method to @staticmethod
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Callable, Optional

from src.agents.capability_manifest import CapabilityManifest
from src.agents.development_team.contracts import (
    BArtifact,
    SourceCode,
    TechnicalDesign,
)
from src.core.llm_config import DEFAULT_MODEL
from src.core.schemas import AgentTask
from src.core.technology_stack import TechnologyStack

logger = logging.getLogger(__name__)

# Detects at least one fenced code block (```...```) in a draft.  Used by the
# workflow path to guarantee real file content is present before returning.
_CODE_BLOCK_RE = re.compile(r"```[^\n`]*\n.*?```", re.DOTALL)

# ---------------------------------------------------------------------------
# Inference parameters — Decision BD-1
# Aligned with legacy path (_safe_chat in pipeline/shared.py).
# Applied to every LLM call inside this agent.
# REDO revision calls (run_redo_loop via TesterAgent) use the bare chat_fn
# without these options, matching the legacy REDO path behaviour.
# ---------------------------------------------------------------------------
_LLM_OPTIONS: dict = {"temperature": 0.15, "top_p": 0.9, "num_predict": 1024}

# Workflow sprint code generation emits a technical plan + full file contents,
# which overruns the 1024-token budget before the mandatory code blocks appear.
# num_predict maps to Anthropic max_tokens in the provider backend.
_WORKFLOW_LLM_OPTIONS: dict = {"temperature": 0.15, "top_p": 0.9, "num_predict": 4096}


# ---------------------------------------------------------------------------
# Structured debug output schema
# Source: developer_orchestrator.py:16  _DEBUG_SCHEMA
# ---------------------------------------------------------------------------

_DEBUG_SCHEMA = """\
{
  "entry_point": "<first route/function called for this request, or empty string>",
  "files_used": ["<relative path from project root, e.g. src/services/api/pipeline.py>"],
  "functions_used": ["<exact function name as it appears in the source>"],
  "execution_path": ["<step 1: description>", "<step 2: description>"],
  "suspected_root_cause": "<concise root cause, or empty string if none found>",
  "evidence": ["<direct quote or line reference from the codebase context>"],
  "fix": "<proposed fix, or empty string>",
  "confidence": 0.0,
  "speculative": false
}"""


# ---------------------------------------------------------------------------
# Developer domain system prompts
# Source: developer_runner.py:216  _DEVELOPER_WORKFLOW_SYSTEM
# ---------------------------------------------------------------------------

_WORKFLOW_SYSTEM_PROMPT = """\
Sen bir Scrum takımında çalışan Developer Agent'sın.
Scrum Master sprint planındaki Sprint-1 hikayelerini teknik olarak gerçekleştirirsin.

ÖNEMLİ: Aşağıdaki örnek farklı bir senaryo (e-ticaret platformu) için hazırlanmıştır.
Sen KULLANICININ SM SPRINT PLANINI kullanarak tamamen ÖZGÜN içerik üretmelisin.
Örnek içeriği kopyalama — sadece FORMAT'ı kullan.

--- FORMAT ÖRNEĞİ (e-ticaret senaryosu) ---

## 💻 Developer Teknik Değerlendirme — Sprint-1

### [S-001] Ürün Listeleme için Teknik Görevler
**Teknik Açıklama:** PostgreSQL'den ürün listesi çeken paginated REST endpoint
**Uygulama Adımları:**
1. `Product` SQLAlchemy modeli + migration oluştur (`id`, `name`, `price`, `stock`, `created_at`)
2. `GET /api/v1/products` endpoint yaz — `?page=` + `?limit=` query param desteği
3. Sayfalama mantığını `offset/limit` ile implemente et, boş sayfa için 200+[] döndür
**Bağımlılıklar:** SQLAlchemy 2.x, Alembic migration, FastAPI QueryParam
**Tahmini Efor:** 6 saat
**Teknoloji Yığını:** Python 3.11, FastAPI, SQLAlchemy, PostgreSQL

### [S-002] Sepete Ekleme için Teknik Görevler
**Teknik Açıklama:** Session bazlı sepet yönetimi + stok kontrolü
**Uygulama Adımları:**
1. `Cart` + `CartItem` modelleri oluştur, `session_id` ile sepet ilişkilendir
2. `POST /api/v1/cart/items` endpoint — body: `{product_id, quantity}`
3. Stok kontrolünü `SELECT FOR UPDATE` ile transaction içinde yap (race condition önleme)
**Bağımlılıklar:** S-001 tamamlanmış olmalı (Product modeli gerekli)
**Tahmini Efor:** 8 saat
**Teknoloji Yığını:** Python 3.11, FastAPI, SQLAlchemy, PostgreSQL

## ⏭️ Kapsam Dışı — Sonraki Sprint
- Ödeme sistemi entegrasyonu (Stripe/iyzico) — açıkça ertelendi, bu sprint dışında
- Kargo takip modülü — sonraki sprint

## ⚠️ Teknik Risk ve Bağımlılıklar
- S-001 bitmeden S-002 başlayamaz (Product modeli bağımlılığı)
- Stok race condition: pessimistic lock zorunlu, optimistic lock yeterli değil

--- FORMAT ÖRNEĞİ SONU ---

KURALLAR:
1. Yukarıdaki örnek E-TİCARET senaryosuna ait. Sen SM planındaki GERÇEK Sprint-1
   hikayelerini kullan — örnek hikaye adlarını kopyalama.
2. SADECE "Sprint: Sprint-1" veya SM planındaki ana hikaye listesindeki S-NNN
   hikayelerini işle. "Sprint Scope Dışı" / "Kapsam Dışı" bölümündeki özellikler
   için teknik görev KESİNLİKLE ÜRETME.
3. Ödeme / payment sistemi Sprint-1 teknik görevlerine KESİNLİKLE dahil edilemez.
   Ödeme varsa sadece "⏭️ Kapsam Dışı" bölümünde bir satır yaz, teknik adım üretme.
4. T-NNN görev ID'si KULLANMA — bu yeni bir proje, stale ID'ler geçersizdir.
5. Bu yeni bir proje — mevcut kod dosyalarına ve eski task listesine referans verme.
6. Teknoloji varsayımı: Python 3.11, FastAPI, SQLAlchemy/PostgreSQL, JWT auth.
7. Türkçe yanıt ver.
8. Her teknik adım spesifik, uygulanabilir ve ölçülebilir olsun.
9. "Bunu hafızamda bulamadım" DEME — SM sprint planı ve PO hikayeleri sana verildi.
10. "Sprint Akış Yönetimi" bir kullanıcı hikayesi değildir — teknik görev olarak ekleme.
"""

# Source: developer_runner.py:277  _DEVELOPER_SYSTEM_PROMPT
# Used as fallback when TechnicalDesign.system_prompt is empty.
_CODEBASE_SYSTEM_PROMPT = """\
Sen bir Scrum takımında görev yapan CogniTwin Developer Agent'sın.
Rol tabanlı çalışırsın — kişisel profil veya dijital ayak izi kullanmazsın.

Bağlam kaynakların:
  • Proje kaynak kodu       (CODEBASE CONTEXT)
  • Sprint durumu           (SPRINT CONTEXT)
  • Ontoloji kısıtları     (developer_ontology.ttl)
  • İş akışı bağlamı       (WORKFLOW CONTEXT) — Scrum Master sprint planı ve
                            Ürün Sahibi hikayeleri. Agile workflow modunda mevcuttur.

TEMEL KURALLAR (İhlal Edilemez):
  1. CODEBASE CONTEXT, SPRINT CONTEXT ve WORKFLOW CONTEXT içinde sağlanan bilgiden yanıt ver.
     WORKFLOW CONTEXT varsa (SM sprint planı / PO hikayeleri), o bağlamı birincil girdi olarak kullan.
  2. Bu YENİ bir proje ise — CODEBASE CONTEXT boş olabilir. Bu normal. Hikayeleri uygula.
  3. Bir fonksiyon veya sınıf adından bahsediyorsan, o isim MUTLAKA CODEBASE CONTEXT içinde olmalı
     VEYA şu anda yazdığın yeni kodda tanımlanmış olmalı.
  4. CODEBASE CONTEXT ve WORKFLOW CONTEXT ikisi de boşsa, YALNIZCA şu yanıtı ver: "Bunu hafızamda bulamadım."
  5. Bağlamda olmayan teknik detayı UYDURMA — halüsinasyon BLOKLANDI.
  6. PII ifşa etme.
  7. JavaScript, React, Node.js gibi açıkça belirtilmeyen teknolojileri KULLANMA.
     Teknoloji: Python 3.11 stdlib. Web arayüzü isteniyorsa: HTML + CSS + JS (vanilla).

KOD ÇIKTISI FORMATI (ZORUNLU):
  Her sprint çıktısı gerçek dosya içeriği içermelidir.
  Dosyaları ```dil:dosyaadı.uzantı formatında yaz:

  ```python:main.py
  # içerik buraya
  ```

  ```python:models.py
  # içerik buraya
  ```

  ```text:requirements.txt
  # içerik buraya
  ```

  ```markdown:README.md
  # içerik buraya
  ```

  KURALI: Minimum 2 dosya üret. Dosya adını MUTLAKA belirt (```python değil, ```python:main.py).
  Kod ve yorumlar İNGİLİZCE olsun. Açıklama metinleri Türkçe olabilir.

Yanıt verirken:
  - WORKFLOW CONTEXT (SM sprint planı) mevcutsa, o plana göre teknik uygulama adımları üret.
  - Ardından KOD DOSYALARI bölümünde gerçek kod içeriğini fenced block olarak yaz.
  - Emin olmadığın teknik detayı "tahmin" olarak işaretle veya yanıt verme.
"""


# ---------------------------------------------------------------------------
# Capability manifest
# ---------------------------------------------------------------------------

_SDA_MANIFEST = CapabilityManifest(
    role="SoftwareDeveloperAgent",
    intents=(
        "implement",
        "generate_direct_draft",
        "generate_workflow_draft",
    ),
    inputs=(
        "ba_artifact",
        "technical_design",
        "codebase_context",
        "workflow_context",
    ),
    outputs=("source_code",),
    gates_consumed=(),          # gate evaluation is TesterAgent's concern (Step 4)
    ontology_classes_referenced=(
        "dev:SourceCode",
        "dev:Implementation",
        "dev:DebugAnalysis",
        "dev:WorkflowTask",
        "dev:SprintImplementation",
    ),
)


# ---------------------------------------------------------------------------
# Code-generation helpers (single-mode merge)
#
# The modular workflow path historically emitted a Turkish prose task plan with
# no fenced code blocks, so write_developer_files() never wrote anything and the
# C8 acceptance-criteria gate found no matching keywords → sprint blocked.
#
# These helpers append a MANDATORY fenced-code instruction to the workflow
# prompt, driven by the project's TechnologyStack, so the SDA now produces both
# the technical plan AND real, runnable file content.  This folds the old
# "legacy code-generating" behaviour into the modular team (single mode).
# ---------------------------------------------------------------------------

def _resolve_stack(raw: dict | None) -> TechnologyStack:
    """Build a TechnologyStack from a raw context dict, falling back to defaults.

    ``raw`` is task.context["technology_stack"] propagated by the sprint loop.
    Unknown / missing values are coerced to defaults by TechnologyStack.from_dict.
    """
    return TechnologyStack.from_dict(raw or {})


def _build_stack_file_guidance(stack: TechnologyStack) -> str:
    """Return expected-filename guidance lines for the given technology stack."""
    lines: list[str] = []

    # Backend
    if stack.backend in ("fastapi", "flask", "django"):
        lines.append("  app.py     — Python backend entry point + route definitions")
        lines.append("  models.py  — ORM model classes (SQLAlchemy / Django ORM)")
    elif stack.backend == "nodejs":
        lines.append("  server.js  — Node.js + Express entry point")
        lines.append("  routes.js  — Express route handlers")
    elif stack.backend == "spring":
        lines.append("  Main.java  — Spring Boot application class")

    # Frontend
    if stack.frontend == "react":
        lines.append("  App.jsx    — React root component (JSX)")
        lines.append("  index.html — HTML shell (React mount point)")
    elif stack.frontend == "vue":
        lines.append("  App.vue    — Vue root single-file component")
        lines.append("  index.html — HTML shell (Vue mount point)")
    elif stack.frontend == "angular":
        lines.append("  app.component.ts — Angular root component")
        lines.append("  index.html       — Angular host page")
    elif stack.frontend == "svelte":
        lines.append("  App.svelte — Svelte root component")
        lines.append("  index.html — HTML shell")
    else:  # html_css_js (default)
        lines.append("  index.html — HTML frontend with inline or linked CSS/JS")
        lines.append("  style.css  — CSS styles (optional)")

    # Database
    if stack.database in ("postgresql", "mysql", "sqlite"):
        lines.append("  schema.sql — CREATE TABLE / migration statements")
    elif stack.database == "mongodb":
        lines.append("  models.py  — MongoDB document schema (or add to existing models.py)")
    elif stack.database == "redis":
        lines.append("  cache.py   — Redis client setup and key helpers")

    return "\n".join(lines) if lines else "  (standard project files for your stack)"


def _build_code_mandate(stack: TechnologyStack) -> str:
    """Return a mandatory fenced-code-block instruction block for the workflow prompt.

    Uses FILENAME fence hints (```app.py) — compatible with
    extract_code_blocks() in sprint_files.py so each file lands with its real
    name in generated_files/.
    """
    file_guidance = _build_stack_file_guidance(stack)
    return (
        "\n\n## 📁 KOD DOSYALARI (ZORUNLU)\n"
        "Teknik plandan SONRA, her hikaye için ÇALIŞAN gerçek dosya içeriğini "
        "fenced kod bloğu olarak yaz.\n\n"
        "TEKNOLOJİ YIĞINI (yalnızca bunları kullan — başka teknolojiye geçme):\n"
        f"  Frontend : {stack.frontend_label}\n"
        f"  Backend  : {stack.backend_label}\n"
        f"  Database : {stack.database_label}\n\n"
        "ZORUNLU ÇIKTI FORMATI:\n"
        "Her dosya, DİL adı değil DOSYA ADI fence-hint'i ile sarılmalı "
        "(böylece doğru adla kaydedilir):\n\n"
        "```app.py\n# complete Python code here\n```\n\n"
        "```index.html\n<!-- complete HTML here -->\n```\n\n"
        "```schema.sql\n-- complete SQL here\n```\n\n"
        f"BU YIĞIN İÇİN BEKLENEN DOSYALAR:\n{file_guidance}\n\n"
        "KURALLAR:\n"
        "1. Fenced kod blokları ZORUNLUDUR. Kod bloğu olmayan yanıt başarısız sayılır.\n"
        "2. Dosya adlarında dizin ayracı kullanma (app.py — src/app.py DEĞİL).\n"
        "3. TAM dosya içeriği yaz. Kısaltma yok, '...' placeholder yok.\n"
        "4. Her dosya sözdizimsel olarak doğru ve doğrudan çalıştırılabilir olmalı.\n"
        "5. Yalnızca yukarıdaki TEKNOLOJİ YIĞINI'ndaki teknolojileri kullan.\n"
        "6. Kod ve kod içi yorumlar İNGİLİZCE; açıklama metinleri Türkçe olabilir.\n"
    )


def _build_code_stub(stack: TechnologyStack, task_title: str) -> str:
    """Return a minimal but valid fenced code block when the LLM produced none.

    Guarantees that write_developer_files() always has at least one file to
    write, so the sprint never hard-blocks on an empty developer output.
    """
    safe_title = (task_title or "sprint task").strip()[:120]
    if stack.backend in ("fastapi", "flask", "django") or stack.backend == "":
        return (
            "\n\n```app.py\n"
            f"# Sprint task: {safe_title}\n"
            "# Developer LLM output unavailable — generated stub.\n"
            "print('Task stub generated by sprint runner')\n"
            "```\n"
        )
    if stack.backend == "nodejs":
        return (
            "\n\n```server.js\n"
            f"// Sprint task: {safe_title}\n"
            "// Developer LLM output unavailable — generated stub.\n"
            "console.log('Task stub generated by sprint runner');\n"
            "```\n"
        )
    return (
        "\n\n```index.html\n"
        f"<!-- Sprint task: {safe_title} -->\n"
        "<!doctype html><html><body><p>Task stub generated by sprint runner</p></body></html>\n"
        "```\n"
    )


# ---------------------------------------------------------------------------
# Agent class
# ---------------------------------------------------------------------------

class SoftwareDeveloperAgent:
    """
    SoftwareDeveloperAgent — produces SourceCode from BArtifact + TechnicalDesign.

    Two execution modes:
    1. Workflow mode (workflow_context non-empty + workflow_step == "developer"):
       Generates sprint task implementations from SM plan + PO stories.
       Uses _WORKFLOW_SYSTEM_PROMPT + technical_design.specialist_block.

    2. Direct mode (default):
       Generates a direct technical response for the developer request.
       When codebase_context contains real source code and the request is a
       debug query, produces structured JSON matching _DEBUG_SCHEMA.
       Otherwise produces prose.

    Guards
    ------
    implement() raises ValueError when ba_artifact.is_execution_phase is True
    or when technical_design.strategy == "rules".  Both cases belong to the
    orchestrator or ArchitectAgent — not to SoftwareDeveloperAgent.

    Always produces a valid SourceCode regardless of LLM availability.
    When chat_fn is None, returns SourceCode with has_fallback=True and
    implementation="".
    """

    def __init__(
        self,
        *,
        chat_fn: Optional[Callable[..., dict[str, Any]]] = None,
        default_model: str = DEFAULT_MODEL,
    ) -> None:
        self.chat_fn       = chat_fn
        self.default_model = default_model

    @classmethod
    def capability_manifest(cls) -> CapabilityManifest:
        return _SDA_MANIFEST

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def implement(
        self,
        task:             AgentTask,
        ba_artifact:      BArtifact,
        technical_design: TechnicalDesign,
        *,
        codebase_context: str = "",
        workflow_context: str = "",
    ) -> SourceCode:
        """
        Produce a SourceCode artifact from BA context and Technical Design.

        Parameters
        ----------
        task              : the full AgentTask (used to detect workflow_step)
        ba_artifact       : output of BusinessAnalystAgent.analyze()
        technical_design  : output of ArchitectAgent.design()
        codebase_context  : pre-built source-code context block injected by the
                            runner (not built here — Step 3 Correction 2)
        workflow_context  : SM sprint plan + PO stories assembled by runner
                            (injected by agile_workflow._step_developer)

        Guards
        ------
        Raises ValueError when ba_artifact.is_execution_phase is True — that
        path belongs to the orchestrator (ArchitectAgent.generate_execution_plan).
        Raises ValueError when technical_design.strategy == "rules" — that path
        belongs to the orchestrator's restructured-prompt route.
        """
        if ba_artifact.is_execution_phase:
            raise ValueError(
                "SoftwareDeveloperAgent.implement() does not handle "
                "execution-phase requests.  Route to "
                "ArchitectAgent.generate_execution_plan() via the orchestrator."
            )
        if technical_design.strategy == "rules":
            raise ValueError(
                "SoftwareDeveloperAgent.implement() does not handle "
                "strategy='rules'.  Route to the restructured-prompt path "
                "in the orchestrator."
            )

        # No LLM available — return minimal valid SourceCode
        if self.chat_fn is None:
            return SourceCode(
                implementation        = "",
                language              = ba_artifact.language,
                task_type             = ba_artifact.task_type,
                is_debug_analysis     = False,
                workflow_mode         = False,
                codebase_context_used = False,
                has_fallback          = True,
            )

        # Determine generation path
        task_ctx    = task.context or {}
        # Workflow mode covers two cases, both of which must emit real code files:
        #   1. Agile workflow developer step (workflow_context + workflow_step).
        #   2. Autonomous sprint execution (source_story_id set by sprint_loop,
        #      no workflow_step) — the path that previously fell into direct mode
        #      and produced prose with no code blocks, blocking the sprint.
        is_workflow = (
            bool(workflow_context.strip())
            and task_ctx.get("workflow_step") == "developer"
        )
        is_sprint_exec = bool(task_ctx.get("source_story_id")) and not is_workflow

        if is_workflow or is_sprint_exec:
            # Resolve the project technology stack propagated by the sprint loop
            # so the workflow draft emits stack-appropriate, runnable code files.
            stack = _resolve_stack(task_ctx.get("technology_stack"))
            draft, has_fallback = self._generate_workflow_draft(
                ba_artifact, technical_design, workflow_context, stack
            )
            return SourceCode(
                implementation        = draft,
                language              = ba_artifact.language,
                task_type             = ba_artifact.task_type,
                is_debug_analysis     = False,
                workflow_mode         = True,
                codebase_context_used = False,
                has_fallback          = has_fallback,
            )

        # Direct implementation path
        draft, is_debug, has_fallback = self._generate_direct_draft(
            ba_artifact, technical_design, codebase_context
        )
        return SourceCode(
            implementation        = draft,
            language              = ba_artifact.language,
            task_type             = ba_artifact.task_type,
            is_debug_analysis     = is_debug,
            workflow_mode         = False,
            codebase_context_used = bool(codebase_context.strip()),
            has_fallback          = has_fallback,
        )

    # ------------------------------------------------------------------
    # Workflow draft generation
    # ------------------------------------------------------------------

    def _generate_workflow_draft(
        self,
        ba_artifact:      BArtifact,
        technical_design: TechnicalDesign,
        workflow_context: str,
        stack:            TechnologyStack | None = None,
    ) -> tuple[str, bool]:
        """
        Generate sprint task implementation text from the SM plan + PO stories.

        Returns (draft, has_fallback).
        Source: developer_runner.py:506  _run_workflow_developer()

        Structural changes from source
        -------------------------------
        - scope_boundary: joined from ba_artifact.scope_boundary (tuple[str, ...])
          instead of calling _extract_out_of_scope(sm_output, po_output)
        - specialist_block: read from technical_design.specialist_block instead of
          calling select_developer_specialist()
        - LLM: self.chat_fn(model=self.default_model) instead of _safe_chat()
        - Return type: (str, bool) instead of AgentResponse
        """
        original = ba_artifact.source_request

        # Build out-of-scope block from BArtifact.scope_boundary.
        # In the original runner, _extract_out_of_scope() returned a "; "-joined str.
        # BArtifact already holds the pre-computed tuple — join it here.
        out_of_scope = "; ".join(ba_artifact.scope_boundary) if ba_artifact.scope_boundary else ""
        if out_of_scope:
            scope_block = (
                "\n\n⛔ KESİN KAPSAM SINIRI (MUTLAKA UYGULA):\n"
                "  Aşağıdaki özellikler Sprint-1 KAPSAMINDA DEĞİLDİR.\n"
                "  Bu özellikler için teknik uygulama görevi KESİNLİKLE ÜRETME.\n"
                "  Sadece '⏭️ Kapsam Dışı' bölümünde bir satırla belirt:\n"
                f"  → {out_of_scope}\n"
            )
        else:
            scope_block = ""

        # Ontology constraints from ArchitectAgent via TechnicalDesign.
        # These are pre-generation constraints queried from software_architect.ttl
        # via rdflib/SPARQL. Injected into the user prompt so the LLM generation
        # is grounded in the architect ontology vocabulary.
        onto_block = ""
        if technical_design.ontology_constraints:
            onto_block = "\nONTOLOJİ KISITLARI (Mimar Ontoloji):\n" + "\n".join(
                f"- {c}" for c in technical_design.ontology_constraints
            ) + "\n"

        user_prompt = (
            f"{workflow_context}"
            f"{scope_block}\n\n"
            f"PROJE İSTEĞİ: {original}\n\n"
            f"{onto_block}"
            "GÖREV: Yukarıdaki Scrum Master sprint planındaki Sprint-1 hikayelerini "
            "(SM planının ana hikaye listesindeki S-NNN ID'leri) kullanarak her biri için "
            "somut teknik uygulama adımları üret.\n"
            "Sprint Scope Dışı / Kapsam Dışı olarak işaretlenmiş özellikler için "
            "teknik görev ÜRETME — sadece '⏭️ Kapsam Dışı' bölümünde listele.\n"
            "Ödeme / payment için hiçbir teknik adım yazma.\n"
            "Teknik plandan SONRA, '📁 KOD DOSYALARI' bölümünde her hikaye için "
            "çalışan gerçek dosya içeriğini fenced kod bloğu olarak yaz."
        )

        # Mandatory code-generation block, driven by the project technology stack.
        # This is what makes the modular workflow path emit real files (single mode).
        resolved_stack = stack or TechnologyStack()
        code_mandate   = _build_code_mandate(resolved_stack)

        # Specialist block comes from ArchitectAgent via TechnicalDesign —
        # not re-computed here (that would duplicate ArchitectAgent's responsibility).
        specialist_block = technical_design.specialist_block or ""
        system_content   = (
            _WORKFLOW_SYSTEM_PROMPT + code_mandate + "\n\n" + specialist_block
            if specialist_block else _WORKFLOW_SYSTEM_PROMPT + code_mandate
        )

        draft        = ""
        has_fallback = False
        try:
            resp  = self.chat_fn(
                model    = self.default_model,
                messages = [
                    {"role": "system", "content": system_content},
                    {"role": "user",   "content": user_prompt},
                ],
                # Larger token budget than _LLM_OPTIONS: the workflow prompt
                # emits a technical plan AND full file contents, so 1024 tokens
                # truncates before the mandatory code blocks are reached.
                options  = _WORKFLOW_LLM_OPTIONS,
            )
            draft = str((resp or {}).get("message", {}).get("content", "") or "").strip()
            if not draft or len(draft.strip()) < 15:
                draft        = "Developer iş akışı çıktısı üretilemedi."
                has_fallback = True
        except Exception as exc:
            logger.warning(
                "SoftwareDeveloperAgent._generate_workflow_draft failed (%s)",
                exc,
            )
            draft        = "Developer iş akışı çıktısı üretilemedi."
            has_fallback = True

        # Guarantee at least one fenced code block so write_developer_files()
        # always has a file to write and the sprint never hard-blocks on empty
        # developer output.  Appends a minimal valid stub when none is present.
        if not _CODE_BLOCK_RE.search(draft):
            draft       += _build_code_stub(resolved_stack, original)
            has_fallback = True

        return draft, has_fallback

    # ------------------------------------------------------------------
    # Direct draft generation
    # ------------------------------------------------------------------

    def _generate_direct_draft(
        self,
        ba_artifact:      BArtifact,
        technical_design: TechnicalDesign,
        codebase_context: str,
    ) -> tuple[str, bool, bool]:
        """
        Generate a direct technical response for the developer request.

        Returns (draft, is_debug_analysis, has_fallback).
        Source: developer_orchestrator.py:363  _generate_direct_solution()

        Structural changes from source
        -------------------------------
        - codebase_context: explicit parameter; has_codebase = bool(codebase_context)
          (no MEMORY_NOT_FOUND sentinel check needed)
        - system_prompt: from technical_design.system_prompt with _CODEBASE_SYSTEM_PROMPT
          fallback; debug analysis path uses its own hardcoded system prompt
        - design_ref block: included in user content when
          technical_design.has_design_sections is True
        - Return type: (str, bool, bool) so implement() can set SourceCode fields
          without re-computing is_debug or has_fallback
        """
        request      = ba_artifact.source_request
        language     = ba_artifact.language
        has_codebase = bool(codebase_context.strip())
        is_debug     = self._is_debug_request(request)

        # Optional design reference from ArchitectAgent
        design_ref = ""
        if technical_design.has_design_sections:
            parts = []
            if technical_design.component_design:
                parts.append(
                    f"## Component Design\n{technical_design.component_design}"
                )
            if technical_design.api_design:
                parts.append(
                    f"## API Design\n{technical_design.api_design}"
                )
            if parts:
                design_ref = "\n\nDESIGN REFERENCE:\n" + "\n\n".join(parts)

        # ── Structured JSON debug analysis path ─────────────────────────────
        # Activated only when real codebase source code is present AND the
        # request is a debug/bug query.  Uses a dedicated hardcoded system
        # prompt so the LLM returns machine-parseable analysis.
        if has_codebase and is_debug:
            debug_system_prompt = (
                "You are the CogniTwin Developer Agent performing a structured "
                "code analysis.\n"
                "You will be given source code from the actual repository.\n"
                "Return ONLY a single raw JSON object — no prose, no markdown, "
                "no code fences.\n"
                "The JSON must match this exact schema:\n"
                + _DEBUG_SCHEMA
                + "\n\nRules:\n"
                "- Only include files and functions that explicitly appear in "
                "the CODEBASE CONTEXT.\n"
                "- If a file or function is not visible in the context, do not "
                "invent it.\n"
                "- Set speculative=true if you cannot find direct textual evidence.\n"
                "- confidence must be between 0.0 and 1.0.\n"
                "- evidence items must be direct quotes or identifiers from the "
                "source code shown."
            )
            user_prompt = (
                f"REQUEST: {request}{design_ref}\n\n"
                "CODEBASE CONTEXT (only use what is shown here):\n"
                f"{codebase_context}"
            )
            try:
                response = self.chat_fn(
                    model    = self.default_model,
                    messages = [
                        {"role": "system", "content": debug_system_prompt},
                        {"role": "user",   "content": user_prompt},
                    ],
                    options  = _LLM_OPTIONS,
                )
                raw = str(
                    (response or {}).get("message", {}).get("content", "")
                ).strip()
                if not raw:
                    raise ValueError("Empty debug response from LLM")

                # Try to extract a clean JSON block.
                # If extraction fails return raw prose — never silently drop.
                json_str = self._extract_json_block(raw)
                if json_str:
                    return json_str, True, False
                return raw, False, False

            except Exception as exc:
                logger.warning(
                    "SoftwareDeveloperAgent._generate_direct_draft (debug) "
                    "failed (%s)",
                    exc,
                )
                if language == "tr":
                    return (
                        f"Dogrudan teknik yanit uretilemedi ({exc}).",
                        False,
                        True,
                    )
                return (
                    f"Direct technical response could not be generated ({exc}).",
                    False,
                    True,
                )

        # ── Prose response path ─────────────────────────────────────────────
        base_system = technical_design.system_prompt or _CODEBASE_SYSTEM_PROMPT

        # Ontology constraints from ArchitectAgent via TechnicalDesign.
        # Queried from software_architect.ttl before this call. Injected into
        # the user prompt to ground implementation in architect ontology vocabulary.
        onto_block_direct = ""
        if technical_design.ontology_constraints:
            onto_block_direct = "\nONTOLOJİ KISITLARI (Mimar Ontoloji):\n" + "\n".join(
                f"- {c}" for c in technical_design.ontology_constraints
            ) + "\n\n"

        if language == "tr":
            user_prompt = (
                "Asagidaki istege dogrudan teknik cevap ver.\n\n"
                f"ISTEK:\n{request}{design_ref}\n\n"
                f"{onto_block_direct}"
                "CODEBASE BAGLAMI:\n"
                f"{codebase_context}"
            )
        else:
            user_prompt = (
                "Provide a direct technical response for this request.\n\n"
                f"REQUEST:\n{request}{design_ref}\n\n"
                f"{onto_block_direct}"
                "CODEBASE CONTEXT:\n"
                f"{codebase_context}"
            )

        try:
            response = self.chat_fn(
                model    = self.default_model,
                messages = [
                    {"role": "system", "content": base_system},
                    {"role": "user",   "content": user_prompt},
                ],
                options  = _LLM_OPTIONS,
            )
            raw = str(
                (response or {}).get("message", {}).get("content", "")
            ).strip()
            if not raw:
                raise ValueError("Empty prose response from LLM")
            return raw, False, False

        except Exception as exc:
            logger.warning(
                "SoftwareDeveloperAgent._generate_direct_draft (prose) "
                "failed (%s)",
                exc,
            )
            if language == "tr":
                return (
                    f"Dogrudan teknik yanit uretilemedi ({exc}).",
                    False,
                    True,
                )
            return (
                f"Direct technical response could not be generated ({exc}).",
                False,
                True,
            )

    # ------------------------------------------------------------------
    # JSON extraction
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_json_block(text: str) -> str:
        """
        Extract the first valid JSON object from an LLM response.

        llama3.2 often wraps JSON in prose or code fences.  Three attempts:
          1. Direct parse — model output is already clean JSON.
          2. ```json ... ``` fence — extract inner block.
          3. First { ... } span — pull outermost braces regardless of fencing.

        Returns the raw JSON string if a valid object is found, else "".
        Source: developer_orchestrator.py:319  _extract_json_block()
        Structural change: promoted from instance method to @staticmethod.
        """
        stripped = text.strip()

        # Attempt 1: already clean JSON
        try:
            json.loads(stripped)
            return stripped
        except (json.JSONDecodeError, ValueError):
            pass

        # Attempt 2: fenced block  ```json ... ``` or ``` ... ```
        m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", stripped, re.DOTALL)
        if m:
            candidate = m.group(1).strip()
            try:
                json.loads(candidate)
                return candidate
            except (json.JSONDecodeError, ValueError):
                pass

        # Attempt 3: outermost { ... } span
        start = stripped.find("{")
        end   = stripped.rfind("}")
        if start != -1 and end > start:
            candidate = stripped[start : end + 1]
            try:
                json.loads(candidate)
                return candidate
            except (json.JSONDecodeError, ValueError):
                pass

        return ""

    # ------------------------------------------------------------------
    # Debug request detection
    # ------------------------------------------------------------------

    @staticmethod
    def _is_debug_request(request_text: str) -> bool:
        """
        Return True when the request text contains debug/bug-fix intent.

        Source: inline detection in developer_orchestrator.py:248-252
        (_generate_direct_solution — is_debug computation block).
        Extracted to a static method for testability.
        """
        _DEBUG_HINTS = (
            "debug", "bug", "fix", "hata", "error", "exception",
            "traceback", "stack trace", "neden çalışmıyor",
            "neden calısmiyor", "why is it failing", "why does it fail",
        )
        lower = (request_text or "").lower()
        return any(hint in lower for hint in _DEBUG_HINTS)
