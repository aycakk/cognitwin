# CogniTwin

**Ontology-Governed Personal Expert Agent Platform**
*Development of a System for Building Personal Expert Agents*

CogniTwin is a locally-deployable, multi-workspace platform for building **domain-specific expert
agents**. Instead of treating every request as a single-pass prompt, CogniTwin combines **memory**,
**ontology grounding**, **role-aware workflows**, and a **composable validation gate array** inside
one shared architecture — so that agent outputs are grounded, role-appropriate, auditable, and
validated *before* they are returned.

> **Thesis:** Generic AI assistants (ChatGPT, Claude, Claude Code) generate useful text but do not
> enforce domain rules, do not validate their own output against structured knowledge, and are not
> auditable. CogniTwin does not replace a generic LLM — it *wraps* it with grounding, validation,
> and governance to turn it into a trustworthy professional extension.

İstanbul Kültür University · Computer Engineering · Capstone Project · 2026 Spring
Authors: Ayça Kayacalı · Melih Sarp · İlayda Karahan — Advisor: Dr. Yusuf Altunel

---

## Table of Contents
- [Why CogniTwin](#why-cognitwin)
- [Workspaces](#workspaces)
- [Architecture](#architecture)
- [Validation & Governance](#validation--governance)
- [Tech Stack](#tech-stack)
- [Repository Layout](#repository-layout)
- [Getting Started (Docker)](#getting-started-docker)
- [Local Development](#local-development)
- [Configuration](#configuration)
- [Ports](#ports)
- [Running Tests](#running-tests)
- [Limitations](#limitations)
- [License](#license)

---

## Why CogniTwin

Professional work depends on prior documents, decisions, domain rules, and validation constraints
that must hold before an output can be trusted. A generic assistant ignores these and silently
accepts its own output. CogniTwin closes that gap with five design choices:

| | Generic AI Assistant | CogniTwin |
|---|---|---|
| **Domain grounding** | general knowledge only | ChromaDB footprint + RDF/SPARQL |
| **Ontology support** | none | RDF ontologies + SPARQL fact lookup |
| **Validation** | accepts own output | 14-module gate array + REDO loop |
| **Auditability** | not traceable | `gate_metrics.jsonl` + `redo_audit.jsonl` |
| **Role awareness** | one response for everyone | per-workspace pipeline & gate policy |

---

## Workspaces

A single portal opens four self-contained workspaces that **share the same core** (gateway, gate
array, memory, ontology, LLM layer):

| Workspace | Purpose | Pipeline (high level) |
|-----------|---------|------------------------|
| **Student** | Grounded academic Q&A | retrieve → synthesize → verify (9-gate stack) → emit |
| **HR** | Scope-guarded recruitment / ATS | CV extraction → heuristic scoring → response → Supervisor governance |
| **Buyer** | Fashion purchasing analysis | season/category/budget detect → footprint memory → deterministic template (optional gated LLM) |
| **Agile** | Scrum process simulation | sprint context → `ComposerOrchestrator` → DevelopmentTeam (BA → Architect → Developer → Tester) → `C3_AGILE` advisory |

> The **Agile** workspace is not three separate agents. A deterministic, non-LLM
> `ComposerOrchestrator` drives the sprint lifecycle, while a single `DevelopmentTeamAgent`
> internally simulates a four-role team. Validation gates enforce the **Definition of Done** and
> *block* tasks that fail grounding/acceptance checks instead of silently accepting them.

---

## Architecture

```
                        Task Received  (Browser / REST API / Upload)
                                   │
                        PII Masking  (C1_PRIVACY — gateway step, agent never sees raw PII)
                                   │
                        Workspace Routing  (intent → workspace)
        ┌──────────────┬──────────────────┬──────────────┬───────────────┐
     STUDENT          AGILE              HR             BUYER
   vector mem     sprint context     CV extraction   category/season
   ontology ctx   ComposerOrch.      ATS scoring     footprint memory
   StudentAgent   BA→Arch→Dev→Test   HRAgent resp.   Buyer LLM/Fallback
   Gate Array     C3_AGILE (advis.)  Supervisor gov. Structure valid.
        └──────────────┴──────────────────┴──────────────┴───────────────┘
                                   │
                 Output Assembly & Sanitization
                                   │
       Response / Dashboard   +   ChromaDB Footprint Update
```

**Five-stage operating model:** `Task Received → Context Assembly → LLM Execution → Validation →
Learning/Feedback`. This turns an implicit single-pass prompt into a **traceable, auditable
pipeline**.

**Provider-agnostic LLM layer** — switch models with a single environment variable
(`LLM_PROVIDER`). Providers are lazily imported (no hard dependency on cloud SDKs):

- `ollama` *(default — local, offline, zero-cost)*
- `anthropic` *(e.g. `claude-opus-4-8`)*
- `openai`
- `gemini`

---

## Validation & Governance

The architectural centerpiece is a **14-module gate array**. A single `evaluator` runs every gate
and returns `pass/fail` + a deterministic confidence heuristic + a revision hint. A per-role
**policy** decides which gates apply; failures trigger a bounded **REDO** loop (≤ 2) and are written
to a JSONL audit trail.

| Gate | Role |
|------|------|
| `C1` | PII masking |
| `C2` / `C2_DEV` | grounding / dev grounding |
| `C3` | ontology / agile compliance |
| `C4` | hallucination check |
| `C5` | role permission |
| `C6` | anti-sycophancy |
| `C7` | blindspot detection |
| `C8` | acceptance criteria |
| `C9` | ontology attribution |
| `C_STAB` | output stability (jargon-leak + length cap) |
| `A1` | REDO audit loop |
| `evaluator` / `policy` | runs all gates / role → gate map |

> The confidence score is a **deterministic, rule-derived heuristic** — not a trained ML model.

---

## Tech Stack

- **Backend:** FastAPI + Uvicorn (OpenAI-compatible endpoints)
- **LLM runtime:** Ollama (default, local) · Anthropic · OpenAI · Gemini
- **Vector memory:** ChromaDB (use-case-partitioned collections)
- **Ontology:** RDF ontologies via `rdflib` / `owlready2`, queried with SPARQL
- **Frontend:** static HTML portal (served by nginx)
- **Packaging:** Docker Compose
- **Tests:** pytest + a golden-set evaluation harness

---

## Repository Layout

```
cognitwin/
├── src/
│   ├── services/api/      # FastAPI app (app.py) + routers
│   ├── agents/            # ComposerOrchestrator, development_team/ (BA, Architect, Developer, Tester)
│   ├── gates/             # 14 gate modules + evaluator + gate_result
│   ├── governance/        # GATE_POLICY (role → gate map)
│   ├── pipeline/          # student / hr / buyer / agile runners
│   ├── memory/            # ChromaDB-backed stores
│   ├── ontology/          # RDF/SPARQL grounding
│   ├── observability/     # gate_metrics + audit
│   └── core/              # llm_provider.py (provider dispatch)
├── infra/portal/          # index.html + per-workspace UIs + cockpit.html + nginx.conf
├── ontologies/            # RDF/OWL ontology files
├── tests/                 # pytest suites + tests/eval/ (golden eval)
├── generated_projects/    # real artifacts produced by the Agile workspace
├── data/  models/  docs/  scripts/
├── docker-compose.yml  docker-compose.dev.yml  Dockerfile
├── requirements.txt  .env.example
```

---

## Getting Started (Docker)

Recommended path — brings up the API, Ollama (with one-shot model pull), and the portal.

```bash
cp .env.example .env            # adjust if needed (defaults work offline)
docker compose up -d --build
```

Then open the portal:

```
http://localhost:8080
```

The `ollama-bootstrap` service automatically pulls the default model (`llama3.2`). First start may
take a few minutes while the model is downloaded.

Development overlay (live reload / extra config):

```bash
docker compose -f docker-compose.yml -f docker-compose.dev.yml up --build
```

---

## Local Development

Run the API directly with Python (3.11+ recommended):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env

# Make sure a local Ollama is running with the default model:
#   ollama serve
#   ollama pull llama3.2

python -m uvicorn src.services.api.app:app --reload --port 8011
```

The API is then available at `http://localhost:8011` (health check: `/health`). Open the workspace
UIs from `infra/portal/` (e.g. `index.html`, `student_agent.html`, `cockpit.html`).

---

## Configuration

All configuration is via environment variables (see `.env.example`). Key ones:

| Variable | Default | Description |
|----------|---------|-------------|
| `LLM_PROVIDER` | `ollama` | `ollama` \| `anthropic` \| `openai` \| `gemini` |
| `OLLAMA_MODEL` | `llama3.2` | local model pulled/served by Ollama |
| `LLM_MODEL` | — | model id for cloud providers (e.g. `claude-opus-4-8`) |
| `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` | — | required only for the selected cloud provider |
| `AGILE_LLM_PROVIDER` | — | independent provider override for the Agile workspace |
| `STUDENT_RESPONSE_LANGUAGE` | `tr` | Student workspace response language |
| `BUYER_LLM_ENABLED` | `false` | enable the optional, gated Buyer LLM enhancement |
| `N8N_ENABLED` | `true` | toggle HR fire-and-forget webhook dispatch |

---

## Ports

| Service | URL (Docker) | Notes |
|---------|--------------|-------|
| Portal (nginx) | `http://localhost:8080` | main entry point |
| API (FastAPI) | `http://localhost:8600` | container port `8011`, mapped to host `8600` |
| Ollama | `http://localhost:11434` | local LLM runtime |

*(Running locally without Docker, the API is at `http://localhost:8011`.)*

---

## Running Tests

```bash
# full suite
python -m pytest tests/ -q

# governance core (gate subsystem)
python -m pytest tests/test_gates.py tests/test_gate_metrics.py -q

# Student golden evaluation harness (no GPU / cloud required)
python3 tests/eval/run_eval.py
```

**Measured snapshot (2026-06-11):** 78 gate tests · 60 Scrum tests · 42 HR tests · 14 Student
multi-turn + eval tests pass; Buyer 9/10 (1 LLM-mock assertion); Student golden eval = 24 cases,
intent accuracy 87.5% (regex baseline) → PASS (≥ 70%).

---

## Limitations

This is a **prototype**. We are explicit about what is *not* claimed:

- **Artifact writer** module has a test but the source module is not implemented (future work).
- **Evaluation is not at scale** — a working, instrumented golden harness (24 cases), not a large benchmark.
- **`C3_AGILE` is advisory** (non-blocking).
- **Ontology** uses RDF + SPARQL fact lookup — **no OWL reasoning / full SHACL validation** is claimed.
- **n8n** automation is a fire-and-forget webhook; no n8n server ships in the repo.
- **Personalization** is retrieval-grounding based — no full model training.
- **Tenant isolation** is a recruiter-id header heuristic (prototype), not production auth.
- The Student **LLM intent path is OFF by default** and unmeasured; the reported 87.5% is the regex baseline.

---

## License

Academic capstone project. No license is currently specified; contact the authors before reuse.
