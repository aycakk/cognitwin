# HR Workspace UX Refactor — Final Report (Phase 12)

This report summarizes the recruiter-centered workflow refactor delivered
across Phases 2–11. It covers what changed, why, the new screens and
endpoints, the end-to-end candidate journey, and an explicit confirmation
that the protected backend logic listed below was **not modified**.

> **Untouched (verified by inspection + passing test suites):**
> - ATS scoring logic (`src/pipeline/hr/ats_scoring.py` and friends)
> - Recruiter Weight Learning logic (`recruiter_weight_learning.py`)
> - Twin Fidelity calculations (`recruiter_twin_fidelity.py`)
> - ATS ranking algorithms
> - Recruiter feedback persistence (`recruiter_feedback` → `_FEEDBACK_STAGE_MAP`,
>   audit logging, persona/fidelity recompute triggers)
>
> All new fields and endpoints are **additive**. Existing ATS pipeline stages
> (`ATSStage`), the `_FEEDBACK_STAGE_MAP`, and the prompts/gates used for
> interview-question generation (`HRAgent.build_cv_interview_prompt`,
> `hr_runner._gate_pass_interview`) are reused unchanged.

---

## 1. Problems addressed (from Phase 1 audit)

| # | Problem (audit finding) | Fix |
|---|---|---|
| 1 | No package-centric home view | New **İş Paketleri** workspace (grid of job packages with per-stage candidate counts + kanban board per package) |
| 2 | Shortlist → Interview Package was a dead end | Shortlisting now auto-generates and **persists** an Interview Question Package on the candidate record; Step 3 of the candidate panel renders it |
| 3 | Persona / Twin Fidelity / Learning Progress invisible (buried in sidebar accordion) | New **Recruiter Intelligence** workspace surfaces Persona weights, Twin Fidelity validation metrics, and a combined Learning Progress summary (sample size / accepted / rejected / confidence / fidelity level) |
| 4 | Interview questions vanished on reload, not linked to candidate | Interview Question Package is now persisted server-side (`candidate.interview_package`), regenerable on demand |
| 5 | Two disconnected job-package pickers (Step 1 / Step 7), no persisted assignment | Step 1 selection now **persists** `candidate.job_id` via `PATCH /ats/candidates/{id}/job` and is re-synced on every panel open |
| 6 | "Aşama" (raw ATS stage) ≠ recruiter mental model (Waiting/Shortlisted/Interview/Accepted/Rejected) | New additive `pipeline_stage` field drives the kanban columns in the Job Packages workspace, independent of the ATS `stage`/`ATSStage` enum |

---

## 2. Backend changes (additive only)

### `src/pipeline/hr/ats_store.py`
- New candidate fields, all with safe defaults via `_with_new_field_defaults()`:
  - `job_id: str = ""` — links candidate → `JobPackage.package_id`
  - `pipeline_stage: str = "waiting"` — UI grouping (`waiting | shortlisted | interview | accepted | rejected`), independent of `ATSStage`
  - `cv_text: str = ""` — persisted CV text, reused by interview-package generation
  - `interview_package: dict | None = None`
- `create_candidate()` / `get_or_create_candidate()` accept `cv_text`; existing-candidate re-uploads update `cv_text`.
- Legacy records (missing the new keys) load with correct defaults — verified by `test_legacy_record_without_new_fields_gets_defaults`.
- DB-backend (`HR_DB_BACKEND=sqlite`) path safely no-ops unknown fields via `hasattr(c, k)`.

### `src/pipeline/hr/job_package_store.py`
- `seed_default_packages(recruiter_id)` — idempotently creates 4 example
  packages (**Backend Developer**, **Frontend Developer**, **DevOps
  Engineer**, **Data Engineer**) for a new recruiter. No-ops if the recruiter
  already has any package (active or archived), and never overwrites custom
  packages.

### `src/pipeline/hr/interview_package_generator.py` (new)
- `generate_interview_package(candidate_id, cv_text, job_id, job_title, profile_summary)`
  reuses the existing, unchanged `HRAgent.build_cv_interview_prompt()` +
  `hr_runner._gate_pass_interview()` to produce the same 5-section markdown
  the chat panel always produced.
- `_parse_sections()` folds those 5 sections into 4 recruiter-facing
  categories: `technical_questions`, `behavioral_questions`,
  `star_questions`, `follow_up_questions` (plus `raw_markdown`).

### `src/services/api/hr_router.py`
- `GET /job-packages/overview` — seeds default packages, groups all
  candidates by `job_id`, returns per-package `candidate_count` and
  `stage_counts` (waiting/shortlisted/interview/accepted/rejected) plus
  `unassigned_count`.
- `GET /job-packages/{package_id}/board` — kanban columns per
  `pipeline_stage` for one package (404 if package not found).
- `PATCH /ats/candidates/{candidate_id}/job` — persists `job_id` (404 if the
  target package doesn't exist; empty string clears the assignment).
- `GET /ats/candidates/{candidate_id}/interview-package` — 404 if not yet
  generated.
- `POST /ats/candidates/{candidate_id}/interview-package` — generates (or
  regenerates) and persists the package; 400 if the candidate has no
  `cv_text`.
- `recruiter_feedback` (existing endpoint, **stage-mapping logic unchanged**)
  additionally:
  - sets `pipeline_stage` via `_PIPELINE_STAGE_MAP` (`accepted→accepted`,
    `rejected→rejected`, `shortlisted→shortlisted`)
  - on `decision == "shortlisted"` with `cv_text` present, auto-generates the
    interview package and sets `pipeline_stage = "interview"` (best-effort —
    failures are logged, not raised, so feedback persistence always succeeds)

All backend work is covered by **69 passing tests** in `tests/pipeline/hr/`
(plus the pre-existing 36 in `tests/test_hr_phase_*`), run via the
`asyncio.run(hr_router.<endpoint>(...))` pattern with isolated on-disk stores.

---

## 3. Frontend changes (`infra/portal/hr_agent.html`)

### New topbar buttons
- **📋 İş Paketleri** — opens the Job Packages workspace
- **🧠 Recruiter Intelligence** — opens the Recruiter Intelligence workspace

Both reuse the existing `.profile-overlay` / `.profile-modal` / `.modal-hdr`
/ `.modal-body` styling so they look consistent with the existing
Profil & Plan modal.

### Job Packages workspace (`#jobs-overlay`)
- **Grid view** (`_renderJobsGrid`) — fetches `GET /job-packages/overview`,
  renders one card per package: title, seniority/work mode,
  `candidate_count`, and a row of stage chips (Bekliyor / Kısa Liste /
  Mülakat / Kabul / Red) with live counts. Shows `unassigned_count` if > 0.
- **Kanban detail view** (`_renderJobsBoard`) — fetches
  `GET /job-packages/{id}/board`, renders 5 columns
  (waiting/shortlisted/interview/accepted/rejected). Each candidate card
  shows name, final score, and a 📋 indicator if an interview package exists.
  Clicking a card closes the workspace and opens the existing candidate
  detail panel (`openCandidatePanel`) via `_openCandidateFromJobs`.
- "← Tüm Paketler" returns to the grid view.

### Candidate panel — Step 1 (İş Paketi)
- On open, `_activePkg` is now synced from the candidate's persisted
  `job_id` (looked up against the fetched package list), instead of staying
  whatever was last selected for a *different* candidate.
- `_selectPkg`, `_clearPkg`, and `_createPkg` now call the new
  `_persistJobAssignment(jobId)` helper, which `PATCH`es
  `/ats/candidates/{id}/job` and updates the local `_atsData` cache.

### Candidate panel — Step 3 (Mülakat Soru Paketi) — rewritten
Previously this step only handed off to the chat panel and cached raw text
client-side (`_sessionIQs`, lost on reload). It now has three states:

1. **Package exists** (`candidate.interview_package`) — renders the 4
   categories (Teknik / Davranışsal / STAR / Takip) as numbered lists, shows
   the generation timestamp, and offers "Scorecard Oluştur →" and "Yeniden
   Oluştur" (regenerate).
2. **No package, but `cv_text` available** — shows a "📋 Paket Oluştur"
   button that calls `POST /ats/candidates/{id}/interview-package`.
3. **No `cv_text`** — explains that CV text isn't available for
   auto-generation, and falls back to the manual textarea
   (`_saveManualIQ`, unchanged), which still feeds Step 4 (Scorecard) via
   `_sessionIQs`.

`_generateInterviewPackage(cid)` handles both initial generation and
regeneration, updates `_activeCand`/`_atsData` in place, and re-renders Step
3 on success.

### Recruiter Intelligence workspace (`#intel-overlay`)
- **Learning Progress** summary row (5 stat cards): Örnek Boyutu (sample
  size), Kabul, Red, Güven (confidence), İkiz Doğruluğu (fidelity level).
- **Karar Ağırlıkları (Persona)** — same content as the existing sidebar
  "Karar Ağırlıkları (Persona)" subsection (learned weight bars, sample size,
  accepted/rejected counts, confidence badge, explanations).
- **Dijital İkiz Doğrulaması** — same content as the existing sidebar Twin
  Fidelity subsection (fidelity level/label, accuracy/precision/recall/MAE/
  RMSE/correlation/alignment/drift, confusion matrix, "Validated Digital
  Twin" badge at level 6).

**Implementation approach:** rather than relocating the existing sidebar
accordion sections (which risked breaking `_fpToggle` and existing element
IDs), `_renderTwinFidelitySection()` and `_renderPersonaSection()` were
extended with two small helpers, `_setHtmlMulti()` / `_setTextMulti()`, that
write the *same* rendered HTML/text into both the original sidebar elements
(`fp-twin-*`, `fp-persona-*`) **and** the new overlay elements
(`intel-twin-*`, `intel-persona-*`, `intel-lp-*`). Both "↺ Yeniden Hesapla"
buttons work from either location and call the same unchanged
`recomputeTwinFidelity()` / `recomputeRecruiterPersona()` functions. Data
source, computation, and persistence are 100% unchanged — this is a pure
presentation/duplication change.

> The original sidebar Persona/Twin Fidelity subsections were **left in
> place** rather than removed (Phase 8 "hide duplicated UI" was not executed
> in this pass, to minimize risk). They now show identical data to the new
> Recruiter Intelligence workspace.

### Live refresh (`refreshAfterFeedback`)
After any Accept/Shortlist/Reject action, in addition to the existing
`fetchAndRenderATS / fetchAndRenderPersona / fetchAndRenderFidelity /
fetchAndRenderFootprint` calls:
- The candidate panel, if open on the affected candidate, re-renders its
  **currently active step** (so Step 3 immediately shows the
  auto-generated interview package after a shortlist, without navigating
  away and back).
- The Job Packages workspace, if open, re-renders the kanban board (if a
  package detail is open) or the grid (otherwise), so stage counts and
  column membership update immediately.

---

## 4. End-to-end candidate journey (after this refactor)

1. Recruiter uploads a CV in chat → ATS candidate created with `cv_text`
   persisted, `pipeline_stage = "waiting"`, `job_id = ""`.
2. Recruiter opens **📋 İş Paketleri** → sees 4 seeded packages (or their own)
   with an "unassigned" count.
3. Recruiter opens the candidate panel → **Step 1 (İş Paketi)** → selects a
   package → `job_id` persisted immediately. The candidate now appears under
   that package's "Bekliyor" column.
4. Recruiter reviews **Step 2 (CV Analizi)** scores (unchanged, backend
   source of truth).
5. Recruiter clicks **★ Kısa Listeye Al** → `recruiter_feedback`
   (`decision="shortlisted"`) → `pipeline_stage="shortlisted"` → ATS
   `stage="interview_recommended"` (unchanged mapping) → interview package
   auto-generated and persisted → `pipeline_stage="interview"`. Candidate
   moves to the "Mülakat" kanban column.
6. Recruiter opens **Step 3 (Mülakat Soru Paketi)** → sees the 4-category
   question set, generated timestamp, can regenerate.
7. Recruiter proceeds through **Step 4 (Scorecard)** and **Step 5 (Mülakat
   Notu)** as before (unchanged endpoints).
8. Recruiter clicks **✓ Kabul Et** or **✕ Reddet** → `pipeline_stage`
   becomes `accepted`/`rejected`; ATS `stage` becomes `hired`/`rejected`
   (unchanged `_FEEDBACK_STAGE_MAP`). Candidate moves to the corresponding
   kanban column; Job Packages workspace and Recruiter Intelligence numbers
   update live.
9. Recruiter opens **🧠 Recruiter Intelligence** at any time to see Learning
   Progress (sample size, accepted/rejected counts, confidence) alongside
   Persona weights and Twin Fidelity validation — all read-only, all backed
   by the unchanged `recruiter_persona_store` / `recruiter_weight_learning` /
   `recruiter_twin_fidelity` modules.

---

## 5. Validation performed

- `python -m pytest tests/pipeline/hr -q` → **69 passed**
- `python -m pytest tests/pipeline/hr tests/test_hr_phase_b1.py
  tests/test_hr_phase_a5.py tests/test_hr_phase_a.py -q` → **105 passed**
- `node --check` against the extracted `<script>` block of
  `infra/portal/hr_agent.html` → syntax OK after every edit.
- Cross-checked every `getElementById('...')` reference added against the
  new HTML for matching `id="..."` attributes (no missing IDs introduced).
- Verified the new `#jobs-overlay` and `#intel-overlay` `<div>` trees are
  balanced (no unclosed tags).

### Not performed
- **No live browser/UI testing** was done (no headless browser available in
  this environment). The new overlays, kanban interactions, and live-refresh
  wiring should be smoke-tested manually in a browser:
  - Open 📋 İş Paketleri → grid renders → click a package → kanban renders →
    click a candidate card → candidate panel opens with that candidate.
  - In the candidate panel, select/clear a job package in Step 1 and confirm
    it persists across closing/reopening the panel.
  - Shortlist a candidate with a CV and confirm Step 3 shows a generated
    interview package without manual navigation.
  - Open 🧠 Recruiter Intelligence and confirm Learning Progress / Persona /
    Twin Fidelity sections populate (requires at least one recruiter
    decision to have non-empty data).

---

## 6. Files changed/added this phase

**Backend (additive):**
- `src/pipeline/hr/ats_store.py`
- `src/pipeline/hr/job_package_store.py`
- `src/pipeline/hr/interview_package_generator.py` (new)
- `src/services/api/hr_router.py`

**Frontend:**
- `infra/portal/hr_agent.html`

**Tests (new):**
- `tests/pipeline/hr/test_ats_store_pipeline_fields.py`
- `tests/pipeline/hr/test_job_package_store_seed.py`
- `tests/pipeline/hr/test_interview_package_generator.py`
- `tests/pipeline/hr/test_job_package_endpoints.py`

**Docs:**
- `docs/hr_workspace_ux_audit.md` (Phase 1)
- `docs/hr_workspace_phase12_report.md` (this file)
