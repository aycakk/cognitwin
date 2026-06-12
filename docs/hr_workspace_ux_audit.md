# HR Workspace UX Audit (Phase 1)

Scope: `infra/portal/hr_agent.html` (single-page app, ~4,339 lines). This audit
documents the current recruiter-facing workflows, identifies gaps against a
recruiter-centered (job-package-centered) workflow, and lists unused/duplicated
UI that should be hidden or consolidated in later phases.

This is a **read-only audit**. No backend logic (ATS scoring, Recruiter Weight
Learning, Twin Fidelity, ranking, feedback persistence) is touched.

---

## 1. Candidate Workflow

**Entry points**
- CV upload via chat (`session_upload_cv`) creates/reuses an ATS candidate record.
- ATS Pipeline tab (`profile-overlay` → `tab-ats`) lists all candidates from
  `GET /api/hr/ats/candidates` in a flat table (`renderATSTable`).
- Clicking a row opens `cand-overlay` (`openCandidatePanel`), a 7-step detail panel.

**Candidate detail panel steps** (`candStep(n)`):
1. **İş Paketi** (`_step1_pkg`) — browse/create job packages, select one as
   `_activePkg` (client-side only, lost on reload).
2. **CV Analizi** (`_step2_cv` → `_showEvalDetail`) — shows pre-computed ATS
   scores (technical/experience/role-fit/project/communication/github) and
   missing-information gaps. Read-only, backend-persisted data.
3. **Mülakat Q** (`_step3_interviewQ`) — interview questions are generated via
   the **chat panel** (`_triggerInterviewQInChat`) or pasted manually
   (`_saveManualIQ`), then cached in the ephemeral `_sessionIQs[candidate_id]`
   map. **Lost on page reload.** Not linked to the candidate record.
4. **Scorecard** (`_step4_scorecard` → `_runScorecard`) — `POST
   /api/hr/ats/candidates/{id}/scorecard`, backend-persisted.
5. **Mülakat Notu** (`_step5_evalNotes` → `_runInterviewEval`) — `POST
   .../interview-evaluation`, backend-persisted.
6. **Yetkinlik & Kişilik** (`_step6_competencyPI`) — competency assessment
   (`POST .../competency-assessment`) plus a separate Personality Inventory
   modal (`pi-overlay`, `POST .../personality-inventory`), both
   backend-persisted.
7. **Karşılaştır** (`_step7_compare`) — ad-hoc candidate comparison (`POST
   /api/hr/ats/compare-candidates`) and job-match scoring (`POST
   .../job-match`), both **ephemeral** (results not stored).

**Recruiter feedback** — `cand-actions` row has 3 buttons (Kabul Et / Kısa
Listeye Al / Reddet) calling `submitRecruiterFeedback(decision)` →
`POST /api/hr/recruiter-feedback`, which maps to ATS stage via
`_FEEDBACK_STAGE_MAP` (`accepted→hired`, `rejected→rejected`,
`shortlisted→interview_recommended`) and triggers `refreshAfterFeedback()`.

### Gaps
- A candidate's stage (`Aşama` column) is the **raw ATS pipeline stage**
  (Başvuru/Ön Eleme/AI Analizi/...), which does not map cleanly onto the
  recruiter-facing Waiting/Shortlisted/Interview/Accepted/Rejected mental
  model requested by recruiters.
- No visible link from "candidate" → "which job package they applied for".
  `_activePkg` is a transient UI selection, not a stored assignment.
- Interview questions generated in Step 3 are **not persisted** and not
  visible from the Job Package or ATS table views — recruiters cannot find
  "where the interview question set is" after leaving the candidate panel.

---

## 2. Job Package Workflow

**Current state**
- Job packages are created/listed **only from inside the candidate panel**
  (`_step1_pkg`, lines ~3505-3609): `GET /api/hr/job-packages` lists existing
  packages, a form posts `POST /api/hr/job-packages` to create a new one.
- A second, independent package dropdown exists in **Step 7** (job-match,
  line ~4191) — duplicates the package list fetch for a one-off match score.
- There is **no standalone "Job Packages" workspace/board**. Packages have no
  visible candidate counts, no pipeline view, and no detail page.
- `JobPackage` schema (`hr_schemas.py`) has no link back to candidates — the
  relationship is implicit/non-existent today.

### Gaps
- Recruiters cannot see, per package: how many candidates applied, how many
  are waiting/shortlisted/interviewing/accepted/rejected.
- No mock/seed packages exist — every recruiter starts from zero.
- Package selection happening twice in two different steps (Step 1 and Step
  7) with separate fetches is duplicated functionality.

---

## 3. Interview Workflow

- Interview **question generation** already exists as an isolated LLM prompt
  (`HRAgent.build_cv_interview_prompt`, 5 markdown sections: Teknik, Proje ve
  Deneyim, Problem Çözme, Davranışsal, Takip), but is only reachable via the
  **chat sub-intent** (`interview_questions` / `cv_interview_questions`), not
  as a structured, persisted artifact.
- Step 3 ("Mülakat Q") is the closest UI surface, but stores results in
  `_sessionIQs` (in-memory, per browser tab) — never written to the candidate
  record.
- Step 4 (Scorecard) and Step 5 (Interview Evaluation) ARE backend-persisted,
  but both require the recruiter to have interview question text *already in
  hand* (pasted or generated via chat) — there's no guarantee it still exists
  by the time they get there.

### Gaps
- No "Interview Question Package" concept exists as a stored artifact per
  candidate.
- No automatic trigger: shortlisting a candidate does not generate or store
  an interview package.
- Recruiters have no dedicated place to view a candidate's interview package
  outside of the ephemeral Step 3 view.

---

## 4. Recruiter Feedback Workflow

- `submitRecruiterFeedback(decision, candidate)` and
  `quickRecruiterFeedback(candidateId, decision, ev)` (inline buttons in the
  ATS table, "Hızlı Karar" column) both call `POST
  /api/hr/recruiter-feedback`.
- `_FEEDBACK_STAGE_MAP` translates recruiter decisions
  (accepted/rejected/shortlisted) into ATS stages
  (hired/rejected/interview_recommended) — **this mapping is correct and must
  not change**.
- `refreshAfterFeedback(candidateId)` already re-fetches ATS table, persona,
  fidelity, and footprint sequentially — this is the existing live-refresh
  hook and the natural extension point for Phase 10.
- `_FEEDBACK_LABELS_TR` / `_FEEDBACK_VERB_TR` / `_FEEDBACK_STAGE_DECISION`
  provide consistent Turkish labels and reverse-mapping for button states.

### Gaps
- None structurally — this is the most solid part of the existing UI and the
  right foundation to build live-refresh and pipeline-stage transitions on
  top of, additively.

---

## 5. Persona Workflow

- `RecruiterPersona` (learned scoring-dimension weight preferences,
  informational only) is rendered in `_renderPersonaSection` inside the
  **footprint sidebar's 7th collapsible subsection** ("Karar Ağırlıkları
  (Persona)", `fp-sub-persona`), fetched via `GET
  /api/hr/recruiter-persona/me` and recomputed via `POST
  /api/hr/recruiter-persona/recompute`.
- Shows: learned weight bars per scoring dimension, sample size,
  accepted/rejected counts, confidence level, and per-dimension explanations.

### Gaps
- Buried as the **last of 7 nested accordion subsections** in a sidebar that
  is mostly chat-related ("Footprint" / "Dijital Ayak İzi") — recruiters are
  unlikely to discover it.
- No "Learning Progress" framing (sample size / accepted-rejected counts /
  confidence / fidelity level) is presented together as a single recruiter
  intelligence summary; the pieces exist but are scattered across two
  different subsections (Persona + Twin Fidelity).

---

## 6. Twin Fidelity Workflow

- `_renderTwinFidelitySection` renders inside the **6th footprint subsection**
  ("Dijital İkiz Doğrulaması", `fp-sub-twin`), fetched via `GET
  /api/hr/recruiter-persona/fidelity` and recomputed via `POST
  /api/hr/recruiter-persona/fidelity/recompute`.
- Shows: fidelity level (0-6) + label, decision accuracy, precision/recall,
  score MAE/RMSE, ranking correlation, threshold/explanation alignment, drift
  status, and confusion matrix (TP/FP/TN/FN).
- Explicitly read-only/validation-only — correctly labeled in the UI copy as
  not influencing ATS scoring/ranking. **Must remain untouched.**

### Gaps
- Same discoverability problem as Persona: nested 6 levels deep in an
  accordion sidebar primarily framed around "chat session footprint", not
  "recruiter intelligence about your own decision-making".

---

## 7. Other Modals / Overlays Inventory

| Element | Purpose | Status |
|---|---|---|
| `profile-overlay` (5 tabs: Plan, Analytics, Settings, Compare Plans, ATS) | Billing/usage + ATS pipeline table | ATS tab is core; billing tabs are separate concern (SaaS billing redesign, out of scope here) |
| `cand-overlay` | 7-step candidate detail panel | Core — keep, extend |
| `pi-overlay` | Personality Inventory questionnaire (recruiter-proxy, 25 Qs) | Used from Step 6 — keep, but currently another "hidden 2 levels deep" feature |
| `login-overlay` | Auth (only when `HR_AUTH_ENABLED=true`) | Fine, conditional |
| Footprint sidebar (7 accordion subsections) | Chat-session analytics + Persona + Twin Fidelity crammed together | **Split target for Phase 9** — Persona/Twin Fidelity/Learning Progress should move to a dedicated "Recruiter Intelligence" section |

### Duplicated functionality
- Job package list is fetched independently in **Step 1** and **Step 7**
  (two separate `GET /api/hr/job-packages` calls, two separate render paths).
- "Aşama" (ATS stage) in the table and the recruiter's mental model
  (Waiting/Shortlisted/Interview/Accepted/Rejected) are two different
  vocabularies layered over the same candidate with no visible reconciliation.

### Recruiter confusion points (summary)
1. **No package-centric home view** — recruiters land on a flat candidate
   list with no notion of "which job am I hiring for right now".
2. **Shortlist → Interview Package is a dead end** — clicking shortlist does
   nothing visible beyond a stage-label change; no interview package appears.
3. **Persona / Twin Fidelity / Learning Progress are invisible** — buried in
   a sidebar accordion most recruiters will never expand.
4. **Interview questions vanish** — anything generated in Step 3 disappears
   on reload, with no record of "this candidate's interview pack".
5. **Two job-package pickers** (Step 1 and Step 7) with separate fetches and
   no shared state.

---

## 8. Plan for Phases 2-12 (additive, non-breaking)

- New **additive-only** ATS candidate fields: `job_id`, `pipeline_stage`
  (waiting/shortlisted/interview/accepted/rejected — UI grouping only,
  separate from the existing `stage`/ATSStage which footprint/audit logging
  depends on), `cv_text` (persisted at upload time for reuse by interview
  package generation).
- New **Job Packages workspace** (grid of 4 seeded packages + manually
  created ones, each showing candidate/waiting/shortlisted/interview/
  accepted/rejected counts) and a **Job Package detail page** (kanban by
  `pipeline_stage`).
- New **Interview Question Package** module reusing
  `HRAgent.build_cv_interview_prompt`, auto-triggered on shortlist, persisted
  on the candidate record, regenerable.
- New **Recruiter Intelligence** section consolidating Persona, Twin
  Fidelity, and Learning Progress out of the footprint accordion.
- Extend `refreshAfterFeedback` to also refresh job package counts/board and
  the new Recruiter Intelligence section.

No changes to: `ats_scoring.py` scoring/ranking, `recruiter_weight_learning.py`,
`recruiter_twin_fidelity.py`, or the `recruiter_feedback` persistence calls in
`hr_router.py`.
