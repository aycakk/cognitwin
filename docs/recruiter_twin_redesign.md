# Recruiter Digital Twin Redesign — Architecture & Roadmap

Audience: HR Workspace (`infra/portal/hr_agent.html`) + `src/pipeline/hr/*` +
`src/services/api/hr_router.py`. This is a design document — **no code has
been changed**. It audits the current ATS-centric workflow and specifies the
target Recruiter Digital Twin workflow, reusing the substantial pipeline
infrastructure that already exists.

---

## 0. What already exists (do not rebuild)

The codebase already has most of the *building blocks* the target experience
needs — they are just not orchestrated or surfaced as a single Twin decision:

| Capability | Module | Status |
|---|---|---|
| ATS scoring (technical/experience/role-fit/project/github/communication, decision POSITIVE/REVIEW/NEGATIVE) | `ats_scoring.py` | wired, automatic on upload |
| Job-package ↔ candidate match (skills/experience/seniority, `proceed_to_screening / review_needed / likely_misaligned`, strengths/risks, role-fit narrative) | `job_package_matching.py` (`run_job_match`), endpoint `POST /ats/candidates/{id}/job-match` | wired, **manual trigger only** (Step 7) |
| Interview question generation (technical/behavioral/STAR/follow-up) | `interview_package_generator.py`, `_build_interview_package()` (hr_router.py:~1480) | auto-runs **only** on `recruiter-feedback decision=shortlisted` |
| Interview scorecard (criteria + rubric) | `interview_scorecard.py`, `POST /ats/candidates/{id}/scorecard` | wired, **manual trigger only** (Step 4) |
| Interview evaluation notes | `interview_evaluation.py`, `POST .../interview-evaluation` | wired, **manual trigger only** (Step 5) |
| Competency + personality assessment | `competency_assessment.py`, `personality_inventory.py` | wired, **manual trigger only** (Step 6) |
| Recruiter Persona / weight learning (Cohen's d on accept/reject feedback) | `recruiter_weight_learning.py`, `GET/POST /recruiter-persona/*` | wired, informational only |
| Twin Fidelity (read-only validation: would-a-twin-have-matched) | `recruiter_twin_fidelity.py`, `GET/POST /recruiter-persona/fidelity*` | wired, informational only |
| Recruiter feedback → pipeline_stage + audit log | `recruiter_feedback` endpoint, `_FEEDBACK_STAGE_MAP`, `_PIPELINE_STAGE_MAP`, `audit_logger.log_candidate_event` | wired |
| Job package store, board (kanban by `pipeline_stage`) | `job_package_store.py`, `/job-packages/*`, `/job-packages/{id}/board` | wired |

**Conclusion:** the gap is not "we lack AI capability" — it's that every one
of these is a *manual button* in a 7-step candidate wizard
([hr_workspace_ux_audit.md](hr_workspace_ux_audit.md)), and there is no single
object that says "here is the Twin's recommendation, with confidence and
reasoning, for what to do with this candidate next."

---

## 1. Audit — current manual workflow → disposition

Current candidate panel (`candStep(1..7)` in `hr_agent.html`):

| # | Step | Current trigger | Disposition |
|---|---|---|---|
| 1 | İş Paketi (manual package picker/creator) | Recruiter browses/selects | **Automate** → Twin recommends best package (Feature 2); recruiter can still override (keep the picker as an "override" affordance) |
| 2 | CV Analizi (ATS score display) | Automatic on upload | **Keep automatic**, fold into Copilot summary |
| 3 | Mülakat Q (interview questions via chat, ephemeral, not persisted) | Manual chat command | **Automate + persist** — generated automatically when Twin recommends INTERVIEW (Feature 4), using the *already-built* `interview_package_generator` |
| 4 | Scorecard | Manual button | **Automate** — generate alongside interview questions when Twin recommends INTERVIEW (Feature 5) |
| 5 | Mülakat Notu (post-interview eval) | Manual button | **Keep human** — this is the recruiter's record of an interview that hasn't happened yet at recommendation time. Stays a manual step, but moves *after* the interview, triggered from the Copilot "Log Interview Outcome" action |
| 6 | Yetkinlik & Kişilik | Manual button | **Keep human-triggered, but suggested** — Twin can flag "recommended" when ATS `role_fit_score` is borderline; recruiter clicks to run it |
| 7 | Karşılaştır + job-match (ephemeral) | Manual button | **Automate the job-match half** (folds into Feature 1/2); **keep Karşılaştır** as an explicit human tool for shortlist disambiguation |
| — | 3 feedback buttons (Kabul/Kısa Liste/Reddet) | Manual, always | **Keep human** — this is the approval gate. Becomes "Approve / Override" against the Twin's recommendation rather than a blind decision |

### Net effect
- **Disappears as a separate manual step:** package selection, interview
  question generation, scorecard generation, job-match running.
- **Becomes automatic (Twin-driven), recruiter-reviewed:** candidate
  classification (REJECT/SHORTLIST/INTERVIEW/ACCEPT), package recommendation,
  interview prep (summary/strengths/weaknesses/risks/focus areas/difficulty),
  question set, scorecard rubric.
- **Stays human:** final approve/override decision, post-interview evaluation
  notes, optional deep-dive tools (competency/personality/compare).

---

## 2. New UX Design — "Recruiter Copilot" candidate screen

Replaces the 7-step wizard with a **single-screen review surface**, opened the
moment a CV finishes processing (instead of landing on Step 1/İş Paketi):

```
┌─────────────────────────────────────────────────────────────────┐
│ Derya Aksu · derya.aksu@example.com          ATS Score: 67.4 (REVIEW) │
├─────────────────────────────────────────────────────────────────┤
│ 🤖 RECRUITER TWIN RECOMMENDATION                                  │
│                                                                    │
│   → INTERVIEW            confidence 91%                           │
│                                                                    │
│   Reasoning:                                                       │
│    • Similar to 3 previously accepted backend candidates           │
│    • ATS score 67.4 above your historical interview threshold (62) │
│    • GitHub portfolio matches preferred stack (FastAPI, Docker)     │
│                                                                    │
│   [ Approve ]   [ Override ▾ ]   [ Reject Recommendation ]        │
├─────────────────────────────────────────────────────────────────┤
│ 📦 PACKAGE RECOMMENDATION                                          │
│   Junior Backend Developer — confidence 89%                       │
│   Match: 5/5 required skills · experience: Güçlü eşleşme           │
│   [ Use this package ]   [ Choose different package ▾ ]            │
├─────────────────────────────────────────────────────────────────┤
│ 🎯 INTERVIEW READINESS (auto-generated, shown only if INTERVIEW/   │
│    ACCEPT)                                                         │
│   Summary · Strengths · Weaknesses · Risk Areas ·                  │
│   Focus Areas · Difficulty: Mid                                    │
│                                                                    │
│   Generated Questions: 4 Technical · 3 Behavioral ·                │
│   2 Project · 2 Risk-Validation        [ View all / regenerate ]   │
│                                                                    │
│   Scorecard: Backend Eng · DB Design · Communication ·             │
│   Problem Solving · System Design       [ View rubric ]            │
├─────────────────────────────────────────────────────────────────┤
│ ⚠ RISK ANALYSIS         (existing missing_information / ATS risks) │
├─────────────────────────────────────────────────────────────────┤
│ Tools: [ Compare with other candidates ]  [ Run competency/PI ]    │
└─────────────────────────────────────────────────────────────────┘
```

**Approve** → calls existing `POST /recruiter-feedback` with the Twin's
recommendation mapped to a decision (`INTERVIEW`→`shortlisted`,
`ACCEPT`→`accepted`, `REJECT`→`rejected`; `SHORTLIST` is treated as
`shortlisted` too — see §4 for the 4-vs-3 vocabulary mapping), **plus** a new
`twin_recommendation` field so the learning loop can record agreement.

**Override** → opens a small menu with the other 3 outcomes; selecting one
calls the same endpoint with the recruiter's chosen decision — the mismatch
is what the learning loop tracks.

**Job Packages workspace** changes minimally: the kanban board is unchanged,
but cards now show a small 🤖 badge with the Twin's recommended stage when it
differs from the current `pipeline_stage` (drift indicator), and the
"unassigned" bucket becomes "Awaiting Twin review" once auto-classification
ships.

---

## 3. New Workflow Architecture

### 3.1 Pipeline (replaces the post-upload "do nothing" behaviour)

```
POST /session/upload-cv
  ├─ _extract_pdf, _detect_candidate_name           (existing)
  ├─ ats_store.get_or_create_candidate              (existing)
  ├─ run_hr_pipeline → ats_scoring.score_candidate  (existing, async via session/chat
  │                                                    today — see 3.2 for upload-time trigger)
  ├─ NEW: twin_decision_engine.evaluate_candidate(record, recruiter_id, tenant_id)
  │     → TwinDecision { recommendation, confidence, reasoning[] }
  ├─ NEW: job_package_matching.recommend_package(record, candidate's tenant packages)
  │     → loops job_package_store.load_packages(recruiter_id) through run_job_match,
  │       picks the package with highest requirements_match_pct AND
  │       recommendation == "proceed_to_screening" (else best review_needed)
  ├─ IF recommendation in (INTERVIEW, ACCEPT):
  │     ├─ _build_interview_package()         (existing, currently feedback-only)
  │     ├─ interview_scorecard.generate(...)  (existing, currently manual-only)
  │     └─ candidate "Interview Readiness" block = {summary, strengths,
  │           weaknesses, risk_areas, focus_areas, difficulty}
  │           — NEW small synthesis step (Feature 3), reuses the same LLM
  │           narrative call already made inside run_job_match /
  │           interview_package_generator (no new LLM plumbing)
  └─ Persist all of the above onto the ATS candidate record (ats_store.update_candidate):
        twin_decision, package_recommendation, interview_prep,
        interview_package, scorecard
```

### 3.2 Where this runs (practical constraint)

`/session/upload-cv` today is a synchronous request/response (PDF → text →
candidate record). ATS scoring itself currently happens inside
`run_hr_pipeline` during the **first** `/session/chat` turn, not at upload
time. Two options, both reusing existing async plumbing:

- **Option A (recommended for MVP):** keep scoring on first chat turn, but
  immediately *after* `ats_scoring.score_candidate()` succeeds inside
  `run_hr_pipeline`, call the new orchestration step synchronously (it's all
  deterministic + one LLM call, same budget class as the existing scoring
  call). The frontend's existing "CV extracted successfully" message is
  followed by "🤖 Twin analysis ready" in the same turn.
- **Option B:** trigger orchestration via `BackgroundTasks` from
  `/session/upload-cv` and poll/`GET /ats/candidates/{id}` for
  `twin_decision != null`. More resilient but adds a polling UI state.

Given the existing `run_in_executor` pattern already used to keep the agile
pipeline non-blocking (see project memory: *Agile workflow hang root cause*),
**Option A** following the same pattern is the lower-risk choice.

---

## 4. Recruiter Twin Architecture (Feature 1)

New module: `src/pipeline/hr/twin_decision_engine.py` — pure, deterministic +
one optional LLM narrative call (mirrors `job_package_matching.py`'s shape).

```python
@dataclass
class TwinDecision:
    recommendation: str        # REJECT | SHORTLIST | INTERVIEW | ACCEPT
    confidence: float           # 0-100
    reasoning: list[str]
    based_on: dict               # {ats_decision, ats_final_score, persona_alignment,
                                  #  history_match_count, threshold_used}
    disclaimer: str = TWIN_DECISION_DISCLAIMER


def evaluate_candidate(candidate: dict, recruiter_id: str, tenant_id: str) -> TwinDecision:
    ...
```

### 4.1 Inputs (all already computed/stored — no new data collection)

1. **ATS result** — `candidate["scores"]["final_score"]`,
   `candidate["decision"]` (POSITIVE/REVIEW/NEGATIVE), `missing_information`.
2. **Recruiter Persona** — `recruiter_persona_store.load_persona(recruiter_id)`
   → `learned_weights` + `weight_learning_confidence`. Re-score
   `final_score` using the recruiter's *learned* weights instead of ATS
   defaults when `confidence_label != "insufficient_data"` (this is exactly
   what `recruiter_twin_fidelity._twin_score()` already computes for
   validation — reuse that scoring function, don't duplicate it).
3. **Recruiter history alignment** — `audit_logger.read_recruiter_feedback_events(recruiter_id)`:
   count how many *previously accepted/shortlisted* candidates had a
   `score_breakdown` profile cosine-similar to this candidate's (simple dot
   product over the 6 dimensions, already normalized 0-100 — no new library).
4. **Threshold** — derive an "interview threshold" from the recruiter's own
   history: median `final_score` of `accepted ∪ shortlisted` events (falls
   back to the ATS default 50/80 thresholds with `_MIN_SAMPLE_SIZE` guard,
   same constant already used in `recruiter_weight_learning.py`).

### 4.2 Decision rule (deterministic, explainable)

```
twin_score = persona-reweighted final_score (input 2)

if twin_score >= recruiter_accept_threshold (e.g. p75 of accepted scores):
    recommendation = ACCEPT
elif twin_score >= recruiter_interview_threshold (median of accepted/shortlisted):
    recommendation = INTERVIEW
elif twin_score >= recruiter_shortlist_threshold (median of shortlisted-only, or ATS REVIEW floor):
    recommendation = SHORTLIST
else:
    recommendation = REJECT

confidence = f(weight_learning_confidence.confidence_level,
                |twin_score - nearest_threshold|,
                history_match_count)
```

Every threshold above degrades gracefully to the **mirrored ATS constants**
(`_ATS_POSITIVE_THRESHOLD = 80`, `_ATS_REVIEW_THRESHOLD = 50`) when the
recruiter has `insufficient_data` — i.e. a brand-new recruiter sees Twin
output equivalent to "ATS POSITIVE→ACCEPT-suggestion,
REVIEW→INTERVIEW-suggestion, NEGATIVE→REJECT", with confidence capped low and
`reasoning` saying so explicitly. This guarantees the feature works on day
one (capstone demo) and gets sharper as `recruiter_feedback` accumulates.

### 4.3 `reasoning[]` generation

Deterministic bullet templates from the inputs above — **no LLM needed for
the headline reasons** (keeps it fast, cheap, and reproducible):

- `"ATS score {final_score} ({decision})"`
- `"Re-weighted using your historical preferences (confidence: {label})"` — only if persona confidence ≥ low
- `"Similar to {n} previously {accepted/shortlisted} candidates"` — only if `history_match_count > 0`
- `"GitHub/portfolio signal: {github_score}/100"` — only if package requires GitHub-relevant skills (cross-reference §5 package match `matched_skills`)
- One LLM-generated sentence (optional, same pattern as
  `job_package_matching._build_narrative_prompt`) summarizing role fit —
  reuse the LLM call already made for the package recommendation (§5) rather
  than issuing a second one.

### 4.4 Vocabulary bridge (4 Twin outcomes ↔ 3 existing recruiter decisions)

`recruiter_feedback`'s `_FEEDBACK_STAGE_MAP` only knows
`accepted/rejected/shortlisted`. The Twin's `INTERVIEW` and `ACCEPT` both need
homes:

| Twin recommendation | `recruiter_feedback.decision` on Approve | ATS `stage` | `pipeline_stage` |
|---|---|---|---|
| REJECT | `rejected` | `rejected` | `rejected` |
| SHORTLIST | `shortlisted` | `interview_recommended` | `shortlisted` |
| INTERVIEW | `shortlisted` *(unchanged mapping — already auto-generates the interview package)* | `interview_recommended` | `interview` *(NEW: when Twin says INTERVIEW, set `pipeline_stage="interview"` directly instead of `"shortlisted"` — one extra branch in the existing `_PIPELINE_STAGE_MAP` keyed by `twin_recommendation`)* |
| ACCEPT | `accepted` | `hired` | `accepted` |

No changes to `_FEEDBACK_STAGE_MAP` values — only one additional conditional
in `recruiter_feedback` so `INTERVIEW`-sourced approvals land directly in the
`interview` column instead of `shortlisted`.

---

## 5. Interview Generation Architecture (Features 3 & 4)

**Both already implemented** — the redesign is *when* they run, not *what*
they do.

- **Feature 4 (questions)**: `interview_package_generator.generate_interview_package()`
  already takes `cv_text`, candidate scores, and (optionally) `job_context`.
  For "candidate-specific" questions referencing CV claims (FastAPI,
  PostgreSQL examples in the prompt), pass the **package recommendation's
  `matched_skills`** (§3.1) as `job_context` — this is the missing link that
  makes questions reference the *recommended job's* required skills, not just
  generic CV content. No signature change needed; `job_context` is already a
  parameter.

- **Feature 3 (interview prep summary)**: NEW thin synthesis on top of
  existing data — `summary` (1-2 sentences from `role_fit_assessment`,
  already produced by `run_job_match`), `strengths`/`weaknesses`/`risk_areas`
  (already produced by `run_job_match` as `strength_areas`/`risk_areas`, plus
  `missing_information` from ATS), `focus_areas` (derived: missing_skills ∩
  required_skills from the package match), `difficulty` (derived from
  `package.seniority` + ATS `decision`: NEGATIVE/REVIEW→easier probing
  questions, POSITIVE→deeper system-design questions). **No new LLM call** —
  this is a reshaping of `JobMatchReport` + `scores` + `missing_information`
  into the "Interview Readiness" card.

Trigger: both run automatically (§3.1) when `TwinDecision.recommendation in
(INTERVIEW, ACCEPT)`.

---

## 6. Candidate Evaluation Architecture (Feature 5)

`interview_scorecard.py` already generates criteria + rubric
(`POST /ats/candidates/{id}/scorecard`) — confirm its current criteria set
covers the requested example (Backend Engineering, Database Design,
Communication, Problem Solving, System Design); if its existing criteria are
generic, parameterize it with the **package recommendation's `title` +
`required_skills`** (same input already passed to `_build_interview_package`)
so the rubric is package-specific (e.g. "Backend Engineering" criterion
weighted toward the matched_skills list). This is the same "auto-trigger,
existing logic" pattern as §5 — store the result on
`candidate["scorecard"]` at the same orchestration step.

---

## 7. Learning Architecture (Feature 7)

Existing learning loop (`recruiter_weight_learning.py` +
`recruiter_twin_fidelity.py`) already reads `recruiter_feedback` events with
`score_breakdown`. Extend the **event**, not the engines:

`audit_logger.log_candidate_event()` gains one new optional field:

```python
def log_candidate_event(
    recruiter_id, *, candidate_name, decision, score=None,
    action_type="recruiter_feedback", score_breakdown=None,
    twin_recommendation: str | None = None,   # NEW
    twin_confidence: float | None = None,     # NEW
):
    record = {... existing fields ...,
              "twin_recommendation": twin_recommendation,
              "twin_confidence": twin_confidence}
```

`recruiter_feedback` endpoint passes
`twin_recommendation=record.get("twin_decision", {}).get("recommendation")`
and `twin_confidence=...` (read from the persisted `twin_decision` on the
candidate record, §3.1).

**Agreement / Override** is then a pure derived field, computed wherever
needed (persona recompute, a new "Twin Performance" panel):

```python
agreement = (twin_recommendation_to_decision(twin_recommendation) == recruiter_decision)
```

`recruiter_twin_fidelity.py` already has the machinery
(`decision_accuracy`, `fidelity_level`, drift detection over time-halves) —
extend its event reader to additionally compute **agreement_rate** and
**override_rate** from the new fields, surfaced via the existing
`GET /recruiter-persona/fidelity` endpoint (additive fields, no breaking
change). `recruiter_weight_learning.py`'s Cohen's-d weight learning is
unaffected — it already learns from `score_breakdown` vs `decision`,
independent of the Twin's own recommendation.

This closes the loop **without new storage** (JSONL append-only, same files,
same `audit_logger` API) and **without new schemas** beyond the Twin
artifacts already being persisted onto the candidate record in §3.1.

---

## 8. Recruiter Autonomy Levels (Feature 8)

New field on `RecruiterPersona` (or `RecruiterProfile`,
`recruiter_profile_store.py`): `autonomy_level: int = 1`. Set via a settings
toggle in the Copilot dashboard header.

| Level | Behaviour | What changes in §3.1 orchestration |
|---|---|---|
| **1 — Recommendation Only** (default) | Twin computes & displays everything in §2; recruiter clicks Approve/Override for *every* candidate. Nothing auto-writes to `pipeline_stage` beyond the orchestration's own persisted `twin_decision`/`interview_prep` fields (which are advisory, not pipeline-affecting). | No `recruiter-feedback` call is made automatically. |
| **2 — Automatic Shortlist Suggestions** | If `recommendation in (SHORTLIST, INTERVIEW)` **and** `confidence >= 80` **and** persona `confidence_label != "insufficient_data"`, the system pre-stages the candidate (`pipeline_stage` set per §4.4 table) but flags it `pending_approval=true` — it shows up in the relevant kanban column with a "🤖 pending review" badge instead of sitting in "unassigned". REJECT/ACCEPT never auto-stage at this level. | One conditional `_ats_upd(..., pipeline_stage=..., pending_approval=True)` call after orchestration, gated on confidence. |
| **3 — Autonomous Recruiter Assistant** | All four recommendations (including ACCEPT/REJECT) auto-stage with `pending_approval=true`, interview prep + questions + scorecard are pre-generated and attached, and a digest notification ("Twin processed 5 new candidates — 2 ready for interview, 1 rejected, review needed") is logged via `audit_logger.log_automation_event`. | Same conditional as Level 2 but unconditional on recommendation type; adds a digest log entry. |

**Invariant across all 3 levels (per requirements):** `pending_approval=true`
records do **not** trigger `_FEEDBACK_STAGE_MAP`/`_PIPELINE_STAGE_MAP` writes,
do **not** send outreach emails, and do **not** count as `recruiter_feedback`
events for the learning loop (§7) until the recruiter clicks
Approve/Override, which calls the existing `POST /recruiter-feedback` and
clears `pending_approval`. This is a one-field addition
(`pending_approval: bool`) to the ATS candidate record schema
(`ats_store._with_new_field_defaults`, defaulting `False` for backfill).

---

## 9. MVP Implementation Roadmap

Ordered to maximize "demoable after each phase," reusing existing modules at
every step:

**Phase 1 — Twin Decision Engine (core)**
- `twin_decision_engine.py`: `evaluate_candidate()` per §4, using mirrored
  ATS constants (same pattern as `recruiter_twin_fidelity.py`/
  `recruiter_weight_learning.py` — no changes to `ats_scoring.py`).
- New endpoint `GET /api/hr/ats/candidates/{id}/twin-decision` (compute
  on-demand first; persistence comes in Phase 2).
- Tests: unit tests for the threshold ladder with 0, <5, and >=30 feedback
  events (mirrors existing `_MIN_SAMPLE_SIZE`/`_HIGH_CONFIDENCE_SIZE` test
  patterns in `tests/pipeline/hr`).

**Phase 2 — Package recommendation + orchestration**
- `job_package_matching.recommend_package()` thin wrapper: loop
  `job_package_store.load_packages(recruiter_id)`, call `run_job_match` per
  package, return best by `requirements_match_pct` (tie-break: `recommendation`
  rank `proceed_to_screening > review_needed > likely_misaligned`).
- Wire §3.1 orchestration into `run_hr_pipeline` (Option A). Persist
  `twin_decision` + `package_recommendation` onto the candidate record.
- Regression tests using the existing `isolated_stores` fixture pattern from
  `test_job_package_endpoints.py`.

**Phase 3 — Interview prep + questions + scorecard auto-generation**
- §5/§6 reshaping + auto-trigger when `recommendation in (INTERVIEW, ACCEPT)`.
- Persist `interview_prep`, `interview_package`, `scorecard` on the candidate
  record at orchestration time.

**Phase 4 — Recruiter Copilot UI (`hr_agent.html`)**
- New candidate-panel layout per §2, replacing the Step-1 İş Paketi screen as
  the default landing view. Steps 5 (Mülakat Notu)/6
  (Yetkinlik & Kişilik)/7 (Karşılaştır) remain as secondary "Tools".
- Approve/Override buttons → `POST /recruiter-feedback` with
  `twin_recommendation` echoed back (§7).
- Job Packages board: 🤖 badge for drift (Twin recommendation ≠ current
  pipeline_stage).

**Phase 5 — Learning loop wiring + Autonomy Levels**
- `audit_logger.log_candidate_event` new fields (§7); extend
  `recruiter_twin_fidelity` with `agreement_rate`/`override_rate`.
- `autonomy_level` field + settings toggle; `pending_approval` field +
  Level 2/3 auto-staging (§8).

Each phase: full `tests/pipeline/hr` + `tests/test_hr_phase_*` regression run
(currently 109 passing) before moving on, per existing project convention.

---

## 10. Capstone-Demo Optimized Version

For a live demo, the **most convincing minimal slice** is Phases 1–4 with
Autonomy Level 1 only (no auto-staging, so nothing feels "out of control" on
stage):

1. Upload Derya Aksu's CV (already in the system, ATS score 67.4/REVIEW).
2. Copilot screen appears immediately showing:
   - **Twin: INTERVIEW, confidence ~70-75%** (with `insufficient_data` persona
     → falls back to ATS-REVIEW→INTERVIEW mapping, reasoning says "Based on
     ATS analysis; will personalize as you provide more feedback").
   - **Package: Junior Backend Developer, ~89%** (real match — Derya Aksu's
     CV literally lists FastAPI/Docker/PostgreSQL against that package's
     `required_skills`).
   - Auto-generated interview prep + 8-12 candidate-specific questions
     referencing her actual CV content (FastAPI dependency injection,
     PostgreSQL optimization — exactly the example questions in the brief,
     because `interview_package_generator` already produces this style of
     output when given real `cv_text`).
   - Scorecard with the 5 example criteria.
3. Click **Approve** → candidate moves to "interview" column on the Junior
   Backend Developer board in real time (existing `/job-packages/{id}/board`).
4. **Bonus beat:** upload a second, weaker CV → Twin shows **REJECT,
   confidence ~80%**, reasoning cites the actual missing-skill gaps — click
   **Override → SHORTLIST** to show the disagreement is captured (Phase 5's
   `twin_recommendation` field, even if the persona-recompute visualization
   itself isn't demoed live).

This sequence touches every Feature (1-7) and Level 1 of Feature 8, uses only
already-working backend logic plus the Phase 1-4 additions, and tells the
"supervise, don't operate" story end-to-end in under 3 minutes.
