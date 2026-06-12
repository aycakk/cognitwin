# ATS Candidate Detail → Recruiter Digital Twin Redesign

Scope: the 7-step `cand-overlay` panel in `infra/portal/hr_agent.html`
(`candStep(1..7)`, lines ~1559-4730) plus the `cand-actions` feedback row.
This is the **single highest-leverage screen** for the Twin vision — it is
where a recruiter currently spends the most clicks and where the product
feels most like a "traditional ATS form wizard."

**Design only — no code changes.** Builds directly on
[recruiter_twin_redesign.md](recruiter_twin_redesign.md) (system-wide
architecture) and [hr_workspace_ux_audit.md](hr_workspace_ux_audit.md)
(prior read-only audit), narrowing to this one screen with the phase
structure requested.

---

## PHASE 1 — Audit of the current screen

| Current Component | Purpose | Business Value | User Value | Keep? | Reason |
|---|---|---|---|---|---|
| **Step 1 — İş Paketi** (`_step1_pkg`) | Browse/create job packages, pick one as `_activePkg` | Links candidate to a requisition | Recruiter sees which role this CV is for | **Transform** | Selection itself is automatable (Twin recommends best-fit package using `run_job_match` across all packages — already built); manual create/override stays as a secondary action |
| **Step 2 — CV Analizi** (`_step2_cv`/`_showEvalDetail`) | Shows pre-computed ATS scores (6 dimensions) + missing-info gaps | Core scoring artifact, audit trail | Recruiter sees "why this score" | **Keep, reposition** | This is real signal and backend-persisted — but it's buried as step 2 of 7. Becomes the evidence panel *behind* the Twin recommendation, not a separate step |
| **Step 3 — Mülakat Q** (`_step3_interviewQ`) | Generate interview questions via chat trigger or manual paste, cached in `_sessionIQs` (ephemeral, lost on reload) | Prep material for interviewer | Saves recruiter from writing questions | **Remove as a step; automate the output** | The generation logic (`interview_package_generator` / `HRAgent.build_cv_interview_prompt`) is sound, but the *manual-trigger-and-hope-it-persists* UX is the single biggest "ATS-not-Twin" smell in the screen — ephemeral results, two duplicate entry paths (chat vs. paste) |
| **Step 4 — Scorecard** (`_step4_scorecard`/`_runScorecard`) | `POST .../scorecard` — generates interview rubric from question text | Structured eval rubric | Gives interviewer a checklist | **Remove as a step; automate the output** | Backend-persisted and good — but requires Step 3's output to already be "in hand," creating a fragile multi-step dependency chain that's pure friction |
| **Step 5 — Mülakat Notu** (`_step5_evalNotes`/`_runInterviewEval`) | `POST .../interview-evaluation` — recruiter pastes post-interview notes (≥50 chars), gets 7-dim structured evaluation | Converts raw notes → structured signal for learning loop | Recruiter doesn't have to self-structure notes | **Keep, reposition** | This is genuinely **post-interview** — it cannot be automated (the interview hasn't happened yet when the candidate is first opened). Moves to a "Log Interview Outcome" action that appears only after `pipeline_stage="interview"` |
| **Step 6 — Yetkinlik & Kişilik** (`_step6_competencyPI`) | Competency assessment (7 dims) + Personality Inventory modal (25 Qs, recruiter-proxy) | Deeper candidate profile | Extra diligence tool | **Keep as optional tool, deprioritize** | Useful but not part of the core "should I interview this person" decision; becomes a secondary "Deep Dive" action, not a numbered step |
| **Step 7 — Karşılaştır** (`_step7_compare`) | Ad-hoc candidate comparison + job-match scoring, both ephemeral (not stored) | Shortlist disambiguation | Side-by-side comparison | **Split:** job-match → automate (folds into Twin/package recommendation); comparison → keep as optional tool | The job-match half duplicates what Step 1 should already be doing automatically; the multi-candidate comparison table is a genuinely useful human judgment tool when 2+ strong candidates exist |
| **`cand-actions` feedback row** (Kabul Et / Kısa Listeye Al / Reddet) | `POST /recruiter-feedback`, maps to `_FEEDBACK_STAGE_MAP` | The actual hiring-pipeline decision | The recruiter's authority | **Keep, but reframe** | This is the correct human gate — per [hr_workspace_ux_audit.md §4](hr_workspace_ux_audit.md), "the most solid part of the existing UI." Reframe from 3 independent buttons into **Approve Twin's recommendation** (1 click) vs. **Override** (pick a different outcome) |
| 7-step horizontal stepper UI itself | Navigation between the 7 steps | — | — | **Remove** | A wizard implies sequential manual work. The Twin experience is a single scrollable/collapsible page; "steps" become collapsible detail sections opened on demand |

---

## PHASE 2 — Classification of every manual action

| Action | Classification | Reasoning |
|---|---|---|
| **Package Selection** (Step 1) | **C — AI recommendation + recruiter approval** | `job_package_matching.run_job_match()` already scores a candidate against a package's requirements (skills/experience/seniority). Looping it over all of the recruiter's active packages and picking the best `requirements_match_pct` is a thin new wrapper (§5 of the system-wide doc). Recruiter sees "Junior Backend Developer — 89% match" with a one-click "Use a different package" override — never fully automatic, because misclassifying the role entirely has high downstream cost |
| **CV Analysis display** (Step 2) | **B — Fully automate (already is)** | Already computed automatically on upload by `ats_scoring.score_candidate`. The only change is *where* it's shown — promoted to the top of the screen as evidence, not step 2 of a wizard |
| **Interview Question Generation** (Step 3) | **B — Fully automate, generation only** | `interview_package_generator.generate_interview_package()` is deterministic-enough (LLM call with structured CV+score input) that running it automatically whenever the Twin recommends INTERVIEW/ACCEPT costs nothing extra — it already auto-runs today on shortlist via `_build_interview_package` (`recruiter_feedback` endpoint). Moving that trigger *earlier* (to Twin-recommendation time, §3.1 of system-wide doc) removes the manual step entirely. The recruiter can still hit "Regenerate" (a B action retains a regenerate affordance, but no *initial* manual trigger is required) |
| **Interview Scorecard Generation** (Step 4) | **B — Fully automate** | Same reasoning as questions — `interview_scorecard` generation is deterministic given the question set + package, so it's generated in the same automatic pass. Recruiter views/edits the rubric, doesn't trigger its creation |
| **Job-Match scoring** (Step 7 half) | **B — Fully automate** | Subsumed into Package Selection (C) above — running `run_job_match` against all packages *is* the package-recommendation step. No separate manual "run job match" action remains |
| **Candidate Comparison** (Step 7 half) | **D — Human-only action** | Comparing 2-3 finalists side-by-side is an inherently human judgment call (which the Twin can inform with its per-candidate recommendations, but the *act* of comparing specific candidates the recruiter has in mind is initiated by the recruiter, when they want it) |
| **Competency / Personality assessment** (Step 6) | **D — Human-only action, optionally AI-assisted** | These are *diligence tools* the recruiter chooses to run for specific candidates (e.g., a borderline case) — not part of the default flow. Keeping them opt-in avoids burning LLM calls on every candidate for a tool most candidates won't need |
| **Post-interview evaluation notes** (Step 5) | **D — Human-only action** | Cannot be automated — requires information (what happened in the interview) that only exists in the recruiter's head. The *structuring* of those notes into 7 dimensions is automated (B) once notes are submitted |
| **Shortlist Decision** | **C — AI recommendation + recruiter approval** | Twin recommends SHORTLIST/INTERVIEW with confidence + reasoning; recruiter clicks Approve (1 click) or Override (pick REJECT/ACCEPT instead). Per Autonomy Level 1 (default), nothing changes pipeline state until this click — see [recruiter_twin_redesign.md §8](recruiter_twin_redesign.md#8-recruiter-autonomy-levels-feature-8) |
| **Interview Decision** | **C — AI recommendation + recruiter approval** | Same Approve/Override pattern; `INTERVIEW` recommendation routes the candidate directly to `pipeline_stage="interview"` on approval (new branch in `_PIPELINE_STAGE_MAP`, §4.4 of system-wide doc) |
| **Acceptance Decision** | **C — AI recommendation + recruiter approval, with the highest scrutiny** | Twin can recommend ACCEPT (high-confidence case), but this is the highest-stakes decision (an offer) — the UI should never auto-stage ACCEPT even at Autonomy Level 2 without explicit confirmation copy ("This will move the candidate to Accepted — confirm?") |
| **Reject Decision** | **C — AI recommendation + recruiter approval** | Even a REJECT recommendation needs a human click — false-negative rejections are costly and recruiters must retain the ability to give a candidate a chance the Twin would have screened out |
| **7-step stepper navigation** | **A — Remove completely** | The numbered-step UX itself implies a required sequence of manual operations. Replaced by a single-page layout with optional collapsible "tool" sections (§3) |
| **Two duplicate job-package fetches** (Step 1 + Step 7) | **A — Remove completely** | Once package recommendation is automatic (C, above) and job-match is folded into it (B, above), there is only one package-related UI element on the whole screen |

---

## PHASE 3 — Recruiter Twin UX (new single-screen design)

```
┌──────────────────────────────────────────────────────────────────────┐
│  ← Back to Pipeline          Derya Aksu                    [Karşılaştır]│
│  derya.aksu@example.com · uploaded 2026-06-10                          │
├──────────────────────────────────────────────────────────────────────┤
│ 🤖 TWIN RECOMMENDATION                                     [always #1] │
│                                                                          │
│    → INTERVIEW              confidence: 91%                            │
│                                                                          │
│    • ATS score 67.4/100 (REVIEW)                                       │
│    • Re-weighted with your decision history (confidence: medium)       │
│    • Similar to 3 candidates you previously shortlisted                │
│    • Strong GitHub/portfolio match for backend stack                   │
│                                                                          │
│    [ ✓ Approve → Move to Interview ]   [ Override ▾ ]                  │
├──────────────────────────────────────────────────────────────────────┤
│ 📦 RECOMMENDED PACKAGE                                                  │
│    Junior Backend Developer · 89% match                                │
│    Matched skills: Python, FastAPI, PostgreSQL, Docker, Git            │
│    [ Use this package ✓ ]   [ Choose a different package ▾ ]           │
├──────────────────────────────────────────────────────────────────────┤
│ 📋 CANDIDATE SUMMARY                            (collapsed by default) │
│    1-2 sentence role-fit narrative (from run_job_match)                │
│                                                                          │
│    ✓ Strengths            ⚠ Weaknesses          🚩 Risk Areas           │
│    • FastAPI depth        • No team-lead exp.    • Employment gap 2024  │
│    • Strong GitHub        • Limited testing      • Salary expectation   │
│                              experience            unclear              │
├──────────────────────────────────────────────────────────────────────┤
│ 📊 ATS SCORE BREAKDOWN                          (collapsed by default) │
│    Technical 72 · Experience 65 · Role-fit 70 · Project 60 ·           │
│    GitHub 85 · Communication 58           [ Why this score? ]          │
├──────────────────────────────────────────────────────────────────────┤
│ 🎯 INTERVIEW PREPARATION                  (shown only if INTERVIEW/    │
│                                             ACCEPT recommendation)      │
│    Focus areas: testing practices, system design at scale              │
│    Suggested difficulty: Mid                                           │
│                                                                          │
│    Questions (auto-generated, ready to use):                           │
│      4 Technical · 3 Behavioral · 2 Project · 2 Risk-Validation         │
│      [ View / edit all questions ]   [ Regenerate ]                    │
│                                                                          │
│    Scorecard (auto-generated rubric):                                  │
│      Backend Eng · DB Design · Communication · Problem Solving ·       │
│      System Design                        [ View / edit rubric ]       │
├──────────────────────────────────────────────────────────────────────┤
│ 🛠 MORE TOOLS                                   (collapsed by default) │
│    [ Run Competency & Personality Assessment ]                         │
│    [ Compare with other candidates ]                                   │
│    [ Log Interview Outcome ]  (enabled once pipeline_stage="interview")│
└──────────────────────────────────────────────────────────────────────┘
```

### Section-by-section: what appears and why

| Section | Always visible? | Source | Notes |
|---|---|---|---|
| Twin Recommendation | Yes, top of screen | NEW `twin_decision_engine` | The headline. Approve/Override is the primary interaction |
| Recommended Package | Yes | NEW `recommend_package()` wrapper over `run_job_match` | Replaces Step 1 entirely |
| Candidate Summary (narrative + strengths/weaknesses/risks) | Collapsed, one click to expand | `run_job_match` (`role_fit_assessment`, `strength_areas`, `risk_areas`) + ATS `missing_information` | Reshaping of existing data (§5 of system-wide doc) — no new LLM call |
| ATS Score Breakdown | Collapsed | `ats_scoring` (existing, was Step 2) | Demoted from "step 2 of 7" to supporting evidence |
| Interview Preparation (prep summary + questions + scorecard) | Only if recommendation ∈ {INTERVIEW, ACCEPT}; otherwise hidden entirely | `interview_package_generator` + `interview_scorecard` (auto-run, was Steps 3-4) | If recommendation is REJECT/SHORTLIST, this whole block doesn't render — nothing to prep yet |
| More Tools (competency/PI, compare, log-interview-outcome) | Collapsed | Steps 5-7 (existing, unchanged backend) | Opt-in diligence tools, not part of default flow |

---

## PHASE 4 — Information hierarchy

| Rank | Section | Rationale |
|---|---|---|
| **1** | **Twin Recommendation** (recommendation + confidence + reasoning + Approve/Override) | This answers the recruiter's actual question the moment they open the candidate: "what should I do with this person?" Everything else is supporting evidence for this one decision |
| **2** | **Recommended Package** | Immediately contextualizes the recommendation — "INTERVIEW *for what role*?" Without this, "INTERVIEW" is meaningless |
| **3** | **Candidate Summary (strengths/weaknesses/risks)** | The "why" behind the recommendation, one level of detail down — read by recruiters who want to sanity-check before clicking Approve, but not required for the 80% of cases where the recommendation is obviously right |
| **4** | **ATS Score Breakdown** | The quantitative backing for #3 — read by recruiters who want to verify the numbers, or who are building trust in the Twin early on. Demoted from "step 2" because raw dimension scores (Technical 72, GitHub 85, ...) are meaningless without the narrative context above them |
| **5** | **Interview Preparation (prep + questions + scorecard)** | High value, but only relevant ~50% of the time (when recommendation is INTERVIEW/ACCEPT) and only *needed* once the recruiter has approved — placed below the decision point, not above it, so it doesn't compete for attention before the decision is made |
| **6** | **More Tools (competency/PI, compare, log-interview-outcome)** | Lowest frequency-of-use; these are recruiter-initiated diligence actions for edge cases (borderline candidates, multiple finalists, post-interview follow-up), correctly placed last/collapsed |

**Key principle:** the current screen ranks by *workflow sequence* (1→7,
package-pick first because "you need a package before anything else makes
sense" in a form-filling mental model). The Twin screen ranks by
*decision-relevance* — the recommendation is computed and shown first
precisely because the recruiter no longer has to do the work that used to
justify package-selection being step 1.

---

## PHASE 5 — Workflow comparison

### Current Workflow (recruiter wants to: review candidate → decide → prep interview)

| Step | Action | Type |
|---|---|---|
| 1 | Open candidate → lands on Step 1 (İş Paketi) | navigation |
| 2 | Browse/select job package | manual decision |
| 3 | Click Step 2 (CV Analizi) to see scores | navigation |
| 4 | Read scores, decide candidate looks promising | manual judgment |
| 5 | Click Step 3 (Mülakat Q) | navigation |
| 6 | Switch to chat panel, type "mülakat soruları hazırla" | manual action |
| 7 | Wait for chat response, copy questions back into Step 3 | manual action |
| 8 | Click Step 4 (Scorecard) | navigation |
| 9 | Click "Scorecard Oluştur" (questions must already be in the textarea) | manual action |
| 10 | Review scorecard | — |
| 11 | Click Step 7 (Karşılaştır) to check job-match % | navigation |
| 12 | Re-select job package (separate dropdown from Step 1) | manual action (duplicated) |
| 13 | Click "İş Paketi Eşleştir" | manual action |
| 14 | Scroll back up, click Kısa Listeye Al / Kabul Et / Reddet | manual decision |

**Totals: ~14 steps, 8 manual actions/decisions, 6 navigations, 1 context-switch to chat.**

### Recruiter Twin Workflow (same goal)

| Step | Action | Type |
|---|---|---|
| 1 | Open candidate → Twin recommendation, package match, prep, questions, and scorecard are all already computed and visible | — |
| 2 | Read recommendation + reasoning (≤30 sec) | review |
| 3 | Click "Approve" (or "Override ▾" + pick alternative) | 1 manual decision |

**Totals: 3 steps, 1 manual decision, 0 extra navigations, 0 context-switches.**

### Quantified improvement

| Metric | Current | Twin | Improvement |
|---|---|---|---|
| Total steps | 14 | 3 | **~79% reduction** |
| Manual actions/decisions | 8 | 1 | **~88% reduction** |
| Required navigations (step clicks) | 6 | 0 | **100% reduction** |
| Context switches (chat ↔ panel) | 1 | 0 | **100% reduction** |
| Decisions requiring recruiter judgment | up to 4 (package pick, scorecard trigger, job-match re-pick, final feedback) | 1 (Approve/Override) | **75% reduction** |

---

## PHASE 6 — MVP for capstone

Ordered by **demo value ÷ build cost**, all reusing existing modules:

### Tier 1 (must-have — this is the demo)
1. **Twin Recommendation block** — `twin_decision_engine.evaluate_candidate()`
   (new, but small: threshold ladder over existing `ats_scoring` output +
   `recruiter_twin_fidelity._twin_score()` for persona re-weighting, per
   [recruiter_twin_redesign.md §4](recruiter_twin_redesign.md#4-recruiter-twin-architecture-feature-1)).
   Falls back to ATS-decision mapping with low confidence when persona data
   is sparse — **works on the very first candidate, no warm-up needed**.
2. **Recommended Package block** — thin wrapper looping
   `job_package_matching.run_job_match()` over the recruiter's packages,
   picking the best match. Zero new scoring logic.
3. **Approve / Override action** — reuses `POST /recruiter-feedback`
   unchanged; only adds an echoed `twin_recommendation` field to the request
   for the learning-loop hook (§7 of system-wide doc) — optional for the demo
   itself, but trivial to include.

### Tier 2 (high demo value, still cheap)
4. **Auto-generated Interview Preparation block** — move the *existing*
   `_build_interview_package` (currently triggered on shortlist) to fire at
   Twin-recommendation time for INTERVIEW/ACCEPT candidates; render its
   output (already-implemented `interview_package_generator` +
   `interview_scorecard`) in the new layout. No new generation logic — only
   *when* it runs changes.
5. **Candidate Summary block** (strengths/weaknesses/risks/narrative) —
   pure reshaping of `run_job_match`'s existing `JobMatchReport` fields
   (`role_fit_assessment`, `strength_areas`, `risk_areas`) plus ATS
   `missing_information`. No new LLM call.

### Tier 3 (nice-to-have, skip if time-constrained)
6. Collapsible "More Tools" section (competency/PI, compare, log-interview-
   outcome) — these are the *existing* Steps 5-7 verbatim, just re-homed and
   collapsed. Can literally be the old step components moved under an
   accordion with no logic changes.
7. Learning-loop fields (`twin_recommendation`/`twin_confidence` on
   `audit_logger` events, agreement/override rate in Twin Fidelity) — valuable
   for a "the Twin gets smarter over time" narrative beat, but not required
   for the core demo flow.

### What to explicitly skip for capstone
- Autonomy Levels 2/3 (auto-staging) — Level 1 (recommend-only) is the right
  story for a live demo ("the recruiter is always in control").
- New persistence schema beyond the additive fields already planned
  (`twin_decision`, `package_recommendation`, `interview_prep` on the
  candidate record) — everything else reads existing stores.

### Recommended demo script
1. Open Derya Aksu (real CV in the system, ATS 67.4/REVIEW) →
   **single screen** shows: Twin says INTERVIEW (confidence ~70-75% with
   `insufficient_data` persona fallback, reasoning cites ATS REVIEW band),
   package match Junior Backend Developer ~89%, summary/strengths/risks,
   and — already generated — 8-12 interview questions referencing her actual
   FastAPI/PostgreSQL CV content plus a 5-criterion scorecard.
2. Click **Approve** → candidate moves to "Interview" column on the Junior
   Backend Developer board, live (`/job-packages/{id}/board`).
3. Open a second, weaker candidate → Twin says **REJECT, ~80% confidence**,
   reasoning cites concrete missing-skill gaps from `missing_information`.
   Click **Override → Shortlist** to show recruiter authority is preserved.

This sequence demonstrates Phase-1/2/3 deliverables (Twin recommendation,
package matching, auto interview prep) end-to-end using only real data
already in the system, in under 3 minutes, with **3 total clicks** for the
primary candidate (open → read → approve).

---

## Final Deliverable Summary

1. **Current screen audit** — Phase 1 table above; 7-step wizard +
   3-button feedback row.
2. **What should be removed** — the stepper navigation itself (Action A);
   duplicate job-package pickers; the chat-roundtrip for interview questions.
3. **What should be automated** — package recommendation (Step 1), interview
   question generation (Step 3), scorecard generation (Step 4), job-match
   scoring (Step 7 half) — all Action B/C, all backed by existing modules.
4. **What stays human** — Approve/Override of Twin recommendations (the
   actual hiring decision), post-interview evaluation notes (Step 5),
   competency/personality/comparison tools (Steps 6-7 remainder) as opt-in
   diligence.
5. **New mockup** — Phase 3 single-screen layout above: Twin Recommendation
   → Package → Summary → ATS Breakdown → Interview Prep → More Tools.
6. **New workflow** — Phase 5: 14 steps/8 decisions → 3 steps/1 decision.
7. **MVP recommendation** — Phase 6 Tier 1+2: Twin engine + package
   recommendation + Approve/Override + auto interview prep + candidate
   summary, all built on existing `job_package_matching`,
   `interview_package_generator`, `interview_scorecard`,
   `recruiter_weight_learning`, `recruiter_twin_fidelity`, `audit_logger`.
8. **Capstone-demo design** — Phase 6 demo script: 2-candidate walkthrough
   (strong → INTERVIEW + approve; weak → REJECT + override) in 3 minutes.

This redesign **does not preserve** the 7-step wizard or the 3-independent-
button feedback row in their current forms — both conflict directly with the
Recruiter Twin vision and are replaced as specified above.
