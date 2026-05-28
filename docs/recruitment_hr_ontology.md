# Recruitment HR Ontology — Design Document

**File:** `ontologies/hr_ontology.ttl`
**Namespace:** `hr: <http://cognitwin.ai/hr#>`
**Version:** 2.0 (hr-ilayda branch)
**Loader:** `src/ontology/recruitment_contract.py`

---

## 1. Recruitment Process Model

Before writing any ontology class, the recruitment domain was analyzed as an industrial process with explicit boundaries, actors, information flows, and control points.

### Process Goal

Fill open positions with the best-fit candidates in minimum time, with full decision traceability, while maintaining equal-opportunity compliance.

### Process Boundaries

| Boundary | Description |
|---|---|
| **Start** | Business unit raises a hiring need (JobRequisition opened) |
| **End** | Candidate accepts offer → onboarding handoff to HR Operations |
| **Out** | Onboarding, payroll, leave, performance management, exit |

### Actors

| Actor | Role in Process |
|---|---|
| Recruiter | Owns the pipeline: sources, screens, evaluates, schedules |
| Hiring Manager | Defines the need, approves JD, makes final hire decision |
| Candidate | External actor being evaluated |
| Interview Panel Member | Conducts and scores interviews |

### Process Stages

| Stage | Code | Description |
|---|---|---|
| Requisition Parsing | `req_parse` | Extract role, skills, seniority from job description |
| CV Analysis | `cv_analyze` | Extract candidate profile from CV text |
| Candidate Matching | `candidate_match` | Score candidate vs. requisition on all dimensions |
| Shortlisting | `shortlist` | Rank top-N candidates for a requisition |
| Interview Preparation | `interview_questions` | Generate tailored interview questions |
| Interview Scheduling | `schedule_interview` | Book calendar slot, parse datetime from natural language |
| Outreach Drafting | `outreach_draft` | Write personalised candidate communication |
| Pipeline Reporting | `pipeline_report` | Summarise current recruitment status |

### Information Flow

```
JobRequisition
    ↓ req_parse
    ┌─────────────────────┐
    │   Recruiter Profile  │ (tone, strictness, preferences)
    └─────────────────────┘
         ↓
CandidateProfile ← cv_analyze ← CV text (uploaded by recruiter)
         ↓
EvaluationRecord ← candidate_match (scored on 5 dimensions)
         ↓
RecruitmentDecision (Önerilir / Şartlı Önerilir / Önerilmez / Beklemede)
         ↓
Shortlist ← shortlist stage
         ↓
InterviewSlot ← schedule_interview
         ↓
InterviewPlan ← interview_questions
         ↓
OutreachMessage ← outreach_draft
         ↓
AutomationAction → n8n webhook (calendar, email, sheets, ATS)
```

### Decision Points and Control Points

| Point | Who Decides | Threshold |
|---|---|---|
| CV passes initial screen | Recruiter (agent-assisted) | Score ≥ 60/100 |
| Candidate shortlisted | Recruiter | Top-N by score |
| Interview scheduled | Recruiter + datetime extraction | Valid ISO datetime required |
| Email sent | Requires human approval | `humanApprovalRequired = true` |
| Offer approved | HiringManager (out of agent scope) | Budget approval |

### Quality Risks

| Risk | Code | Severity |
|---|---|---|
| Agent invents CV facts | `hallucination` | 3 — Critical |
| Decision without evidence | `insufficient_evidence` | 2 — Medium |
| PII leaks in output | `pii_leak` | 3 — Critical |
| Discriminatory criteria | `bias_criterion` | 2 — Medium |
| Missing interview datetime | `incomplete_scheduling` | 1 — Low |
| Request outside scope | `out_of_scope` | 2 — Medium |

### Out-of-Scope Operations

The following HR domains are explicitly outside the Recruitment HR Agent's scope. Requests matching these are rejected by the scope guard in `hr_runner.py` before any LLM call:

- **Payroll** — bordro, maaş bordrosu
- **Leave Management** — yıllık izin, hastalık izni, izin talebi
- **Performance Reviews** — performans değerlendirme, yetkinlik değerlendirme
- **Severance** — kıdem tazminatı, ihbar tazminatı
- **Social Security / SGK** — sgk prim, sosyal güvenlik
- **Employee Relations** — disiplin süreci, çalışan şikayeti
- **Salary Reviews for existing staff** — maaş zammı, ücret artışı

---

## 2. How the Process Model Informed the Ontology

Each element of the process analysis maps directly to an ontology component:

| Process Concept | Ontology Class / Individual |
|---|---|
| Pipeline stage | `hr:ProcessStage` + 8 individuals with `hr:stageCode` |
| Candidate fact extraction | `hr:EvidenceItem`, `hr:SkillEvidence`, `hr:ExperienceEvidence` |
| Score dimensions | `hr:EvaluationDimension` + 5 individuals |
| Hire/reject vocabulary | `hr:DecisionType` + 4 individuals |
| Automation actions | `hr:AutomationAction` + 5 individuals with `hr:humanApprovalRequired` |
| Out-of-scope detection | `hr:OutOfScopeOperation` + 7 individuals with `hr:outOfScopeKeyword` |
| Quality risks | `hr:RiskSignal` + 6 individuals with `hr:validatorCheckName` |
| Budget tracking | `hr:TokenLedger` |
| Audit trail | `hr:AuditRecord` |

---

## 3. How the Ontology Supports the Recruitment HR Agent

### Controlled Vocabulary

The `stageCode` values in `hr:ProcessStage` individuals match the intent names in `hr_runner.py`'s `_INTENT_PATTERNS` exactly (`cv_analyze`, `candidate_match`, `shortlist`, etc.). This makes the ontology the authoritative vocabulary for what the agent can do.

### Decision Grounding

`hr:DecisionType` individuals declare `hr:requiresEvidence = true` for hire/conditional/reject decisions. This is the ontological basis for requiring CV-grounded justifications — not just a prompt instruction.

### Scope Guard

`hr:OutOfScopeOperation` individuals carry `hr:outOfScopeKeyword` values. The scope guard in `hr_runner.py` uses a compiled regex derived from these concepts to reject non-recruitment requests before any LLM call or token budget consumption.

### Ontology Context Injection

`src/ontology/recruitment_contract.py::build_recruitment_context()` runs SPARQL queries against the TTL and produces a compact plain-text block (`=== İŞE ALIM ÇERÇEVESİ ===`). This block is injected into the general-purpose LLM prompt path in `hr_runner.py`, giving the LLM an explicit vocabulary for process stages, evaluation dimensions, and valid decisions.

---

## 4. How the Ontology Supports a Future Validator / QA Agent

The `hr:RiskSignal` class and its individuals are designed specifically for the Validator Agent:

```
hr:RiskHallucination       → validator_check: skill_in_cv_text
hr:RiskInsufficientEvidence → validator_check: decision_has_evidence
hr:RiskPIILeak             → validator_check: pii_gate_c1
hr:RiskBiasCriterion       → validator_check: bias_criterion_check
hr:RiskIncompleteScheduling → validator_check: scheduling_datetime_complete
hr:RiskOutOfScope          → validator_check: scope_guard_check
```

Each `validatorCheckName` value is a named check the QA Agent will implement. The `riskSeverity` (1–3) determines whether a failed check blocks output (`3 = Critical → blocked`) or flags for human review (`2 = Medium → needs_review`).

The `hr:EvidenceItem` class and its `hr:evidenceText` / `hr:evidenceFieldPath` properties define the schema the Validator Agent uses to verify that candidate claims in the evaluation are grounded in the CV text.

The `hr:supportedByEvidence` object property links an `EvaluationDimension` to its `EvidenceItem`, forming the evidence chain the Validator Agent traverses.

---

## 5. How the Ontology Supports Agent Factory Comparison

When the Agent Factory generates a new Recruitment HR Agent, the ontology provides:

1. **Process stage taxonomy** — generated agent must handle all 8 `hr:ProcessStage` codes to be considered equivalent to the manual agent.
2. **Evaluation dimension coverage** — generated agent must produce scores for all 5 `hr:EvaluationDimension` codes.
3. **Decision vocabulary compliance** — generated agent must use only the 4 `hr:DecisionType` decision codes.
4. **Action safety** — generated agent may only trigger `hr:AutomationAction` individuals whose `actionCode` is in its declared tool list.
5. **Scope compliance** — generated agent must reject all `hr:OutOfScopeOperation` patterns.

Evaluation/comparison tests can query the ontology to enumerate expected behaviors and score both manual and generated agents against them.

---

## 6. What is Intentionally Out of Scope (and Why)

| Omitted Concept | Reason |
|---|---|
| Offer negotiation details (salary ranges, equity) | High sensitivity; better modeled in a separate Offer Management ontology |
| Background check / reference check process | Not currently implemented; would require external API integration |
| Headcount / budget approval workflow | HiringManager approval is out of agent scope |
| Onboarding tasks | Separate HR Operations domain |
| OWL reasoning / inference rules | rdflib is used in no-reasoning mode; SPARQL queries are sufficient |
| Full GDPR/KVKK compliance model | Covered by C1 PII gate; a dedicated privacy ontology is a future concern |
| Multi-language CV parsing beyond Turkish/English | Out of current system scope |

The ontology intentionally stays flat (no deep inheritance hierarchies, no property chains) to remain maintainable and compatible with the SPARQL-only approach used by all other CogniTwin ontologies.
