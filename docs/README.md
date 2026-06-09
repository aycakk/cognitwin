# CogniTwin — Documentation Index

CogniTwin is a prototype multi-agent platform for building Personal Expert Agents (PEAs) that learn from digital footprints and operate with role-aware, domain-constrained, governance-oriented intelligence. The system currently implements **three intelligent workspaces**: the Student Agent workspace, the Agile Cockpit workspace, and the HR Recruitment workspace.

---

## Primary Documents

| File | Description |
|---|---|
| `cognitwin_report_final_v2.docx` | Full capstone final report (Chapters 1–6 + Appendix). Covers all three workspaces: Student Agent, Agile Cockpit, and HR Recruitment. |
| `cognitwin_ieee_paper.docx` | IEEE-format conference paper summarizing the CogniTwin prototype architecture, methodology, and experimental results across all three workspaces. |

---

## Architecture & Design References

| File | Description |
|---|---|
| `architecture.svg` | High-level system architecture diagram. |
| `agile_ages_lite_architecture.md` | Detailed 600-line architecture specification for the Agile/AGES-lite orchestration layer, including ComposerOrchestrator, sprint pipeline, validation gates, and Docker Compose deployment. |
| `scrum_flow.md` | Scrum lifecycle flow reference. |

---

## HR Recruitment Workspace References

| File | Description |
|---|---|
| `hr_n8n_workflow.md` | HR + n8n integration workflow reference. Documents the trigger conditions, webhook patterns, and outreach automation sequences used by the HR pipeline. |
| `recruitment_hr_ontology.md` | Recruitment domain ontology design document. Defines the conceptual entities (Candidate, JobPosting, Recruiter, ATSStage, etc.), their relationships, and the ontological constraints used by the HRAgent pipeline. |

---

## Other

| File | Description |
|---|---|
| `proje_dökümantasyon.pdf` | Turkish project documentation (PDF) |

---

## Three-Workspace Architecture Summary

### 1. Student Agent Workspace
Supports student-facing academic interaction. Retrieves masked academic memory from ChromaDB, assembles ontology-supported context via rdflib, and applies validation gates (C1–C8) before response delivery. Designed for exam/course/instructor queries, study planning, and agenda management.

### 2. Agile Cockpit Workspace
Supports sprint-oriented project execution through coordinated agent roles: POLLMAgent, DeveloperAgent, ScrumMasterAgent, ProductOwnerAgent, and ComposerOrchestrator. Implements sprint planning, backlog management, task execution, sprint review, retrospective capture, and C3_AGILE advisory compliance checking.

### 3. HR Recruitment Workspace *(prototype ATS-style pipeline)*
Provides a recruiter-facing pipeline for CV intake, AI-powered candidate assessment, and applicant tracking. Key components:

- **HRAgent** — intent classification, CV analysis, heuristic multi-dimensional scoring
- **ATSScoring** — six-dimension weighted score (technical 0.30, experience 0.25, role-fit 0.20, project 0.15, GitHub 0.05, communication 0.05); thresholds: POSITIVE ≥80, REVIEW 50–79, NEGATIVE <50
- **ATSStore** — thread-safe JSON persistence at `data/hr_ats/candidates.json`; seven pipeline stages: applied → screening → ai_screening → technical_review → interview_recommended → rejected → hired
- **SupervisorAgent** — ten-check governance validator; hard-blocks non-compliant outreach before any n8n automation is triggered
- **HR Portal** — five-tab recruiter interface (CV Analysis, Candidate Evaluation, Usage, Settings, ATS Pipeline)

> **Scope note:** The HR workspace is a prototype implementation. It does not claim production-level ATS integration, enterprise authentication, or real email delivery. It demonstrates the extensibility of the CogniTwin architecture to recruitment-domain workflow orchestration with SaaS-inspired tenant quota management.

---

## Five HR Architecture Layers

| Layer | Components |
|---|---|
| **Candidate Intake** | CV upload endpoint, session CV store, `_cv_sessions` dict, name/email/GitHub extraction |
| **HR Reasoning** | HRAgent persona, intent classification, cv_analyze / evaluate / general intents |
| **ATS-Style Workflow** | ATSScoring, ATSStore, seven pipeline stages, REST management endpoints |
| **Automation & Governance** | SupervisorAgent (10 checks), n8n webhook fire-and-forget, `no_automation` default-deny flag |
| **SaaS / Tenant** | Recruiter ID header, monthly quota, used/remaining token tracking, usage tab |

---

## Future Work

- Real ATS system integrations (Greenhouse, Lever, Workday)
- Machine-learning-based candidate ranking models
- Structured recruiter analytics dashboards
- RBAC-controlled multi-company tenant isolation
- Production-grade authentication (OAuth/OIDC)
- Formal SaaS billing with payment processing
- Generalized SupervisorAgent governance layer across all three workspaces
- Expanded ontology coverage for recruitment domain constraints
