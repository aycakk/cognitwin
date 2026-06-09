"""pipeline/hr/db_models.py — SQLAlchemy ORM table definitions.

Database: data/cognitwin_hr.db  (SQLite by default)

Tables
------
users               recruiter accounts
tenants             company-level quota + billing state
n8n_configs         per-tenant n8n webhook settings
candidates          ATS candidate pipeline records
candidate_scores    per-candidate scoring breakdown (1-to-1 with candidates)
supervisor_reviews  Supervisor Agent review log (many-to-1 with candidates)
company_profiles    personalisation — company hiring context
recruiter_profiles  personalisation — per-recruiter UX prefs
usage_events        append-only token usage ledger

JSON-heavy columns (hiring_criteria, scoring_weights, issues, …) are stored
as TEXT and serialised/deserialised by the repository layer so the models
stay plain SQL.
"""
from __future__ import annotations

from sqlalchemy import (
    Boolean, Column, Float, ForeignKey,
    Integer, String, Text,
)
from sqlalchemy.orm import DeclarativeBase, relationship


class Base(DeclarativeBase):
    pass


# ── 1. users ──────────────────────────────────────────────────────────────────

class User(Base):
    __tablename__ = "users"

    user_id       = Column(String(64),  primary_key=True)
    tenant_id     = Column(String(64),  ForeignKey("tenants.tenant_id"), nullable=False, index=True)
    email         = Column(String(255), nullable=False, unique=True, index=True)
    username      = Column(String(128), nullable=False)
    password_hash = Column(Text,        nullable=False)
    role          = Column(String(32),  nullable=False, default="recruiter")
    created_at    = Column(String(40),  nullable=False)
    last_login    = Column(String(40),  nullable=True)

    tenant        = relationship("Tenant", back_populates="users", lazy="select")

    def to_public_dict(self) -> dict:
        """Return record without password_hash."""
        return {
            "user_id":    self.user_id,
            "tenant_id":  self.tenant_id,
            "email":      self.email,
            "username":   self.username,
            "role":       self.role,
            "created_at": self.created_at,
            "last_login": self.last_login,
        }


# ── 2. tenants ────────────────────────────────────────────────────────────────

class Tenant(Base):
    __tablename__ = "tenants"

    tenant_id            = Column(String(64),  primary_key=True)
    company_name         = Column(String(255), nullable=False, default="")
    plan                 = Column(String(32),  nullable=False, default="professional")
    monthly_quota        = Column(Integer,     nullable=False, default=500_000)
    used_tokens          = Column(Integer,     nullable=False, default=0)
    quota_reset_date     = Column(String(20),  nullable=False)
    created_at           = Column(String(40),  nullable=False)
    billing_period_start = Column(String(20),  nullable=False, default="")
    seats_used           = Column(Integer,     nullable=False, default=1)
    cv_analyses_month    = Column(Integer,     nullable=False, default=0)
    cv_analyses_today    = Column(Integer,     nullable=False, default=0)
    last_cv_date         = Column(String(20),  nullable=False, default="")
    extra_credits        = Column(Integer,     nullable=False, default=0)
    # JSON-serialised lists (rolling history)
    daily_usage_json     = Column(Text,        nullable=False, default="[]")
    quota_events_json    = Column(Text,        nullable=False, default="[]")

    users              = relationship("User",           back_populates="tenant",   lazy="select")
    n8n_config         = relationship("N8nConfig",      back_populates="tenant",   uselist=False, lazy="select")
    candidates         = relationship("Candidate",      back_populates="tenant",   lazy="select")
    company_profile    = relationship("CompanyProfile", back_populates="tenant",   uselist=False, lazy="select")
    usage_events       = relationship("UsageEvent",     back_populates="tenant",   lazy="select")


# ── 3. n8n_configs ────────────────────────────────────────────────────────────

class N8nConfig(Base):
    __tablename__ = "n8n_configs"

    tenant_id                  = Column(String(64), ForeignKey("tenants.tenant_id"), primary_key=True)
    enabled                    = Column(Boolean,    nullable=False, default=False)
    candidate_intake_webhook   = Column(Text,       nullable=False, default="")
    email_workflow_webhook     = Column(Text,       nullable=False, default="")
    webhook_secret             = Column(Text,       nullable=False, default="")
    mode                       = Column(String(32), nullable=False, default="shared")

    tenant = relationship("Tenant", back_populates="n8n_config")

    def to_dict(self) -> dict:
        return {
            "tenant_id":                self.tenant_id,
            "enabled":                  self.enabled,
            "candidate_intake_webhook": self.candidate_intake_webhook,
            "email_workflow_webhook":   self.email_workflow_webhook,
            "webhook_secret":           self.webhook_secret,
            "mode":                     self.mode,
        }


# ── 4. candidates ─────────────────────────────────────────────────────────────

class Candidate(Base):
    __tablename__ = "candidates"

    candidate_id           = Column(String(64),  primary_key=True)
    tenant_id              = Column(String(64),  ForeignKey("tenants.tenant_id"), nullable=False, index=True)
    recruiter_id           = Column(String(64),  nullable=False, index=True)
    session_id             = Column(String(128), nullable=False, index=True)
    name                   = Column(String(255), nullable=False, default="")
    email                  = Column(String(255), nullable=False, default="")
    github_url             = Column(Text,        nullable=False, default="")
    uploaded_cv_filename   = Column(String(255), nullable=False, default="")
    stage                  = Column(String(64),  nullable=False, default="applied")
    decision               = Column(String(32),  nullable=False, default="")
    scoring_reasoning      = Column(Text,        nullable=False, default="")
    missing_information    = Column(Text,        nullable=False, default="[]")  # JSON list
    supervisor_status      = Column(String(32),  nullable=False, default="pending")
    supervisor_issues      = Column(Text,        nullable=False, default="[]")  # JSON list
    email_status           = Column(String(32),  nullable=False, default="not_sent")
    created_at             = Column(String(40),  nullable=False)
    updated_at             = Column(String(40),  nullable=False)

    tenant            = relationship("Tenant",          back_populates="candidates",       lazy="select")
    scores            = relationship("CandidateScore",  back_populates="candidate",        uselist=False, lazy="select", cascade="all, delete-orphan")
    supervisor_reviews = relationship("SupervisorReview", back_populates="candidate",      lazy="select", cascade="all, delete-orphan")


# ── 5. candidate_scores ───────────────────────────────────────────────────────

class CandidateScore(Base):
    __tablename__ = "candidate_scores"

    candidate_id        = Column(String(64), ForeignKey("candidates.candidate_id", ondelete="CASCADE"), primary_key=True)
    technical_score     = Column(Float, nullable=False, default=0.0)
    experience_score    = Column(Float, nullable=False, default=0.0)
    role_fit_score      = Column(Float, nullable=False, default=0.0)
    communication_score = Column(Float, nullable=False, default=0.0)
    project_score       = Column(Float, nullable=False, default=0.0)
    github_score        = Column(Float, nullable=False, default=0.0)
    final_score         = Column(Float, nullable=False, default=0.0)
    reasoning_json      = Column(Text,  nullable=False, default="{}")  # extra structured data

    candidate = relationship("Candidate", back_populates="scores")

    def to_dict(self) -> dict:
        return {
            "technical_score":     self.technical_score,
            "experience_score":    self.experience_score,
            "role_fit_score":      self.role_fit_score,
            "communication_score": self.communication_score,
            "project_score":       self.project_score,
            "github_score":        self.github_score,
            "final_score":         self.final_score,
        }


# ── 6. supervisor_reviews ─────────────────────────────────────────────────────

class SupervisorReview(Base):
    __tablename__ = "supervisor_reviews"

    review_id      = Column(String(64),  primary_key=True)
    candidate_id   = Column(String(64),  ForeignKey("candidates.candidate_id", ondelete="CASCADE"), nullable=False, index=True)
    approved       = Column(Boolean,     nullable=False, default=False)
    risk_level     = Column(String(32),  nullable=False, default="")
    recommendation = Column(Text,        nullable=False, default="")
    issues_json    = Column(Text,        nullable=False, default="[]")
    created_at     = Column(String(40),  nullable=False)

    candidate = relationship("Candidate", back_populates="supervisor_reviews")


# ── 7. company_profiles ───────────────────────────────────────────────────────

class CompanyProfile(Base):
    __tablename__ = "company_profiles"

    tenant_id              = Column(String(64), ForeignKey("tenants.tenant_id"), primary_key=True)
    hiring_criteria_json   = Column(Text,       nullable=False, default="[]")
    preferred_email_tone   = Column(String(64), nullable=False, default="professional")
    remote_work_policy     = Column(String(64), nullable=False, default="hybrid")
    interview_process      = Column(Text,       nullable=False, default="")
    scoring_weights_json   = Column(Text,       nullable=False, default="{}")
    updated_at             = Column(String(40), nullable=False, default="")

    tenant = relationship("Tenant", back_populates="company_profile")


# ── 8. recruiter_profiles ─────────────────────────────────────────────────────

class RecruiterProfile(Base):
    __tablename__ = "recruiter_profiles"

    user_id                  = Column(String(64), ForeignKey("users.user_id"), primary_key=True)
    preferred_language       = Column(String(8),  nullable=False, default="tr")
    preferred_response_style = Column(String(32), nullable=False, default="detailed")
    email_signature          = Column(Text,       nullable=False, default="")
    favorite_role_focus      = Column(Text,       nullable=False, default="")
    updated_at               = Column(String(40), nullable=False, default="")


# ── 9. usage_events ───────────────────────────────────────────────────────────

class UsageEvent(Base):
    __tablename__ = "usage_events"

    event_id    = Column(String(64),  primary_key=True)
    tenant_id   = Column(String(64),  ForeignKey("tenants.tenant_id"), nullable=False, index=True)
    user_id     = Column(String(64),  nullable=False, default="", index=True)
    event_type  = Column(String(64),  nullable=False, default="usage")
    tokens_used = Column(Integer,     nullable=False, default=0)
    note        = Column(Text,        nullable=False, default="")
    created_at  = Column(String(40),  nullable=False)

    tenant = relationship("Tenant", back_populates="usage_events")


# ── 10. interview_evaluations ─────────────────────────────────────────────────

class InterviewEvaluation(Base):
    """Post-interview structured evaluation record.

    Stores the recruiter's notes and the agent-generated evaluation report.
    One evaluation per (candidate_id, evaluator_id, evaluated_at) triplet —
    a candidate may be re-evaluated after additional interview rounds.
    """
    __tablename__ = "interview_evaluations"

    evaluation_id         = Column(String(64),  primary_key=True)
    candidate_id          = Column(String(64),  ForeignKey("candidates.candidate_id", ondelete="CASCADE"),
                                   nullable=False, index=True)
    tenant_id             = Column(String(64),  nullable=False, index=True)
    evaluator_id          = Column(String(64),  nullable=False, default="")   # recruiter user_id
    recruiter_notes       = Column(Text,        nullable=False, default="")
    job_context           = Column(Text,        nullable=False, default="")
    panel_members_json    = Column(Text,        nullable=False, default="[]")
    interview_duration    = Column(Integer,     nullable=False, default=60)   # minutes

    # 7 dimension ratings (1–5) and evidence — stored as JSON per dimension
    dimensions_json       = Column(Text,        nullable=False, default="{}")
    # { "technical": {"rating":4,"evidence":"...","concerns":"..."}, ... }

    composite_score       = Column(Float,       nullable=False, default=0.0)  # 0–100
    strengths_json        = Column(Text,        nullable=False, default="[]")
    development_areas_json = Column(Text,       nullable=False, default="[]")
    risk_factors_json     = Column(Text,        nullable=False, default="[]")
    recommendation        = Column(String(64),  nullable=False, default="")
    recommendation_rationale = Column(Text,     nullable=False, default="")

    supervisor_approved   = Column(Boolean,     nullable=False, default=False)
    supervisor_issues_json = Column(Text,       nullable=False, default="[]")

    evaluated_at          = Column(String(40),  nullable=False)
    created_at            = Column(String(40),  nullable=False)


# ── 11. competency_assessments ────────────────────────────────────────────────

class CompetencyAssessment(Base):
    """Evidence-based competency profile derived from CV and/or interview notes.

    NOT a clinical assessment. Stored as decision-support context.
    """
    __tablename__ = "competency_assessments"

    assessment_id    = Column(String(64), primary_key=True)
    candidate_id     = Column(String(64), ForeignKey("candidates.candidate_id", ondelete="CASCADE"),
                              nullable=False, index=True)
    tenant_id        = Column(String(64), nullable=False, index=True)
    assessor_id      = Column(String(64), nullable=False, default="")
    data_source      = Column(String(64), nullable=False, default="cv_only")
    # cv_only | cv_plus_notes | notes_only

    # 7 dimensions — stored as JSON: {"communication":{"level":"High","evidence":"...","gaps":"..."}, ...}
    dimensions_json  = Column(Text,       nullable=False, default="{}")
    summary          = Column(Text,       nullable=False, default="")
    probe_areas_json = Column(Text,       nullable=False, default="[]")
    job_context      = Column(Text,       nullable=False, default="")

    assessed_at      = Column(String(40), nullable=False)


# ── 12. personality_responses ─────────────────────────────────────────────────

class PersonalityResponse(Base):
    """Workplace behaviour questionnaire responses and generated preference profile.

    Explicitly NOT a validated psychometric assessment.
    Mandatory disclaimer field cannot be empty.
    """
    __tablename__ = "personality_responses"

    response_id       = Column(String(64), primary_key=True)
    candidate_id      = Column(String(64), ForeignKey("candidates.candidate_id", ondelete="CASCADE"),
                               nullable=False, index=True)
    tenant_id         = Column(String(64), nullable=False, index=True)
    completed_by      = Column(String(64), nullable=False, default="")  # recruiter user_id
    completion_mode   = Column(String(32), nullable=False, default="recruiter_proxy")
    # self_report | recruiter_proxy | interview_guide

    answers_json      = Column(Text,       nullable=False, default="{}")
    # { "A1": "a", "A2": 3, ... }

    # Generated preference profiles — stored as JSON
    profiles_json     = Column(Text,       nullable=False, default="{}")
    # { "communication_style": {"label":"...","description":"..."},  ... }

    recruiter_insights_json = Column(Text, nullable=False, default="[]")
    role_alignment_notes    = Column(Text, nullable=False, default="")

    # This field MUST be non-empty; Supervisor Agent enforces this
    disclaimer        = Column(Text,       nullable=False, default="")

    completed_at      = Column(String(40), nullable=False)


# ── 13. job_match_reports ─────────────────────────────────────────────────────

class JobMatchReport(Base):
    """Candidate-to-job-package matching report."""
    __tablename__ = "job_match_reports"

    report_id              = Column(String(64), primary_key=True)
    candidate_id           = Column(String(64), ForeignKey("candidates.candidate_id", ondelete="CASCADE"),
                                    nullable=False, index=True)
    package_id             = Column(String(64), nullable=False, index=True)
    tenant_id              = Column(String(64), nullable=False, index=True)

    requirements_match_pct = Column(Float,      nullable=False, default=0.0)
    matched_skills_json    = Column(Text,       nullable=False, default="[]")
    missing_skills_json    = Column(Text,       nullable=False, default="[]")
    bonus_skills_json      = Column(Text,       nullable=False, default="[]")
    experience_alignment   = Column(String(64), nullable=False, default="")
    seniority_match        = Column(String(32), nullable=False, default="")

    strength_areas_json    = Column(Text,       nullable=False, default="[]")
    risk_areas_json        = Column(Text,       nullable=False, default="[]")
    role_fit_assessment    = Column(Text,       nullable=False, default="")
    recommendation         = Column(String(64), nullable=False, default="")

    generated_at           = Column(String(40), nullable=False)
