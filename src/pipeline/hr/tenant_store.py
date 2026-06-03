"""pipeline/hr/tenant_store.py — SaaS tenant/company quota layer.

Each company (tenant) has a subscription plan with a monthly token quota.
Usage is tracked per-tenant, persisted to disk, and auto-resets on the first
day of each month.

Persistence: data/hr_tenants/<tenant_id>.json
"""
from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

# ── SaaS plan catalogue ───────────────────────────────────────────────────────

SAAS_PLANS: dict[str, dict] = {
    "starter": {
        "name":                  "Starter",
        "monthly_quota":         50_000,
        "seat_limit":            5,
        "cv_analyses_per_day":   25,
        "price_usd":             49,
        "overage_per_1k_tokens": 0.02,
        "description":           "Small teams getting started with AI-powered recruiting",
        "features": [
            "50K AI tokens/month",
            "5 recruiter seats",
            "25 CV analyses/day",
            "Basic reporting",
            "Email support",
        ],
    },
    "professional": {
        "name":                  "Professional",
        "monthly_quota":         500_000,
        "seat_limit":            None,
        "cv_analyses_per_day":   None,
        "price_usd":             199,
        "overage_per_1k_tokens": 0.015,
        "description":           "Growing HR teams with advanced AI needs",
        "features": [
            "500K AI tokens/month",
            "Unlimited recruiter seats",
            "Unlimited CV analyses",
            "Analytics dashboard",
            "ATS integrations",
            "n8n workflow automation",
            "Priority support",
        ],
    },
    "enterprise": {
        "name":                  "Enterprise",
        "monthly_quota":         None,
        "seat_limit":            None,
        "cv_analyses_per_day":   None,
        "price_usd":             None,
        "overage_per_1k_tokens": None,
        "description":           "Custom scale with dedicated infrastructure",
        "features": [
            "Custom AI token quota",
            "Unlimited recruiter seats",
            "Dedicated AI cluster",
            "SSO & SAML",
            "Audit logs",
            "SLA guarantee",
            "Dedicated account manager",
            "Custom ATS integrations",
        ],
    },
}

CREDIT_PACKS: dict[str, dict] = {
    "pack_10k":  {"tokens": 10_000,  "price_usd": 5,  "label": "10K tokens",  "note": "~2 extra CV analyses"},
    "pack_50k":  {"tokens": 50_000,  "price_usd": 20, "label": "50K tokens",  "note": "~10 extra CV analyses"},
    "pack_200k": {"tokens": 200_000, "price_usd": 70, "label": "200K tokens", "note": "~40 extra CV analyses"},
}

_DEFAULT_PLAN = "professional"
_DATA_DIR     = Path("data/hr_tenants")
_lock         = threading.Lock()


# ── Internal helpers ──────────────────────────────────────────────────────────

def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _next_reset_date() -> str:
    """ISO date of the first day of next calendar month."""
    today = date.today()
    year, month = (
        (today.year + 1, 1) if today.month == 12
        else (today.year, today.month + 1)
    )
    return date(year, month, 1).isoformat()


def _current_period_start() -> str:
    """ISO date of the first day of the current calendar month."""
    today = date.today()
    return date(today.year, today.month, 1).isoformat()


def _tenant_path(tenant_id: str) -> Path:
    return _DATA_DIR / f"{tenant_id}.json"


def _ensure_dir() -> None:
    _DATA_DIR.mkdir(parents=True, exist_ok=True)


# ── Data model ────────────────────────────────────────────────────────────────

@dataclass
class TenantAccount:
    """
    Company-level SaaS account.

    Keyed by tenant_id (e.g. "acme-corp").
    Multiple recruiters can belong to the same tenant.
    """
    tenant_id:        str
    company_name:     str
    plan:             str
    monthly_quota:    int
    used_tokens:      int
    quota_reset_date: str
    created_at:       str
    quota_events:     list

    # Billing period tracking
    billing_period_start: str = ""

    # Seat model
    seats_used: int = 1

    # CV analysis counters (reset monthly / daily)
    cv_analyses_month: int = 0
    cv_analyses_today: int = 0
    last_cv_date:      str = ""

    # Daily usage history — list of {"date": "YYYY-MM-DD", "tokens": int}
    daily_usage: list = field(default_factory=list)

    # Additional AI credits purchased this billing period
    extra_credits: int = 0

    # Per-tenant n8n automation configuration
    # Keys: enabled, candidate_intake_webhook, email_workflow_webhook,
    #       webhook_secret, mode ("shared" | "dedicated")
    n8n_config: dict = field(default_factory=dict)

    # ── Computed properties ───────────────────────────────────────────────────

    @property
    def total_quota(self) -> int:
        return self.monthly_quota + self.extra_credits

    @property
    def remaining_tokens(self) -> int:
        return max(0, self.total_quota - self.used_tokens)

    @property
    def is_quota_exhausted(self) -> bool:
        return self.remaining_tokens <= 0

    @property
    def plan_name(self) -> str:
        return SAAS_PLANS.get(self.plan, {}).get("name", self.plan.capitalize())

    @property
    def usage_pct_used(self) -> int:
        """0–100: percentage of total quota CONSUMED (bar fills as you use more)."""
        q = self.total_quota
        if q <= 0:
            return 0
        return max(0, min(100, round(100 * self.used_tokens / q)))

    @property
    def usage_pct(self) -> int:
        """Backward compat: percentage of quota REMAINING (0–100)."""
        return max(0, 100 - self.usage_pct_used)

    @property
    def days_elapsed_in_period(self) -> int:
        try:
            start = date.fromisoformat(
                self.billing_period_start or _current_period_start()
            )
            return max(1, (date.today() - start).days + 1)
        except Exception:
            return 1

    @property
    def avg_tokens_per_day(self) -> int:
        return max(0, self.used_tokens // self.days_elapsed_in_period)

    @property
    def forecast_days_remaining(self):
        """Days until quota exhaustion at current burn rate. None if no usage."""
        avg = self.avg_tokens_per_day
        if avg <= 0:
            return None
        remaining = self.remaining_tokens
        if remaining <= 0:
            return 0
        return remaining // avg


def _default_n8n_config() -> dict:
    """Return a blank per-tenant n8n configuration."""
    return {
        "enabled":                  False,
        "candidate_intake_webhook": "",
        "email_workflow_webhook":   "",
        "webhook_secret":           "",
        "mode":                     "shared",
    }


def _default_tenant(tenant_id: str, company_name: str = "") -> TenantAccount:
    plan = _DEFAULT_PLAN
    now  = _now_iso()
    return TenantAccount(
        tenant_id            = tenant_id,
        company_name         = company_name or "Demo Company",
        plan                 = plan,
        monthly_quota        = SAAS_PLANS[plan]["monthly_quota"],
        used_tokens          = 0,
        quota_reset_date     = _next_reset_date(),
        created_at           = now,
        quota_events         = [{
            "type":      "plan_change",
            "amount":    SAAS_PLANS[plan]["monthly_quota"],
            "timestamp": now,
            "note":      f"Initial plan: {plan} ({SAAS_PLANS[plan]['monthly_quota']:,} tokens/month)",
        }],
        billing_period_start = _current_period_start(),
        seats_used           = 1,
        cv_analyses_month    = 0,
        cv_analyses_today    = 0,
        last_cv_date         = "",
        daily_usage          = [],
        extra_credits        = 0,
        n8n_config           = _default_n8n_config(),
    )


# ── DB routing helper ─────────────────────────────────────────────────────────

def _use_db() -> bool:
    import os  # noqa: PLC0415
    return os.environ.get("HR_DB_BACKEND", "json").lower() == "sqlite"


def _dict_to_account(d: dict) -> "TenantAccount":
    """Convert a plain dict (from DB or JSON) to a TenantAccount dataclass."""
    plan_key = d.get("plan", _DEFAULT_PLAN)
    return TenantAccount(
        tenant_id            = d["tenant_id"],
        company_name         = d.get("company_name", "Demo Company"),
        plan                 = plan_key,
        monthly_quota        = d.get(
            "monthly_quota",
            SAAS_PLANS.get(plan_key, SAAS_PLANS[_DEFAULT_PLAN])["monthly_quota"],
        ),
        used_tokens          = d.get("used_tokens", 0),
        quota_reset_date     = d.get("quota_reset_date", _next_reset_date()),
        created_at           = d.get("created_at", _now_iso()),
        quota_events         = d.get("quota_events", []),
        billing_period_start = d.get("billing_period_start", _current_period_start()),
        seats_used           = d.get("seats_used", 1),
        cv_analyses_month    = d.get("cv_analyses_month", 0),
        cv_analyses_today    = d.get("cv_analyses_today", 0),
        last_cv_date         = d.get("last_cv_date", ""),
        daily_usage          = d.get("daily_usage", []),
        extra_credits        = d.get("extra_credits", 0),
        n8n_config           = d.get("n8n_config", _default_n8n_config()),
    )


# ── Persistence ───────────────────────────────────────────────────────────────

def load_tenant(tenant_id: str, company_name: str = "") -> TenantAccount:
    """
    Load tenant from disk (JSON) or database (SQLite), depending on HR_DB_BACKEND.

    Auto-creates a Professional-plan tenant if none exists.
    Auto-resets monthly quota when quota_reset_date is today or in the past.
    """
    if _use_db():
        from src.pipeline.hr.db_repositories import (   # noqa: PLC0415
            load_tenant_dict, create_tenant,
        )
        d = load_tenant_dict(tenant_id)
        if d is None:
            create_tenant(tenant_id, company_name=company_name or tenant_id)
            d = load_tenant_dict(tenant_id) or {}
            d.setdefault("tenant_id", tenant_id)
        tenant = _dict_to_account(d)
        # Auto monthly reset (same logic as JSON path)
        reset_date = date.fromisoformat(tenant.quota_reset_date)
        if date.today() >= reset_date:
            tenant.quota_events.append({
                "type": "monthly_reset", "amount": tenant.monthly_quota,
                "timestamp": _now_iso(),
                "note": f"Monthly reset — previous usage: {tenant.used_tokens:,} / {tenant.monthly_quota:,}",
            })
            tenant.used_tokens = 0
            tenant.quota_reset_date = _next_reset_date()
            tenant.billing_period_start = _current_period_start()
            tenant.cv_analyses_month = 0
            tenant.cv_analyses_today = 0
            tenant.last_cv_date = ""
            tenant.daily_usage = []
            tenant.extra_credits = 0
            _save_tenant(tenant)
        return tenant

    path = _tenant_path(tenant_id)

    if path.exists():
        try:
            with open(path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            plan_key = raw.get("plan", _DEFAULT_PLAN)
            tenant = TenantAccount(
                tenant_id            = raw["tenant_id"],
                company_name         = raw.get("company_name", company_name or "Demo Company"),
                plan                 = plan_key,
                monthly_quota        = raw.get(
                    "monthly_quota",
                    SAAS_PLANS.get(plan_key, SAAS_PLANS[_DEFAULT_PLAN])["monthly_quota"],
                ),
                used_tokens          = raw.get("used_tokens", 0),
                quota_reset_date     = raw.get("quota_reset_date", _next_reset_date()),
                created_at           = raw.get("created_at", _now_iso()),
                quota_events         = raw.get("quota_events", []),
                billing_period_start = raw.get("billing_period_start", _current_period_start()),
                seats_used           = raw.get("seats_used", 1),
                cv_analyses_month    = raw.get("cv_analyses_month", 0),
                cv_analyses_today    = raw.get("cv_analyses_today", 0),
                last_cv_date         = raw.get("last_cv_date", ""),
                daily_usage          = raw.get("daily_usage", []),
                extra_credits        = raw.get("extra_credits", 0),
                n8n_config           = raw.get("n8n_config", _default_n8n_config()),
            )
        except Exception as exc:
            logger.warning("tenant load failed %s: %s — using defaults", tenant_id, exc)
            tenant = _default_tenant(tenant_id, company_name)
    else:
        tenant = _default_tenant(tenant_id, company_name)
        _save_tenant(tenant)

    # Auto monthly reset
    reset_date = date.fromisoformat(tenant.quota_reset_date)
    if date.today() >= reset_date:
        logger.info("monthly quota reset for tenant=%s prev_used=%d", tenant_id, tenant.used_tokens)
        tenant.quota_events.append({
            "type":      "monthly_reset",
            "amount":    tenant.monthly_quota,
            "timestamp": _now_iso(),
            "note":      f"Monthly reset — previous usage: {tenant.used_tokens:,} / {tenant.monthly_quota:,}",
        })
        tenant.used_tokens          = 0
        tenant.quota_reset_date     = _next_reset_date()
        tenant.billing_period_start = _current_period_start()
        tenant.cv_analyses_month    = 0
        tenant.cv_analyses_today    = 0
        tenant.last_cv_date         = ""
        tenant.daily_usage          = []
        tenant.extra_credits        = 0
        _save_tenant(tenant)

    return tenant


def _save_tenant(tenant: TenantAccount) -> None:
    if _use_db():
        from src.pipeline.hr.db_repositories import save_tenant_dict  # noqa: PLC0415
        from dataclasses import asdict                                 # noqa: PLC0415
        d = {
            "tenant_id":            tenant.tenant_id,
            "company_name":         tenant.company_name,
            "plan":                 tenant.plan,
            "monthly_quota":        tenant.monthly_quota,
            "used_tokens":          tenant.used_tokens,
            "quota_reset_date":     tenant.quota_reset_date,
            "created_at":           tenant.created_at,
            "quota_events":         tenant.quota_events[-100:],
            "billing_period_start": tenant.billing_period_start,
            "seats_used":           tenant.seats_used,
            "cv_analyses_month":    tenant.cv_analyses_month,
            "cv_analyses_today":    tenant.cv_analyses_today,
            "last_cv_date":         tenant.last_cv_date,
            "daily_usage":          tenant.daily_usage[-30:],
            "extra_credits":        tenant.extra_credits,
            "n8n_config":           tenant.n8n_config,
        }
        save_tenant_dict(d)
        return

    _ensure_dir()
    path = _tenant_path(tenant.tenant_id)
    with _lock:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "tenant_id":            tenant.tenant_id,
                    "company_name":         tenant.company_name,
                    "plan":                 tenant.plan,
                    "monthly_quota":        tenant.monthly_quota,
                    "used_tokens":          tenant.used_tokens,
                    "quota_reset_date":     tenant.quota_reset_date,
                    "created_at":           tenant.created_at,
                    "quota_events":         tenant.quota_events[-100:],
                    "billing_period_start": tenant.billing_period_start,
                    "seats_used":           tenant.seats_used,
                    "cv_analyses_month":    tenant.cv_analyses_month,
                    "cv_analyses_today":    tenant.cv_analyses_today,
                    "last_cv_date":         tenant.last_cv_date,
                    "daily_usage":          tenant.daily_usage[-30:],
                    "extra_credits":        tenant.extra_credits,
                    "n8n_config":           tenant.n8n_config,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )


# ── Public API ────────────────────────────────────────────────────────────────

def deduct_tokens(
    tenant: TenantAccount,
    amount: int,
    note: str = "",
    is_cv_analysis: bool = False,
) -> None:
    """Deduct tokens from tenant quota, track daily usage, optionally count a CV analysis."""
    if amount <= 0:
        return

    tenant.used_tokens = min(tenant.used_tokens + amount, tenant.total_quota)

    # Daily usage tracking (rolling 30-day window)
    today = date.today().isoformat()
    if tenant.daily_usage and tenant.daily_usage[-1]["date"] == today:
        tenant.daily_usage[-1]["tokens"] += amount
    else:
        tenant.daily_usage.append({"date": today, "tokens": amount})
    tenant.daily_usage = tenant.daily_usage[-30:]

    # CV analysis counter — reset today's count when date rolls over
    if is_cv_analysis:
        if tenant.last_cv_date != today:
            tenant.cv_analyses_today = 0
            tenant.last_cv_date      = today
        tenant.cv_analyses_month += 1
        tenant.cv_analyses_today += 1

    tenant.quota_events.append({
        "type":      "usage",
        "amount":    amount,
        "timestamp": _now_iso(),
        "note":      note,
    })
    _save_tenant(tenant)


def purchase_credits(tenant_id: str, tokens: int, pack_id: str = "") -> TenantAccount:
    """
    Add purchased AI credits to the current billing period.

    Demo mode: credits added immediately.
    Production: call this from a Stripe webhook after payment confirmation.
    """
    if tokens <= 0:
        raise ValueError("tokens must be > 0")
    tenant = load_tenant(tenant_id)
    tenant.extra_credits += tokens
    tenant.quota_events.append({
        "type":      "credits_purchased",
        "amount":    tokens,
        "timestamp": _now_iso(),
        "note":      f"Credits purchased: +{tokens:,} tokens (pack={pack_id or 'custom'})",
    })
    _save_tenant(tenant)
    return tenant


def log_upgrade_request(tenant_id: str, requested_plan: str, reason: str = "") -> None:
    """Log a plan upgrade intent. Production: create CRM lead + trigger sales flow."""
    tenant = load_tenant(tenant_id)
    tenant.quota_events.append({
        "type":      "upgrade_request",
        "amount":    0,
        "timestamp": _now_iso(),
        "note":      f"Upgrade request → {requested_plan} (reason={reason})",
    })
    _save_tenant(tenant)


def increase_quota(tenant_id: str, additional_tokens: int) -> TenantAccount:
    """
    Internal admin action: increase this month's quota.

    Not exposed in the production UI. Use purchase_credits() for end-user flows.
    """
    if additional_tokens <= 0:
        raise ValueError("additional_tokens must be > 0")
    tenant = load_tenant(tenant_id)
    logger.info(
        "quota increase tenant=%s amount=%d new_quota=%d",
        tenant_id, additional_tokens, tenant.monthly_quota + additional_tokens,
    )
    tenant.monthly_quota += additional_tokens
    tenant.quota_events.append({
        "type":      "admin_increase",
        "amount":    additional_tokens,
        "timestamp": _now_iso(),
        "note":      f"Admin quota increase: +{additional_tokens:,} → new monthly quota: {tenant.monthly_quota:,}",
    })
    _save_tenant(tenant)
    return tenant


def tenant_for_recruiter(recruiter_id: str) -> str:
    """
    Map a recruiter_id (user_id when auth is enabled, or a legacy demo string)
    to their company tenant_id.

    When HR_AUTH_ENABLED=true  → look up the user in auth_store.
    When HR_AUTH_ENABLED=false → fall back to "demo-company" for all IDs.
    """
    import os  # noqa: PLC0415
    if os.environ.get("HR_AUTH_ENABLED", "false").lower() == "true":
        try:
            from src.pipeline.hr.auth_store import tenant_id_for_user  # noqa: PLC0415
            tid = tenant_id_for_user(recruiter_id)
            if tid:
                return tid
        except Exception as exc:
            logger.warning("tenant_for_recruiter lookup failed: %s", exc)
    # Demo fallback — all demo sessions share one company
    return "demo-company"


def update_n8n_config(tenant_id: str, n8n_config: dict) -> TenantAccount:
    """Persist per-tenant n8n configuration."""
    tenant = load_tenant(tenant_id)
    tenant.n8n_config = {**_default_n8n_config(), **n8n_config}
    _save_tenant(tenant)
    return tenant


def tenant_as_dict(tenant: TenantAccount) -> dict:
    """
    Full serialization for API responses — includes billing, analytics, and forecast.
    """
    plan_info = SAAS_PLANS.get(tenant.plan, {})

    avg_per_cv = (
        tenant.used_tokens // tenant.cv_analyses_month
        if tenant.cv_analyses_month > 0 else 0
    )

    # Last 7 days of daily usage sorted ascending for sparkline rendering
    daily_summary = sorted(tenant.daily_usage[-7:], key=lambda d: d["date"])

    return {
        # Identity
        "tenant_id":    tenant.tenant_id,
        "company_name": tenant.company_name,

        # Plan
        "plan":           tenant.plan,
        "plan_name":      tenant.plan_name,
        "plan_desc":      plan_info.get("description", ""),
        "plan_features":  plan_info.get("features", []),
        "plan_price_usd": plan_info.get("price_usd"),
        "overage_per_1k": plan_info.get("overage_per_1k_tokens"),

        # Quota
        "monthly_quota":        tenant.monthly_quota,
        "extra_credits":        tenant.extra_credits,
        "total_quota":          tenant.total_quota,
        "used_tokens":          tenant.used_tokens,
        "remaining_tokens":     tenant.remaining_tokens,
        "usage_pct":            tenant.usage_pct,       # backward compat (remaining%)
        "usage_pct_used":       tenant.usage_pct_used,  # consumed% — use for UI fill bar
        "quota_reset_date":     tenant.quota_reset_date,
        "billing_period_start": tenant.billing_period_start,
        "is_quota_exhausted":   tenant.is_quota_exhausted,

        # Seats
        "seats_used": tenant.seats_used,
        "seat_limit": plan_info.get("seat_limit"),

        # Analytics
        "cv_analyses_month": tenant.cv_analyses_month,
        "cv_analyses_today": tenant.cv_analyses_today,
        "avg_tokens_per_cv": avg_per_cv,

        # Forecast
        "days_elapsed":            tenant.days_elapsed_in_period,
        "avg_tokens_per_day":      tenant.avg_tokens_per_day,
        "forecast_days_remaining": tenant.forecast_days_remaining,

        # Daily usage sparkline (last 7 days)
        "daily_usage_summary": daily_summary,

        # Per-tenant n8n integration config (secret masked for frontend safety)
        "n8n_config": {
            "enabled":                  tenant.n8n_config.get("enabled", False),
            "candidate_intake_webhook": tenant.n8n_config.get("candidate_intake_webhook", ""),
            "email_workflow_webhook":   tenant.n8n_config.get("email_workflow_webhook", ""),
            "webhook_secret_set":       bool(tenant.n8n_config.get("webhook_secret", "")),
            "mode":                     tenant.n8n_config.get("mode", "shared"),
        },
    }
