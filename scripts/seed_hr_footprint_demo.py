"""scripts/seed_hr_footprint_demo.py — Phase B.2.1: synthetic Digital-Footprint demo data.

Generates realistic, Turkish-friendly, ETHICALLY SAFE synthetic recruiter
activity for three demo personas:

    demo-persona-a-technical   — leans on technical depth signals
    demo-persona-b-teamfit     — leans on collaboration / team-fit signals
    demo-persona-c-volume      — high-volume, fast-cycling screening style

For EACH persona this script writes, through the exact same code paths and
exact same on-disk stores the live application uses (no parallel storage
format is invented):

    30  decision events     → recruiter_profile_store.update_from_feedback()
                              + audit_logger.log_candidate_event()
                              (mirrors POST /api/hr/recruiter-feedback exactly,
                               see tests/test_hr_phase_b1.py::_seed_decision)
    10  communication events → audit_logger.log_communication_event()
    10  interview events     → audit_logger.log_interview_event()
    10  evaluation events    → audit_logger.log_evaluation_event()
    20  pipeline events      → audit_logger.log_pipeline_event()
    20  tool-usage events    → audit_logger.log_action()  (read back later via
                               audit_logger.read_tool_usage_events(), which
                               derives tool usage from the audit trail —
                               see Phase B.2.2: "do NOT create
                               tool_usage_events.jsonl unless absolutely
                               required")

GUARANTEES
----------
  * Deterministic: a fixed random seed (42) drives every random choice, and
    each persona gets its own *derived but fixed* sub-seed (`SEED * 1000 +
    persona_index`) so regenerating a single persona in isolation produces
    byte-identical *content* to a full run. Re-running this script appends
    a fresh, content-identical batch (the underlying stores are append-only
    JSONL — see audit_logger._append_jsonl).
  * Pure Python, no LLM calls, no network access.
  * No real people, no protected attributes (gender/age/ethnicity/religion/
    health/political/marital-status...), no social-media data, no
    surveillance signals — every name/id/snippet below is a synthetic
    placeholder clearly marked as demo data.
  * Same schema as live logging: every event is written through the exact
    same `audit_logger.log_*_event` / `recruiter_profile_store.*` functions
    the running application calls — see src/pipeline/hr_runner.py and
    src/services/api/hr_router.py for the equivalent live call sites.

CAVEAT — timestamps are NOT frozen
----------------------------------
`log_action`, `log_candidate_event`, `log_communication_event`, etc. all stamp
`datetime.now(timezone.utc)` internally (by design — that's what makes them
correct for live logging). This script intentionally does **not** monkeypatch
that clock (doing so would mean reaching into and changing shared
application code just to make a seed script "more deterministic" — which
the task explicitly asks us not to do: "Do not redesign the architecture.
Extend the existing architecture."). Consequently `created_at` / `timestamp`
/ `ts` fields will differ between runs, while every other field is
byte-for-byte reproducible for a given seed. Tests that check reproducibility
compare content fields and exclude timestamp fields accordingly.

USAGE
-----
    python scripts/seed_hr_footprint_demo.py
    python scripts/seed_hr_footprint_demo.py --seed 42
    python scripts/seed_hr_footprint_demo.py --persona demo-persona-a-technical
    python scripts/seed_hr_footprint_demo.py --data-dir data/hr_profiles_demo
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline.hr import audit_logger
from src.pipeline.hr import recruiter_profile_store as profile_store
from src.pipeline.hr.hr_schemas import TOKEN_ACTION_COSTS

DEFAULT_SEED = 42

PERSONA_IDS = [
    "demo-persona-a-technical",
    "demo-persona-b-teamfit",
    "demo-persona-c-volume",
]

# Per-event-type counts requested by the Phase B.2.1 spec — kept as named
# constants so tests can assert against the exact same numbers.
N_DECISION_EVENTS      = 30
N_COMMUNICATION_EVENTS = 10
N_INTERVIEW_EVENTS     = 10
N_EVALUATION_EVENTS    = 10
N_PIPELINE_EVENTS      = 20
N_TOOL_USAGE_EVENTS    = 20

ALLOWED_RECOMMENDATIONS = (
    "proceed_to_next_round",
    "recruiter_review_required",
    "not_currently_recommended",
)


# ── Synthetic vocabulary banks (no real people, no protected attributes) ─────
# Every "candidate" is a clearly-marked synthetic codename — never a real
# person's name. Job titles are generic role labels. Reasons/strengths/
# questions describe OBSERVABLE WORK ARTIFACTS ONLY (code, communication
# habits, project history) — never personal traits.

_CANDIDATE_CODENAMES = [f"Demo-Aday-{i:03d}" for i in range(1, 81)]

_JOB_TITLES = [
    "Backend Developer",
    "Frontend Developer",
    "Full-Stack Developer",
    "DevOps Engineer",
    "QA Engineer",
    "Data Analyst",
    "Mobile Developer",
    "HR Specialist",
]

_PIPELINE_STAGE_WALK = [
    "applied",
    "screening",
    "ai_screening",
    "technical_review",
    "interview_recommended",
    "hired",
]
_REJECT_STAGE = "rejected"

# Persona-flavoured "reason" phrases for accept/reject/shortlist/review —
# these describe observable work artifacts, never personal characteristics.
_REASON_BANK = {
    "accepted": [
        "teknik mülakatta paylaştığı kod örnekleri net ve test edilebilir",
        "proje geçmişinde ilan gereksinimleriyle örtüşen somut katkılar var",
        "teknik vaka çalışmasındaki çözüm yaklaşımı gereksinimlerle uyumlu",
        "açık kaynak katkıları ilanın teknoloji yığınıyla doğrudan örtüşüyor",
        "teknik sınama çıktısı beklenen kalite eşiğinin üzerinde",
    ],
    "rejected": [
        "paylaşılan proje örnekleri ilanın teknik kapsamını karşılamıyor",
        "teknik sınama çıktısında temel gereksinimler eksik kalmış",
        "özgeçmişte ilan için aranan teknoloji yığını deneyimi görünmüyor",
        "vaka çalışmasındaki çözüm gereksinim eşiğinin altında kalmış",
        "iş geçmişi ilanın kıdem seviyesiyle örtüşmüyor",
    ],
    "shortlisted": [
        "teknik geçmiş görüşmeye değer bulundu, ileri değerlendirme önerilir",
        "proje portföyü ilan gereksinimleriyle yeterli ölçüde örtüşüyor",
        "ön değerlendirme kriterlerini karşıladığı için sonraki adıma alındı",
        "teknik özet ilan kapsamına uygun bulundu",
    ],
    "review": [
        "bazı kriterler karşılanıyor, ek bilgi/portföy talep edilmesi öneriliyor",
        "teknik uyum kısmen sağlanmış, ek görüşme ile netleştirilmesi öneriliyor",
        "özgeçmiş ile pozisyon arasında kısmi örtüşme var, ek inceleme gerekiyor",
    ],
}

# Persona-flavoured decision-bucket weights (accepted, rejected, shortlisted, review)
_PERSONA_DECISION_WEIGHTS = {
    "demo-persona-a-technical": {"accepted": 8, "rejected": 9, "shortlisted": 9, "review": 4},
    "demo-persona-b-teamfit":   {"accepted": 9, "rejected": 7, "shortlisted": 10, "review": 4},
    "demo-persona-c-volume":    {"accepted": 5, "rejected": 16, "shortlisted": 6, "review": 3},
}

# Persona-flavoured score ranges per decision bucket (min, max) — purely
# numeric, deterministic via rng.uniform.
_PERSONA_SCORE_RANGES = {
    "demo-persona-a-technical": {
        "accepted": (78.0, 95.0), "rejected": (28.0, 52.0),
        "shortlisted": (66.0, 80.0), "review": (50.0, 66.0),
    },
    "demo-persona-b-teamfit": {
        "accepted": (74.0, 92.0), "rejected": (32.0, 56.0),
        "shortlisted": (62.0, 78.0), "review": (50.0, 64.0),
    },
    "demo-persona-c-volume": {
        "accepted": (70.0, 90.0), "rejected": (24.0, 50.0),
        "shortlisted": (60.0, 76.0), "review": (46.0, 62.0),
    },
}

# Persona-flavoured email-content raw-fact probabilities (presence markers,
# NOT tone labels). These purely drive which raw boolean facts get recorded.
_PERSONA_EMAIL_PROFILE = {
    "demo-persona-a-technical": {
        "length_range": (260, 480),
        "p_greeting": 0.7, "p_next_steps": 0.8, "p_schedule": 0.6, "p_feedback": 0.4,
        "email_types": ["outreach", "outreach", "interview_invite", "rejection"],
    },
    "demo-persona-b-teamfit": {
        "length_range": (380, 700),
        "p_greeting": 0.95, "p_next_steps": 0.85, "p_schedule": 0.75, "p_feedback": 0.7,
        "email_types": ["outreach", "outreach", "interview_invite", "follow_up"],
    },
    "demo-persona-c-volume": {
        "length_range": (140, 320),
        "p_greeting": 0.5, "p_next_steps": 0.45, "p_schedule": 0.5, "p_feedback": 0.2,
        "email_types": ["outreach", "rejection", "rejection", "outreach"],
    },
}

# Persona-flavoured interview-question banks. Mixed deterministically per
# persona so the RAW generated_questions[] differ in composition — ratio
# computation (technical/behavioral/STAR) is explicitly left to
# footprint_engine, not computed here.
_QUESTION_BANK = {
    "technical": [
        "Bu pozisyonun gerektirdiği teknoloji yığınında karşılaştığınız en zorlu teknik sorunu nasıl çözdünüz?",
        "Az kaynakla yüksek trafiği karşılayan bir sistemi nasıl tasarlardınız?",
        "Kod tabanında performans sorunu tespit ettiğinizde izlediğiniz adımlar nelerdir?",
        "Test kapsamını artırmak için hangi yöntemleri tercih edersiniz ve neden?",
        "Bir API tasarımında geriye dönük uyumluluğu nasıl sağlarsınız?",
        "Üretim ortamında bir hata oluştuğunda izlediğiniz inceleme süreci nasıldır?",
    ],
    "project": [
        "Son bir yılda üzerinde çalıştığınız proje hakkında somut katkılarınızı anlatır mısınız?",
        "Bir projede teknik kapsamı değiştirmeniz gerektiğinde bunu ekibe nasıl ilettiniz?",
        "Kod incelemesi sürecinde geri bildirim alışverişini nasıl yönetiyorsunuz?",
    ],
    "behavioral": [
        "Bir ekip içinde fikir ayrılığı yaşandığında ortak bir çözüme nasıl ulaştınız?",
        "Önceliklerin aniden değiştiği bir durumda iş planınızı nasıl yeniden düzenlediniz?",
        "Birlikte çalıştığınız bir ekip arkadaşına teknik bir konuda nasıl destek oldunuz?",
    ],
    "gap_probe": [
        "Özgeçmişinizde belirtilen proje süresince hangi teknik kararları siz aldınız?",
        "İlan gereksinimleri ile mevcut deneyiminiz arasındaki farkı nasıl kapatmayı planlıyorsunuz?",
    ],
}
_PERSONA_QUESTION_MIX = {
    # (technical, project, behavioral, gap_probe) item counts — sums to 10
    "demo-persona-a-technical": (6, 2, 1, 1),
    "demo-persona-b-teamfit":   (2, 2, 5, 1),
    "demo-persona-c-volume":    (4, 2, 2, 2),
}

# Persona-flavoured strengths/weaknesses banks — describe OBSERVABLE WORK
# ARTIFACTS (code quality, communication clarity, planning habits), never
# personal/protected characteristics.
_STRENGTHS_BANK = {
    "demo-persona-a-technical": [
        "teknik derinlik ve sistem tasarımı yaklaşımı net biçimde ifade edildi",
        "kod örnekleri test edilebilir ve okunabilir yapıda",
        "performans optimizasyonu konusunda somut örnekler sunuldu",
        "mimari kararların gerekçelerini açık biçimde anlattı",
    ],
    "demo-persona-b-teamfit": [
        "ekip içi iletişimi somut örneklerle açıkladı",
        "geri bildirim alışverişine açık bir yaklaşım sergiledi",
        "çapraz ekip koordinasyonunda aktif rol üstlendiğini belirtti",
        "süreç içi paylaşım alışkanlıkları net biçimde tarif edildi",
    ],
    "demo-persona-c-volume": [
        "soruları hızlı ve öz biçimde yanıtladı",
        "temel teknik kavramlara hâkimiyet gösterdi",
        "ilan gereksinimleriyle örtüşen somut deneyim aktardı",
    ],
}
_WEAKNESSES_BANK = {
    "demo-persona-a-technical": [
        "ölçeklenebilirlik senaryolarında detaylandırma sınırlı kaldı",
        "test stratejisi konusunda somut örnek paylaşımı azdı",
        "ileri seviye sistem tasarımı sorularında yanıtlar genel kaldı",
    ],
    "demo-persona-b-teamfit": [
        "çatışma yönetimi örnekleri daha somut olabilirdi",
        "çapraz ekip senaryolarında detaylandırma sınırlı kaldı",
        "geri bildirim verme örnekleri genel düzeyde kaldı",
    ],
    "demo-persona-c-volume": [
        "bazı teknik sorularda yanıtlar yüzeysel kaldı",
        "proje detaylarına dair somut örnek sayısı sınırlı",
        "ilan kapsamına dair hazırlık görece sınırlı görünüyor",
    ],
}
_PERSONA_RECOMMENDATION_WEIGHTS = {
    "demo-persona-a-technical": {"proceed_to_next_round": 4, "recruiter_review_required": 4, "not_currently_recommended": 2},
    "demo-persona-b-teamfit":   {"proceed_to_next_round": 5, "recruiter_review_required": 3, "not_currently_recommended": 2},
    "demo-persona-c-volume":    {"proceed_to_next_round": 2, "recruiter_review_required": 3, "not_currently_recommended": 5},
}

# Persona-flavoured tool-usage distributions (action name -> relative weight).
# Action names are taken directly from TOKEN_ACTION_COSTS — the same
# vocabulary the live audit trail uses, so read_tool_usage_events() (which
# filters audit entries by `action in TOKEN_ACTION_COSTS`) picks them up
# without any new storage format.
_PERSONA_TOOL_WEIGHTS = {
    "demo-persona-a-technical": {
        "interview_questions": 5, "candidate_match": 4, "explanation": 3,
        "cv_parse": 3, "cv_summary": 2, "req_parse": 1, "outreach_draft": 2,
    },
    "demo-persona-b-teamfit": {
        "outreach_draft": 5, "explanation": 4, "profile_update": 3,
        "candidate_match": 3, "interview_questions": 3, "cv_summary": 2,
    },
    "demo-persona-c-volume": {
        "cv_parse": 5, "candidate_match": 4, "shortlist_5": 4,
        "shortlist_10": 2, "batch_rank_5": 2, "cv_summary": 2, "explanation": 1,
    },
}


# ── Small deterministic helpers ───────────────────────────────────────────────

def _weighted_choice(rng: random.Random, weights: dict[str, int]) -> str:
    """Deterministic weighted pick — sorted keys so iteration order never
    depends on dict-construction order (reproducibility across Python builds)."""
    keys = sorted(weights.keys())
    total = sum(weights[k] for k in keys)
    pick = rng.uniform(0, total)
    upto = 0.0
    for k in keys:
        upto += weights[k]
        if pick <= upto:
            return k
    return keys[-1]


def _persona_seed(global_seed: int, persona_id: str) -> int:
    """Derive a fixed, persona-specific sub-seed from the global seed.

    Using the *position* in PERSONA_IDS (not hash(persona_id), which is
    salted per-process unless PYTHONHASHSEED is fixed) guarantees that
    regenerating a single persona in isolation produces byte-identical
    content to a full three-persona run.
    """
    return global_seed * 1000 + PERSONA_IDS.index(persona_id)


# ── Per-event-type generation ─────────────────────────────────────────────────

def _seed_decision_events(rid: str, persona_id: str, rng: random.Random) -> None:
    """Mirrors POST /api/hr/recruiter-feedback exactly (see _seed_decision in
    tests/test_hr_phase_b1.py): update_from_feedback + log_candidate_event,
    batched into shortlist_feedback records every 5 decisions."""
    weights = _PERSONA_DECISION_WEIGHTS[persona_id]
    score_ranges = _PERSONA_SCORE_RANGES[persona_id]
    job_titles = _JOB_TITLES

    batch_accepted: list[str] = []
    batch_rejected: list[str] = []
    batch_index = 0

    for i in range(N_DECISION_EVENTS):
        decision = _weighted_choice(rng, weights)
        candidate_name = _CANDIDATE_CODENAMES[i % len(_CANDIDATE_CODENAMES)]
        job_title = job_titles[i % len(job_titles)]
        reason = rng.choice(_REASON_BANK[decision])
        lo, hi = score_ranges[decision]
        score = round(rng.uniform(lo, hi), 1)

        profile = profile_store.load_profile(rid)
        profile_store.update_from_feedback(
            profile, candidate_name=candidate_name, decision=decision,
            reason=reason, req_title=job_title,
        )
        audit_logger.log_candidate_event(
            rid, candidate_name=candidate_name, job_title=job_title,
            decision=decision, score=score, action_type="recruiter_feedback",
        )

        if decision == "accepted" or decision == "shortlisted":
            batch_accepted.append(candidate_name)
        elif decision == "rejected":
            batch_rejected.append(candidate_name)

        if (i + 1) % 5 == 0:
            profile = profile_store.load_profile(rid)
            profile_store.record_shortlist_feedback(
                profile,
                shortlist_id=f"{rid}-seed-shortlist-{batch_index:02d}",
                accepted_ids=list(batch_accepted),
                rejected_ids=list(batch_rejected),
                comment="[demo-seed] toplu değerlendirme notu",
            )
            batch_accepted, batch_rejected = [], []
            batch_index += 1


def _seed_communication_events(rid: str, persona_id: str, rng: random.Random) -> None:
    profile = _PERSONA_EMAIL_PROFILE[persona_id]
    lo_len, hi_len = profile["length_range"]
    job_titles = _JOB_TITLES

    for i in range(N_COMMUNICATION_EVENTS):
        candidate_name = _CANDIDATE_CODENAMES[(i * 7) % len(_CANDIDATE_CODENAMES)]
        candidate_id = f"{rid}-cand-comm-{i:02d}"
        job_title = job_titles[(i * 3) % len(job_titles)]
        email_type = profile["email_types"][i % len(profile["email_types"])]
        email_length = rng.randint(lo_len, hi_len)
        audit_logger.log_communication_event(
            rid,
            candidate_id=candidate_id,
            candidate_name=candidate_name,
            job_id="",
            job_title=job_title,
            email_type=email_type,
            email_length=email_length,
            contains_greeting=rng.random() < profile["p_greeting"],
            contains_next_steps=rng.random() < profile["p_next_steps"],
            contains_schedule=rng.random() < profile["p_schedule"],
            contains_feedback=rng.random() < profile["p_feedback"],
            candidate_score=round(rng.uniform(45.0, 92.0), 1),
        )


def _seed_interview_events(rid: str, persona_id: str, rng: random.Random) -> None:
    n_tech, n_proj, n_beh, n_gap = _PERSONA_QUESTION_MIX[persona_id]
    job_titles = _JOB_TITLES

    for i in range(N_INTERVIEW_EVENTS):
        candidate_id = f"{rid}-cand-iv-{i:02d}"
        job_title = job_titles[(i * 5) % len(job_titles)]

        questions: list[str] = []
        questions += rng.sample(_QUESTION_BANK["technical"], min(n_tech, len(_QUESTION_BANK["technical"])))
        questions += rng.sample(_QUESTION_BANK["project"], min(n_proj, len(_QUESTION_BANK["project"])))
        questions += rng.sample(_QUESTION_BANK["behavioral"], min(n_beh, len(_QUESTION_BANK["behavioral"])))
        questions += rng.sample(_QUESTION_BANK["gap_probe"], min(n_gap, len(_QUESTION_BANK["gap_probe"])))
        rng.shuffle(questions)

        audit_logger.log_interview_event(
            rid,
            candidate_id=candidate_id,
            job_id="",
            job_title=job_title,
            generated_questions=questions,
            candidate_score=round(rng.uniform(45.0, 92.0), 1),
        )


def _seed_evaluation_events(rid: str, persona_id: str, rng: random.Random) -> None:
    strengths_bank = _STRENGTHS_BANK[persona_id]
    weaknesses_bank = _WEAKNESSES_BANK[persona_id]
    rec_weights = _PERSONA_RECOMMENDATION_WEIGHTS[persona_id]
    job_titles = _JOB_TITLES

    for i in range(N_EVALUATION_EVENTS):
        candidate_id = f"{rid}-cand-eval-{i:02d}"
        job_title = job_titles[(i * 2) % len(job_titles)]
        n_strengths = 2 + (i % 2)
        n_weaknesses = 1 + (i % 2)
        strengths = rng.sample(strengths_bank, min(n_strengths, len(strengths_bank)))
        weaknesses = rng.sample(weaknesses_bank, min(n_weaknesses, len(weaknesses_bank)))
        recommendation = _weighted_choice(rng, rec_weights)
        assert recommendation in ALLOWED_RECOMMENDATIONS

        audit_logger.log_evaluation_event(
            rid,
            candidate_id=candidate_id,
            job_id="",
            job_title=job_title,
            strengths=strengths,
            weaknesses=weaknesses,
            recommendation=recommendation,
            candidate_score=round(rng.uniform(45.0, 92.0), 1),
        )


def _seed_pipeline_events(rid: str, persona_id: str, rng: random.Random) -> None:
    """Walk a set of synthetic candidates through stage transitions, producing
    exactly N_PIPELINE_EVENTS raw from→to records (raw facts only — no
    bottleneck judgment is computed or stored here)."""
    job_titles = _JOB_TITLES
    n_candidates = 8
    transitions_per_candidate = [3, 2, 3, 2, 2, 3, 2, 3]  # sums to 20
    assert sum(transitions_per_candidate) == N_PIPELINE_EVENTS

    emitted = 0
    for c in range(n_candidates):
        candidate_id = f"{rid}-cand-pipe-{c:02d}"
        candidate_name = _CANDIDATE_CODENAMES[(c * 11) % len(_CANDIDATE_CODENAMES)]
        job_title = job_titles[c % len(job_titles)]
        candidate_score = round(rng.uniform(40.0, 92.0), 1)

        n_steps = transitions_per_candidate[c]
        # Persona C (volume) rejects earlier/more often; A/B progress further.
        reject_early = persona_id == "demo-persona-c-volume" and (c % 2 == 0)

        path = list(_PIPELINE_STAGE_WALK[: n_steps + 1])
        if reject_early:
            path = path[:-1] + [_REJECT_STAGE]

        for s in range(len(path) - 1):
            audit_logger.log_pipeline_event(
                rid,
                candidate_id=candidate_id,
                candidate_name=candidate_name,
                job_id="",
                job_title=job_title,
                from_stage=path[s],
                to_stage=path[s + 1],
                candidate_score=candidate_score,
            )
            emitted += 1

    # Top up to exactly N_PIPELINE_EVENTS if rounding left us short (keeps the
    # spec's exact count guaranteed regardless of path-truncation above).
    extra_idx = 0
    while emitted < N_PIPELINE_EVENTS:
        candidate_id = f"{rid}-cand-pipe-extra-{extra_idx:02d}"
        candidate_name = _CANDIDATE_CODENAMES[(extra_idx * 13) % len(_CANDIDATE_CODENAMES)]
        job_title = job_titles[extra_idx % len(job_titles)]
        audit_logger.log_pipeline_event(
            rid,
            candidate_id=candidate_id,
            candidate_name=candidate_name,
            job_id="",
            job_title=job_title,
            from_stage="screening",
            to_stage="ai_screening",
            candidate_score=round(rng.uniform(40.0, 92.0), 1),
        )
        emitted += 1
        extra_idx += 1


def _seed_tool_usage_events(rid: str, persona_id: str, rng: random.Random) -> None:
    """Writes through audit_logger.log_action — the SAME store the live
    pipeline writes to (audit_<rid>.jsonl). read_tool_usage_events() derives
    tool-usage purely from this trail; no parallel store is created."""
    weights = _PERSONA_TOOL_WEIGHTS[persona_id]
    for i in range(N_TOOL_USAGE_EVENTS):
        action = _weighted_choice(rng, weights)
        token_cost = TOKEN_ACTION_COSTS.get(action, 0)
        remaining = max(0, 5000 - token_cost * (i + 1))
        audit_logger.log_action(
            rid, action, session_id=f"{rid}-seed-session-{i:02d}",
            token_cost=token_cost, token_remaining=remaining,
            result_summary=f"[demo-seed] {action} #{i:02d}",
        )


# ── Persona orchestration ─────────────────────────────────────────────────────

def seed_persona(persona_id: str, *, global_seed: int = DEFAULT_SEED) -> dict[str, int]:
    """Generate the full footprint dataset for one persona. Returns counts
    written, keyed by event type (useful for tests/reporting)."""
    rng = random.Random(_persona_seed(global_seed, persona_id))

    _seed_decision_events(persona_id, persona_id, rng)
    _seed_communication_events(persona_id, persona_id, rng)
    _seed_interview_events(persona_id, persona_id, rng)
    _seed_evaluation_events(persona_id, persona_id, rng)
    _seed_pipeline_events(persona_id, persona_id, rng)
    _seed_tool_usage_events(persona_id, persona_id, rng)

    return {
        "decision_events":      N_DECISION_EVENTS,
        "communication_events": N_COMMUNICATION_EVENTS,
        "interview_events":     N_INTERVIEW_EVENTS,
        "evaluation_events":    N_EVALUATION_EVENTS,
        "pipeline_events":      N_PIPELINE_EVENTS,
        "tool_usage_events":    N_TOOL_USAGE_EVENTS,
    }


def seed_all(*, global_seed: int = DEFAULT_SEED, persona_ids: list[str] | None = None) -> dict[str, dict[str, int]]:
    ids = persona_ids or PERSONA_IDS
    return {pid: seed_persona(pid, global_seed=global_seed) for pid in ids}


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Seed deterministic synthetic Digital-Footprint demo data "
                    "(Phase B.2.1) through the live audit_logger / "
                    "recruiter_profile_store stores.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help=f"Global random seed (default: {DEFAULT_SEED}).")
    parser.add_argument("--persona", action="append", dest="personas",
                        choices=PERSONA_IDS, default=None,
                        help="Limit to one persona (repeatable). Default: all three.")
    parser.add_argument("--data-dir", default=None,
                        help="Override data directory (default: data/hr_profiles).")
    args = parser.parse_args()

    if args.data_dir:
        audit_logger._DATA_DIR = Path(args.data_dir)
        profile_store._DATA_DIR = Path(args.data_dir)

    results = seed_all(global_seed=args.seed, persona_ids=args.personas)

    print(f"Seed: {args.seed}")
    print(f"Data directory: {audit_logger._DATA_DIR}")
    for persona_id, counts in results.items():
        total = sum(counts.values())
        print(f"\n[{persona_id}] wrote {total} events:")
        for key, n in counts.items():
            print(f"    {key:22s} {n}")


if __name__ == "__main__":
    main()
