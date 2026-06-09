"""tests/test_hr_phase_b2.py — Phase B.2.1 / B.2.2: Digital-Footprint data acquisition.

Phase B.2 adds the data-collection layer the (future, NOT-yet-built) footprint
analysis will read from. It deliberately does NOT add any recommendation
engine, persona generation, or automated decision making — these tests only
verify that:

  1. the synthetic seed script (B.2.1) is deterministic and reproducible,
  2. every new raw event store has the exact schema specified (raw facts only
     — no interpreted "tone"/ratio/style fields),
  3. the four new live-logging hooks (B.2.2) write through the existing
     audit_logger machinery (same _append_jsonl / _recruiter_dir helpers,
     same on-disk JSONL stores) — no parallel storage format,
  4. seeded data is structurally readable by footprint_engine without error.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest

from src.pipeline.hr import audit_logger
from src.pipeline.hr import recruiter_profile_store as profile_store
from src.pipeline.hr import footprint_engine
from src.pipeline.hr.hr_schemas import TOKEN_ACTION_COSTS

import scripts.seed_hr_footprint_demo as seed_script


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def isolated_stores(tmp_path, monkeypatch):
    monkeypatch.setattr(audit_logger, "_DATA_DIR", tmp_path / "hr_profiles")
    monkeypatch.setattr(profile_store, "_DATA_DIR", tmp_path / "hr_profiles")
    monkeypatch.setenv("HR_AUTH_ENABLED", "false")
    return tmp_path


def _strip_volatile(record: dict) -> dict:
    """Drop fields that are expected to vary run-to-run (wall-clock stamps)."""
    return {k: v for k, v in record.items() if k not in ("created_at", "timestamp", "ts")}


# ── 1. Seed script reproducibility ───────────────────────────────────────────

def test_seed_script_is_reproducible(tmp_path, monkeypatch):
    """Same seed → byte-identical content (timestamps excluded) across runs,
    and across a full run vs. a single-persona run (derived sub-seeds)."""
    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"

    monkeypatch.setattr(audit_logger, "_DATA_DIR", dir_a)
    monkeypatch.setattr(profile_store, "_DATA_DIR", dir_a)
    seed_script.seed_persona("demo-persona-a-technical", global_seed=42)

    monkeypatch.setattr(audit_logger, "_DATA_DIR", dir_b)
    monkeypatch.setattr(profile_store, "_DATA_DIR", dir_b)
    seed_script.seed_persona("demo-persona-a-technical", global_seed=42)

    for fname in (
        "communication_events.jsonl", "interview_events.jsonl",
        "evaluation_events.jsonl", "pipeline_events.jsonl", "candidates.jsonl",
    ):
        recs_a = [_strip_volatile(r) for r in audit_logger._read_jsonl_tail(
            dir_a / "demo-persona-a-technical" / fname, 1000)]
        recs_b = [_strip_volatile(r) for r in audit_logger._read_jsonl_tail(
            dir_b / "demo-persona-a-technical" / fname, 1000)]
        assert recs_a == recs_b, f"{fname} differs across identical-seed runs"
        assert len(recs_a) > 0


def test_seed_script_persona_subseed_independent_of_full_run(tmp_path, monkeypatch):
    """Generating one persona alone must equal that persona's slice of a full run."""
    dir_full = tmp_path / "full"
    dir_solo = tmp_path / "solo"

    monkeypatch.setattr(audit_logger, "_DATA_DIR", dir_full)
    monkeypatch.setattr(profile_store, "_DATA_DIR", dir_full)
    seed_script.seed_all(global_seed=42)

    monkeypatch.setattr(audit_logger, "_DATA_DIR", dir_solo)
    monkeypatch.setattr(profile_store, "_DATA_DIR", dir_solo)
    seed_script.seed_persona("demo-persona-b-teamfit", global_seed=42)

    for fname in ("communication_events.jsonl", "interview_events.jsonl"):
        recs_full = [_strip_volatile(r) for r in audit_logger._read_jsonl_tail(
            dir_full / "demo-persona-b-teamfit" / fname, 1000)]
        recs_solo = [_strip_volatile(r) for r in audit_logger._read_jsonl_tail(
            dir_solo / "demo-persona-b-teamfit" / fname, 1000)]
        assert recs_full == recs_solo


# ── 2. Event schema validation (raw facts only — no interpretations) ─────────

_COMMUNICATION_FIELDS = {
    "recruiter_id", "candidate_id", "candidate_name", "job_id", "job_title",
    "email_type", "email_length", "contains_greeting", "contains_next_steps",
    "contains_schedule", "contains_feedback", "timestamp",
}
_INTERVIEW_FIELDS = {
    "recruiter_id", "candidate_id", "job_id", "job_title",
    "generated_questions", "question_count", "timestamp",
}
_EVALUATION_FIELDS = {
    "recruiter_id", "candidate_id", "job_id", "job_title",
    "strengths", "weaknesses", "recommendation", "timestamp",
}
_PIPELINE_FIELDS = {
    "recruiter_id", "candidate_id", "job_id", "job_title",
    "from_stage", "to_stage", "timestamp",
}

# Interpreted/derived fields that must NEVER appear on a raw event — these are
# explicitly reserved for footprint_engine to compute later from raw facts.
_FORBIDDEN_INTERPRETED_FIELDS = {
    "tone", "inferred_tone", "inferred_personality", "personality",
    "technical_ratio", "behavioral_ratio", "star_ratio", "type_breakdown",
    "communication_style", "style", "persona",
}


def _seed_one(rid="rec-schema"):
    audit_logger.log_communication_event(
        rid, candidate_id="cand-1", candidate_name="Demo-Aday-001",
        job_id="job-1", job_title="Backend Developer", email_type="outreach",
        email_length=350, contains_greeting=True, contains_next_steps=True,
        contains_schedule=False, contains_feedback=False, candidate_score=80.0,
    )
    audit_logger.log_interview_event(
        rid, candidate_id="cand-1", job_id="job-1", job_title="Backend Developer",
        generated_questions=["Soru 1?", "Soru 2?"], candidate_score=80.0,
    )
    audit_logger.log_evaluation_event(
        rid, candidate_id="cand-1", job_id="job-1", job_title="Backend Developer",
        strengths=["güçlü yön 1"], weaknesses=["gelişim alanı 1"],
        recommendation="proceed_to_next_round", candidate_score=80.0,
    )
    audit_logger.log_pipeline_event(
        rid, candidate_id="cand-1", candidate_name="Demo-Aday-001",
        job_id="job-1", job_title="Backend Developer",
        from_stage="applied", to_stage="screening", candidate_score=80.0,
    )


def test_event_schemas_contain_required_raw_fact_fields_and_no_interpretations(isolated_stores):
    rid = "rec-schema"
    _seed_one(rid)

    comm = audit_logger.read_communication_events(rid, n=10)[0]
    iv   = audit_logger.read_interview_events(rid, n=10)[0]
    ev   = audit_logger.read_evaluation_events(rid, n=10)[0]
    pipe = audit_logger.read_pipeline_events(rid, n=10)[0]

    assert _COMMUNICATION_FIELDS <= set(comm.keys())
    assert _INTERVIEW_FIELDS <= set(iv.keys())
    assert _EVALUATION_FIELDS <= set(ev.keys())
    assert _PIPELINE_FIELDS <= set(pipe.keys())

    for record in (comm, iv, ev, pipe):
        leaked = _FORBIDDEN_INTERPRETED_FIELDS & set(record.keys())
        assert not leaked, f"interpreted field(s) leaked into raw event: {leaked}"

    # Raw facts are exactly what was passed in — booleans, counts, literal lists.
    assert comm["email_length"] == 350
    assert comm["contains_greeting"] is True
    assert comm["contains_schedule"] is False
    assert iv["generated_questions"] == ["Soru 1?", "Soru 2?"]
    assert iv["question_count"] == 2
    assert ev["strengths"] == ["güçlü yön 1"]
    assert ev["weaknesses"] == ["gelişim alanı 1"]
    assert ev["recommendation"] == "proceed_to_next_round"
    assert pipe["from_stage"] == "applied" and pipe["to_stage"] == "screening"


# ── 3-6. Live logging hooks write through the shared audit_logger machinery ──

def test_communication_logging_writes_through_shared_jsonl_machinery(isolated_stores, tmp_path):
    rid = "rec-comm"
    audit_logger.log_communication_event(
        rid, candidate_id="c1", candidate_name="Demo-Aday-002", job_id="j1",
        job_title="QA Engineer", email_type="outreach", email_length=410,
        contains_greeting=True, contains_next_steps=True, contains_schedule=True,
        contains_feedback=False, candidate_score=72.5,
    )
    path = tmp_path / "hr_profiles" / rid / "communication_events.jsonl"
    assert path.exists()
    events = audit_logger.read_communication_events(rid, n=5)
    assert len(events) == 1
    assert events[0]["recruiter_id"] == rid
    assert events[0]["job_title"] == "QA Engineer"
    assert events[0]["email_length"] == 410
    assert events[0]["candidate_score"] == 72.5


def test_interview_logging_records_literal_question_list(isolated_stores, tmp_path):
    rid = "rec-iv"
    questions = ["Soru A?", "Soru B?", "Soru C?"]
    audit_logger.log_interview_event(
        rid, candidate_id="c1", job_id="j1", job_title="Backend Developer",
        generated_questions=questions, candidate_score=66.0,
    )
    path = tmp_path / "hr_profiles" / rid / "interview_events.jsonl"
    assert path.exists()
    events = audit_logger.read_interview_events(rid, n=5)
    assert len(events) == 1
    assert events[0]["generated_questions"] == questions
    assert events[0]["question_count"] == 3
    # Must NOT pre-compute any technical/behavioral/STAR ratio.
    for forbidden in ("technical_ratio", "behavioral_ratio", "star_ratio"):
        assert forbidden not in events[0]


def test_evaluation_logging_records_literal_strengths_weaknesses_recommendation(isolated_stores, tmp_path):
    rid = "rec-eval"
    audit_logger.log_evaluation_event(
        rid, candidate_id="c1", job_id="j1", job_title="DevOps Engineer",
        strengths=["s1", "s2"], weaknesses=["w1"],
        recommendation="recruiter_review_required", candidate_score=70.0,
    )
    path = tmp_path / "hr_profiles" / rid / "evaluation_events.jsonl"
    assert path.exists()
    events = audit_logger.read_evaluation_events(rid, n=5)
    assert len(events) == 1
    assert events[0]["strengths"] == ["s1", "s2"]
    assert events[0]["weaknesses"] == ["w1"]
    assert events[0]["recommendation"] == "recruiter_review_required"
    assert "communication_style" not in events[0]


def test_pipeline_logging_records_from_to_stage_transition(isolated_stores, tmp_path):
    rid = "rec-pipe"
    audit_logger.log_pipeline_event(
        rid, candidate_id="c1", candidate_name="Demo-Aday-003", job_id="j1",
        job_title="Mobile Developer", from_stage="screening", to_stage="ai_screening",
        candidate_score=58.0,
    )
    path = tmp_path / "hr_profiles" / rid / "pipeline_events.jsonl"
    assert path.exists()
    events = audit_logger.read_pipeline_events(rid, n=5)
    assert len(events) == 1
    assert events[0]["from_stage"] == "screening"
    assert events[0]["to_stage"] == "ai_screening"
    # This pairing is exactly what later allows time-in-stage / bottleneck calc.
    assert {"from_stage", "to_stage", "timestamp"} <= set(events[0].keys())


# ── 7. No duplicate events ────────────────────────────────────────────────────

def test_no_duplicate_events_across_event_types(isolated_stores):
    rid = "rec-dup"
    _seed_one(rid)
    _seed_one(rid)  # second distinct call — distinct timestamps, same content

    comm = audit_logger.read_communication_events(rid, n=10)
    iv   = audit_logger.read_interview_events(rid, n=10)
    ev   = audit_logger.read_evaluation_events(rid, n=10)
    pipe = audit_logger.read_pipeline_events(rid, n=10)

    # Exactly two appended records per store (append-only — no dedup logic
    # silently drops legitimate repeats, AND no accidental double-write).
    assert len(comm) == 2
    assert len(iv) == 2
    assert len(ev) == 2
    assert len(pipe) == 2

    # The two records are NOT byte-identical (each carries its own timestamp),
    # i.e. no record was physically duplicated in the file.
    assert comm[0]["timestamp"] != comm[1]["timestamp"]
    assert iv[0]["timestamp"] != iv[1]["timestamp"]
    assert ev[0]["timestamp"] != ev[1]["timestamp"]
    assert pipe[0]["timestamp"] != pipe[1]["timestamp"]


def test_seed_script_writes_exact_requested_counts_with_no_duplicates(isolated_stores):
    rid = "demo-persona-a-technical"
    seed_script.seed_persona(rid, global_seed=42)

    comm = audit_logger.read_communication_events(rid, n=1000)
    iv   = audit_logger.read_interview_events(rid, n=1000)
    ev   = audit_logger.read_evaluation_events(rid, n=1000)
    pipe = audit_logger.read_pipeline_events(rid, n=1000)
    cand = audit_logger.read_candidate_events(rid, n=1000)
    tools = audit_logger.read_tool_usage_events(rid, n=1000)

    assert len(comm) == seed_script.N_COMMUNICATION_EVENTS
    assert len(iv) == seed_script.N_INTERVIEW_EVENTS
    assert len(ev) == seed_script.N_EVALUATION_EVENTS
    assert len(pipe) == seed_script.N_PIPELINE_EVENTS
    assert len(cand) == seed_script.N_DECISION_EVENTS
    assert len(tools) == seed_script.N_TOOL_USAGE_EVENTS

    # No duplicate (recruiter_id, timestamp) pairs anywhere in a store.
    for label, events in (("comm", comm), ("iv", iv), ("ev", ev), ("pipe", pipe)):
        seen = set()
        for e in events:
            key = (e["recruiter_id"], e["timestamp"])
            assert key not in seen, f"duplicate {label} event timestamp: {key}"
            seen.add(key)


# ── 8. Recruiter-context fields (job_id / job_title / candidate_score) ───────

def test_recruiter_context_fields_present_on_every_event_type(isolated_stores):
    """Every footprint event must carry job_title (Part 8) and, where the
    schema specifies it, job_id / candidate_score — so future analysis never
    mixes role-dependent recruiter behavior across different positions."""
    rid = "rec-context"
    _seed_one(rid)

    comm = audit_logger.read_communication_events(rid, n=1)[0]
    iv   = audit_logger.read_interview_events(rid, n=1)[0]
    ev   = audit_logger.read_evaluation_events(rid, n=1)[0]
    pipe = audit_logger.read_pipeline_events(rid, n=1)[0]

    for record, label in ((comm, "communication"), (iv, "interview"),
                          (ev, "evaluation"), (pipe, "pipeline")):
        assert "job_title" in record and record["job_title"], f"{label} missing job_title"
        assert "job_id" in record, f"{label} missing job_id field"
        assert "candidate_score" in record, f"{label} missing candidate_score field"
        assert record["job_title"] == "Backend Developer"
        assert record["job_id"] == "job-1"
        assert record["candidate_score"] == 80.0


def test_seed_persona_ids_match_spec(isolated_stores):
    assert seed_script.PERSONA_IDS == [
        "demo-persona-a-technical",
        "demo-persona-b-teamfit",
        "demo-persona-c-volume",
    ]


# ── 9. Seeded data is structurally readable by footprint_engine ──────────────

def test_seeded_data_is_readable_by_footprint_engine(isolated_stores):
    rid = "demo-persona-a-technical"
    seed_script.seed_persona(rid, global_seed=42)

    summary = footprint_engine.compute_footprint_summary(rid)

    assert summary.recruiter_id == rid
    assert summary.sample_size == seed_script.N_DECISION_EVENTS
    assert summary.confidence == "high"          # 30 decisions > 20
    assert summary.metrics["total_decisions"] == seed_script.N_DECISION_EVENTS
    assert summary.metrics["accepted_count"] + summary.metrics["rejected_count"] \
        + summary.metrics["shortlisted_count"] + summary.metrics["review_count"] \
        == seed_script.N_DECISION_EVENTS
    assert summary.safe_explanation_tr

    # The new raw stores must also be readable end-to-end (no parse errors,
    # exactly the requested counts) — this is the input footprint analysis
    # (B.2.3+) will eventually consume.
    assert len(audit_logger.read_communication_events(rid, n=1000)) == seed_script.N_COMMUNICATION_EVENTS
    assert len(audit_logger.read_interview_events(rid, n=1000)) == seed_script.N_INTERVIEW_EVENTS
    assert len(audit_logger.read_evaluation_events(rid, n=1000)) == seed_script.N_EVALUATION_EVENTS
    assert len(audit_logger.read_pipeline_events(rid, n=1000)) == seed_script.N_PIPELINE_EVENTS
    assert len(audit_logger.read_tool_usage_events(rid, n=1000)) == seed_script.N_TOOL_USAGE_EVENTS

    # Tool-usage events are derived purely from the audit trail — every
    # tool_name must be a known billable action (no parallel vocabulary).
    for tool_event in audit_logger.read_tool_usage_events(rid, n=1000):
        assert tool_event["tool_name"] in TOKEN_ACTION_COSTS
        assert tool_event["token_cost"] == TOKEN_ACTION_COSTS[tool_event["tool_name"]]
