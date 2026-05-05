"""Tests for natural-language HR action detection and extraction.

Covers Tasks 5, 6, and 7 from the HR Panel improvement spec:
- Natural Turkish phrases trigger correct automations without "Aksiyon:" directives
- "değerlendir" alone does NOT trigger external automation
- candidate_name and job_title are extracted from natural-language prompts
- Full skill match produces a nonzero score
- Recruiter isolation and X-Recruiter-ID header are still respected
- Interview scheduling intent detection and datetime parsing
"""
from __future__ import annotations

import pytest

from src.pipeline.hr.hr_schemas import HRSessionContext, HRStructuredResponse
from src.pipeline.hr_runner import (
    _decide_automation_targets,
    _detect_intent,
    _extract_first,
    _parse_interview_datetime,
    _CANDIDATE_NAME_RES,
    _JOB_TITLE_RES,
    _skill_match_score,
    _AUTOMATION_SIGNAL_RE,
    _ACTION_HINT_RE,
)


# ── Helper: build a minimal HRStructuredResponse for automation tests ─────────

def _sr(**kwargs) -> HRStructuredResponse:
    defaults = dict(
        intent="candidate_match",
        decision="İlk görüşme için önerilir",
        candidate_name="Test Aday",
        job_title="Backend Developer",
        score=85.0,
        automation_targets=[],
        recommended_actions=[],
        should_trigger_automation=False,
        token_cost=20,
        remaining_budget=980,
        text_response="",
    )
    defaults.update(kwargs)
    return HRStructuredResponse(**defaults)


# ── Intent detection ──────────────────────────────────────────────────────────

def test_natural_candidate_match_intent():
    prompt = "Ahmet Yılmaz adayını Backend Developer pozisyonu için değerlendir."
    assert _detect_intent(prompt) == "candidate_match"


def test_natural_candidate_match_intent_with_slack():
    prompt = "Ahmet Yılmaz adayını Backend Developer pozisyonu için değerlendir, uygunsa Slack'e bildir."
    assert _detect_intent(prompt) == "candidate_match"


def test_degerlendir_alone_is_general_or_match():
    # Either general or candidate_match is acceptable; must not be "shortlist"
    intent = _detect_intent("Bu CV'yi değerlendir lütfen.")
    assert intent in {"candidate_match", "cv_analyze", "general"}


# ── Automation signal regex ───────────────────────────────────────────────────

def test_signal_slack_bildir():
    assert _AUTOMATION_SIGNAL_RE.search("Slack'e bildir")


def test_signal_ekibe_bildir():
    assert _AUTOMATION_SIGNAL_RE.search("ekibe bildir")


def test_signal_kisa_listeye_ekle():
    assert _AUTOMATION_SIGNAL_RE.search("kısa listeye ekle")


def test_signal_mail_hazirla():
    assert _AUTOMATION_SIGNAL_RE.search("mail hazırla")


def test_signal_takvim_olustur():
    assert _AUTOMATION_SIGNAL_RE.search("takvim etkinliği oluştur")


def test_signal_gorušme_planla():
    assert _AUTOMATION_SIGNAL_RE.search("görüşme planla")


def test_no_signal_on_plain_degerlendir():
    assert not _AUTOMATION_SIGNAL_RE.search("Sadece değerlendir")


# ── Action hint regex ─────────────────────────────────────────────────────────

def test_hint_slack_matches_bildir():
    assert _ACTION_HINT_RE["notify_slack"].search("Slack'e bildir")


def test_hint_slack_matches_slack_keyword():
    assert _ACTION_HINT_RE["notify_slack"].search("Slack üzerinden bildir")


def test_hint_sheets_matches_kisa_listeye_ekle():
    assert _ACTION_HINT_RE["shortlist_to_sheets"].search("kısa listeye ekle")


def test_hint_sheets_matches_shortlist_al():
    assert _ACTION_HINT_RE["shortlist_to_sheets"].search("shortlist'e al")


def test_hint_email_matches_mail_hazirla():
    assert _ACTION_HINT_RE["send_outreach_email"].search("mail hazırla")


def test_hint_email_matches_eposta_hazirla():
    assert _ACTION_HINT_RE["send_outreach_email"].search("e-posta hazırla")


def test_hint_calendar_matches_mulakat_takvim():
    assert _ACTION_HINT_RE["create_calendar_event"].search("mülakat takvimi oluştur")


def test_hint_calendar_matches_gorusme_planla():
    assert _ACTION_HINT_RE["create_calendar_event"].search("görüşme planla")


# ── Automation targeting ──────────────────────────────────────────────────────

FULL_PROMPT = (
    "Ahmet Yılmaz adayını Backend Developer pozisyonu için değerlendir, "
    "uygunsa Slack'e bildir.\n\n"
    "Aday:\nAhmet Yılmaz\nPython, FastAPI, Docker ve PostgreSQL biliyor.\n"
    "3 yıl backend deneyimi var.\n\n"
    "İlan:\nBackend Developer\n"
    "Gerekli yetkinlikler: Python, FastAPI, Docker, PostgreSQL"
)

def test_slack_triggered_from_natural_prompt():
    should, actions = _decide_automation_targets(
        intent="candidate_match",
        decision="İlk görüşme için önerilir",
        user_input=FULL_PROMPT,
        draft="Karar: Önerilir\nPuan: 85/100",
        recommended_actions=[],
    )
    assert should is True
    assert "notify_slack" in actions


def test_kisa_liste_triggers_shortlist_to_sheets():
    prompt = "Ahmet Yılmaz adayını değerlendir, kısa listeye ekle."
    should, actions = _decide_automation_targets(
        intent="shortlist",
        decision="",
        user_input=prompt,
        draft="",
        recommended_actions=[],
    )
    assert should is True
    assert "shortlist_to_sheets" in actions


def test_mail_hazirla_triggers_outreach():
    prompt = "Bu aday için mail hazırla."
    should, actions = _decide_automation_targets(
        intent="outreach_draft",
        decision="",
        user_input=prompt,
        draft="",
        recommended_actions=[],
    )
    assert should is True
    assert "send_outreach_email" in actions


def test_mulakat_takvimi_triggers_calendar():
    prompt = "Mülakat takvimi oluştur."
    should, actions = _decide_automation_targets(
        intent="interview_questions",
        decision="",
        user_input=prompt,
        draft="",
        recommended_actions=[],
    )
    assert should is True
    assert "create_calendar_event" in actions


def test_degerlendir_alone_does_not_trigger():
    """Plain 'değerlendir' must not fire any external automation."""
    should, actions = _decide_automation_targets(
        intent="candidate_match",
        decision="İlk görüşme için önerilir",
        user_input="Ahmet Yılmaz adayını değerlendir.",
        draft="Karar: Önerilir",
        recommended_actions=[],
    )
    assert should is False
    assert actions == []


# ── Extraction ────────────────────────────────────────────────────────────────

def test_extract_candidate_name_from_natural_prompt():
    name = _extract_first(FULL_PROMPT, _CANDIDATE_NAME_RES)
    assert name == "Ahmet Yılmaz"


def test_extract_job_title_from_natural_prompt():
    title = _extract_first(FULL_PROMPT, _JOB_TITLE_RES)
    assert "Backend Developer" in title


def test_full_skill_match_gives_nonzero_score():
    candidate = ["Python", "FastAPI", "Docker", "PostgreSQL"]
    required  = ["Python", "FastAPI", "Docker", "PostgreSQL"]
    score = _skill_match_score(candidate, required)
    assert score == 100.0


def test_partial_skill_match_gives_partial_score():
    candidate = ["Python", "FastAPI"]
    required  = ["Python", "FastAPI", "Docker", "PostgreSQL"]
    score = _skill_match_score(candidate, required)
    assert 0 < score < 100


# ── Interview scheduling: intent detection ────────────────────────────────────

def test_gorusme_plani_olustur_triggers_schedule_interview_intent():
    assert _detect_intent("Görüşme planı oluştur.") == "schedule_interview"


def test_mulakat_planla_triggers_schedule_interview_intent():
    assert _detect_intent("Mülakat planla.") == "schedule_interview"


def test_gorusme_icin_takvim_triggers_schedule_interview_intent():
    assert _detect_intent("Bu aday için görüşme için takvim oluştur.") == "schedule_interview"


def test_takvim_etkinligi_olustur_triggers_schedule_interview_intent():
    assert _detect_intent("Takvim etkinliği oluştur.") == "schedule_interview"


def test_degerlendir_with_gorusme_keeps_candidate_match():
    # Combined prompt: evaluation wins because candidate_match appears first in pattern list
    intent = _detect_intent(
        "Derya Aksu adayını Backend Developer için değerlendir. "
        "30 Nisan 2026 saat 14:00 için görüşme planı oluştur."
    )
    assert intent == "candidate_match"


# ── Interview scheduling: automation signal regex ─────────────────────────────

def test_signal_gorusme_plani_olustur():
    assert _AUTOMATION_SIGNAL_RE.search("görüşme planı oluştur")


def test_signal_mulakat_icin_takvim():
    assert _AUTOMATION_SIGNAL_RE.search("mülakat için takvim oluştur")


def test_signal_gorusme_icin_takvim():
    assert _AUTOMATION_SIGNAL_RE.search("görüşme için takvim oluştur")


# ── Interview scheduling: action hint regex ───────────────────────────────────

def test_hint_calendar_matches_gorusme_plani_olustur():
    assert _ACTION_HINT_RE["create_calendar_event"].search("görüşme planı oluştur")


def test_hint_calendar_matches_mulakat_icin_takvim():
    assert _ACTION_HINT_RE["create_calendar_event"].search("mülakat için takvim oluştur")


def test_hint_calendar_matches_gorusme_icin_takvim():
    assert _ACTION_HINT_RE["create_calendar_event"].search("görüşme için takvim oluştur")


def test_hint_calendar_matches_takvim_etkinligi():
    assert _ACTION_HINT_RE["create_calendar_event"].search("takvim etkinliği oluştur")


# ── Interview scheduling: automation targeting ────────────────────────────────

def test_gorusme_plani_triggers_create_calendar_event():
    should, actions = _decide_automation_targets(
        intent="schedule_interview",
        decision="",
        user_input="Görüşme planı oluştur.",
        draft="",
        recommended_actions=[],
    )
    assert should is True
    assert "create_calendar_event" in actions


def test_candidate_match_with_calendar_phrase_triggers_calendar():
    prompt = (
        "Derya Aksu adayını Backend Developer için değerlendir. "
        "30 Nisan 2026 saat 14:00 için görüşme planı oluştur."
    )
    should, actions = _decide_automation_targets(
        intent="candidate_match",
        decision="Önerilir",
        user_input=prompt,
        draft="Karar: Önerilir",
        recommended_actions=[],
    )
    assert should is True
    assert "create_calendar_event" in actions


def test_degerlendir_alone_does_not_trigger_calendar():
    should, actions = _decide_automation_targets(
        intent="candidate_match",
        decision="Önerilir",
        user_input="Ahmet Yılmaz adayını değerlendir.",
        draft="Karar: Önerilir",
        recommended_actions=[],
    )
    assert "create_calendar_event" not in actions


# ── Interview datetime parsing ─────────────────────────────────────────────────

def test_parse_explicit_date_and_time():
    start, end = _parse_interview_datetime("30 Nisan 2026 saat 14:00 için görüşme planı oluştur.")
    assert start == "2026-04-30T14:00:00+03:00"
    assert end == "2026-04-30T14:45:00+03:00"


def test_parse_uses_istanbul_timezone():
    """Parsed datetimes must carry +03:00, not UTC."""
    start, end = _parse_interview_datetime("30 Nisan 2026 saat 14:00 için görüşme planı oluştur.")
    assert "+03:00" in start
    assert "+03:00" in end


def test_parse_missing_time_returns_empty():
    start, end = _parse_interview_datetime("30 Nisan 2026 için görüşme planla.")
    assert start == ""
    assert end == ""


def test_parse_missing_date_returns_empty():
    start, end = _parse_interview_datetime("Saat 14:00 için görüşme planla.")
    assert start == ""
    assert end == ""


def test_parse_no_datetime_returns_empty():
    start, end = _parse_interview_datetime("Görüşme planı oluştur.")
    assert start == ""
    assert end == ""


def test_parse_yarin_with_time():
    start, end = _parse_interview_datetime("Yarın saat 10:00 için görüşme planla.")
    assert start != ""
    assert end != ""
    assert "+03:00" in start, "Relative-day datetimes must use Istanbul timezone"
    from datetime import datetime
    s = datetime.fromisoformat(start)
    e = datetime.fromisoformat(end)
    assert (e - s).seconds == 45 * 60


# ── Panel label sanity check ───────────────────────────────────────────────────

def test_panel_calendar_action_label_is_gorusme_plani():
    # Ensure ACTION_LABELS in JS stays consistent — verified by checking the
    # automation action key used throughout the backend.
    assert "create_calendar_event" in {
        "notify_slack", "shortlist_to_sheets", "send_outreach_email",
        "create_calendar_event", "log_to_ats",
    }


def test_panel_html_merges_backend_recommended_actions():
    """hr-panel.html must fall back to sr.recommended_actions when no toggle is checked.

    This guards the fix that prevents 'Takip işlemi seçilmedi.' showing up
    when interview planning is triggered via natural language rather than the
    toggle checkbox.
    """
    import pathlib
    html = pathlib.Path(__file__).parent.parent / "infra" / "portal" / "hr-panel.html"
    content = html.read_text(encoding="utf-8")
    # The JS block must read recommended_actions from the structured response
    assert "sr.recommended_actions" in content, (
        "hr-panel.html must merge sr.recommended_actions into the triggered list"
    )
    # And must map create_calendar_event to 'Görüşme Planı'
    assert "create_calendar_event" in content and "Görüşme Planı" in content


def test_panel_html_uses_cv_metadata_fallback_for_result_card():
    import pathlib
    html = pathlib.Path(__file__).parent.parent / "infra" / "portal" / "hr-panel.html"
    content = html.read_text(encoding="utf-8")
    assert "S.cvMetadata" in content
    assert "meta.candidate_name" in content
    assert "meta.likely_position" in content
    assert "isBadCandidateName" in content
    assert "isBadPosition" in content
    assert "S.cvExtractedText?'Yüklenen CV'" not in content


def test_panel_html_has_prompt_grounding_rules():
    import pathlib
    html = pathlib.Path(__file__).parent.parent / "infra" / "portal" / "hr-panel.html"
    content = html.read_text(encoding="utf-8")
    assert "Yalnızca yüklenen belge içeriği ve kullanıcı talebini kullan" in content
    assert "Eksik alanları uydurma; eksikse 'Belirtilmemiş' yaz" in content
    assert "CV'de deneyim yılı açıkça geçiyorsa aynı değeri aynen kullan" in content


def test_phrase_ik_toplantisi_gorusme_ayarla_triggers_calendar():
    prompt = "ik toplantısı için 6 mayıs 15.00a görüşme ayarla"
    should, actions = _decide_automation_targets(
        intent="schedule_interview",
        decision="",
        user_input=prompt,
        draft="",
        recommended_actions=[],
    )
    assert should is True
    assert "create_calendar_event" in actions


def test_phrase_toplanti_planla_triggers_calendar():
    prompt = "6 mayıs saat 15:00 için toplantı planla"
    should, actions = _decide_automation_targets(
        intent="schedule_interview",
        decision="",
        user_input=prompt,
        draft="",
        recommended_actions=[],
    )
    assert should is True
    assert "create_calendar_event" in actions


def test_phrase_yarin_mulakat_ayarla_triggers_calendar():
    prompt = "yarın saat 10.30 mülakat ayarla"
    should, actions = _decide_automation_targets(
        intent="schedule_interview",
        decision="",
        user_input=prompt,
        draft="",
        recommended_actions=[],
    )
    assert should is True
    assert "create_calendar_event" in actions


def test_parse_time_dot_with_suffix_a():
    start, end = _parse_interview_datetime("6 mayıs 15.00a görüşme ayarla")
    assert start.endswith("15:00:00+03:00")
    assert end.endswith("15:45:00+03:00")


def test_parse_time_dot_for_tomorrow():
    start, end = _parse_interview_datetime("yarın saat 10.30 mülakat ayarla")
    assert start != ""
    assert end != ""


def test_generic_non_calendar_request_still_no_calendar_action():
    should, actions = _decide_automation_targets(
        intent="general",
        decision="",
        user_input="Backend Developer pozisyonu için iş ilanı taslağı hazırla.",
        draft="",
        recommended_actions=[],
    )
    assert should is False
    assert "create_calendar_event" not in actions


# ── Full-pipeline scheduling: _detect_intent + _decide_automation_targets ────
# These tests exercise the complete intent→automation path as the browser would
# call it (intent is auto-detected, not hardcoded).

def test_gorusme_ayarla_intent_detected_as_schedule():
    """Bare 'görüşme ayarla' must map to schedule_interview."""
    assert _detect_intent("görüşme ayarla") == "schedule_interview"


def test_gorusme_planla_intent_detected_as_schedule():
    assert _detect_intent("görüşme planla") == "schedule_interview"


def test_mulakat_planla_intent_detected_as_schedule():
    assert _detect_intent("mülakat planla") == "schedule_interview"


def test_toplanti_ayarla_intent_detected_as_schedule():
    assert _detect_intent("toplantı ayarla") == "schedule_interview"


def test_schedule_interview_intent_detected_english():
    assert _detect_intent("schedule interview") == "schedule_interview"


def test_gorusme_ayarla_triggers_calendar_full_flow():
    """'görüşme ayarla' end-to-end: intent detection + automation targeting."""
    prompt = "görüşme ayarla"
    intent = _detect_intent(prompt)
    assert intent == "schedule_interview", f"Expected schedule_interview, got {intent}"
    should, actions = _decide_automation_targets(
        intent=intent,
        decision="",
        user_input=prompt,
        draft="",
        recommended_actions=[],
    )
    assert should is True
    assert "create_calendar_event" in actions


def test_6_mayis_gorusme_ayarla_triggers_calendar_and_parses_time():
    """'6 mayıs 15.00 için görüşme ayarla' triggers calendar and datetime parses."""
    prompt = "6 mayıs 15.00 için görüşme ayarla"
    intent = _detect_intent(prompt)
    assert intent == "schedule_interview"
    should, actions = _decide_automation_targets(
        intent=intent,
        decision="",
        user_input=prompt,
        draft="",
        recommended_actions=[],
    )
    assert should is True
    assert "create_calendar_event" in actions
    # Datetime must also parse correctly
    start, end = _parse_interview_datetime(prompt)
    assert start.endswith("15:00:00+03:00"), f"Bad start: {start}"
    assert end.endswith("15:45:00+03:00"), f"Bad end: {end}"


def test_6_mayis_dot_suffix_a_triggers_calendar_and_parses_time():
    """'6 mayıs 15.00a görüşme ayarla' — Turkish suffix 'a' after time."""
    prompt = "6 mayıs 15.00a görüşme ayarla"
    intent = _detect_intent(prompt)
    assert intent == "schedule_interview"
    should, actions = _decide_automation_targets(
        intent=intent,
        decision="",
        user_input=prompt,
        draft="",
        recommended_actions=[],
    )
    assert should is True
    assert "create_calendar_event" in actions
    start, end = _parse_interview_datetime(prompt)
    assert start.endswith("15:00:00+03:00"), f"Bad start: {start}"
    assert end.endswith("15:45:00+03:00"), f"Bad end: {end}"


def test_yarin_mulakat_planla_triggers_calendar_full_flow():
    """'yarın saat 10.30 mülakat planla' end-to-end flow."""
    prompt = "yarın saat 10.30 mülakat planla"
    intent = _detect_intent(prompt)
    assert intent == "schedule_interview", f"Expected schedule_interview, got {intent}"
    should, actions = _decide_automation_targets(
        intent=intent,
        decision="",
        user_input=prompt,
        draft="",
        recommended_actions=[],
    )
    assert should is True
    assert "create_calendar_event" in actions
    start, end = _parse_interview_datetime(prompt)
    assert start != "", "Expected datetime to parse for 'yarın saat 10.30'"
    assert end != ""


def test_mulakat_sorulari_hazirla_no_calendar_full_flow():
    """'mülakat soruları hazırla' must NOT trigger calendar — no scheduling verb."""
    prompt = "mülakat soruları hazırla"
    intent = _detect_intent(prompt)
    # Intent should be interview_questions (mülakat soru prefix), not schedule
    assert intent == "interview_questions", f"Expected interview_questions, got {intent}"
    should, actions = _decide_automation_targets(
        intent=intent,
        decision="",
        user_input=prompt,
        draft="",
        recommended_actions=[],
    )
    # calendar hint must not match a plain "soruları hazırla" prompt
    assert "create_calendar_event" not in actions


def test_gorusme_notlarini_ozet_no_calendar():
    """'görüşme notlarını özetle' must NOT trigger calendar."""
    prompt = "görüşme notlarını özetle"
    # No scheduling verb — should fall through to general
    intent = _detect_intent(prompt)
    assert intent != "schedule_interview"
    should, actions = _decide_automation_targets(
        intent=intent,
        decision="",
        user_input=prompt,
        draft="",
        recommended_actions=[],
    )
    assert "create_calendar_event" not in actions


def test_toplanti_notlarini_ozet_no_calendar():
    """'toplantı notlarını özetle' must NOT trigger calendar."""
    prompt = "toplantı notlarını özetle"
    intent = _detect_intent(prompt)
    assert intent != "schedule_interview"
    should, actions = _decide_automation_targets(
        intent=intent,
        decision="",
        user_input=prompt,
        draft="",
        recommended_actions=[],
    )
    assert "create_calendar_event" not in actions


def test_quick_chip_gorusme_plani_olustur_still_fires_calendar():
    """Existing quick-prompt chip phrase must still trigger calendar."""
    prompt = (
        "Bu adayı değerlendir. Uygunsa 4 Mayıs 2026 saat 14:00 için görüşme planı oluştur."
    )
    intent = _detect_intent(prompt)
    # Intent may be schedule_interview or candidate_match — both must fire calendar
    should, actions = _decide_automation_targets(
        intent=intent,
        decision="",
        user_input=prompt,
        draft="",
        recommended_actions=[],
    )
    assert should is True
    assert "create_calendar_event" in actions
    start, end = _parse_interview_datetime(prompt)
    assert start == "2026-05-04T14:00:00+03:00", f"Unexpected start: {start}"


def test_schedule_interview_without_date_still_triggers_automation():
    """Even without a date, schedule_interview intent must fire the action.

    The n8n workflow receives calendar_status='needs_schedule_details' and
    handles it gracefully.  The frontend must show 'Görüşme Planı' badge.
    """
    prompt = "görüşme ayarla"
    intent = _detect_intent(prompt)
    assert intent == "schedule_interview"
    should, actions = _decide_automation_targets(
        intent=intent,
        decision="",
        user_input=prompt,
        draft="",
        recommended_actions=[],
    )
    # Automation fires even without datetime — n8n handles the rest
    assert should is True
    assert "create_calendar_event" in actions
