"""tests/pipeline/hr/test_interview_package_generator.py — Interview Question
Package category folding (Phase 6).

Covers _parse_sections(): folds the 5 canonical markdown sections produced by
the existing, isolated CV-interview prompt/gate
(HRAgent.build_cv_interview_prompt + hr_runner._gate_pass_interview) into the
4 recruiter-facing categories (technical / behavioral / star / follow_up).
Pure parsing test — no LLM calls, no scoring/ranking involved.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline.hr.interview_package_generator import _parse_sections, _CATEGORY_KEYS


SAMPLE_MARKDOWN = """\
# Teknik Sorular

1. Python'da GIL nedir ve performansa etkisi nasıldır?
2. FastAPI ile asenkron endpoint yazarken nelere dikkat edersiniz?

# Proje ve Deneyim Soruları

1. En karmaşık projenizi anlatın.
2. Teknik borç birikimini nasıl yönettiniz?

# Problem Çözme Soruları

1. Üretimde beklenmedik bir hata ile karşılaştığınızda ne yaparsınız?

# Davranışsal Sorular

1. Sıkı bir teslim tarihi altında çalıştığınız bir durumu STAR formatında anlatın.

# Takip Soruları

1. Bu rol kariyer hedeflerinizle nasıl örtüşüyor?
"""


def test_parse_sections_folds_into_four_categories():
    categories = _parse_sections(SAMPLE_MARKDOWN)

    assert set(categories.keys()) == set(_CATEGORY_KEYS)

    # Teknik Sorular + Proje ve Deneyim Soruları -> technical_questions
    assert len(categories["technical_questions"]) == 4
    assert "GIL" in categories["technical_questions"][0]

    # Problem Çözme Soruları -> behavioral_questions
    assert len(categories["behavioral_questions"]) == 1
    assert "üretimde" in categories["behavioral_questions"][0].lower()

    # Davranışsal Sorular -> star_questions
    assert len(categories["star_questions"]) == 1
    assert "STAR" in categories["star_questions"][0]

    # Takip Soruları -> follow_up_questions
    assert len(categories["follow_up_questions"]) == 1
    assert "kariyer" in categories["follow_up_questions"][0].lower()


def test_parse_sections_handles_empty_input():
    categories = _parse_sections("")
    assert all(categories[k] == [] for k in _CATEGORY_KEYS)


def test_parse_sections_ignores_unknown_headings():
    md = "# Bilinmeyen Bölüm\n\n1. Bu satır hiçbir kategoriye düşmemeli.\n"
    categories = _parse_sections(md)
    assert all(categories[k] == [] for k in _CATEGORY_KEYS)
