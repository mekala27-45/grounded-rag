from __future__ import annotations

import pytest

from grounded_rag.eval.answer_length import answer_length_report

ANSWERS = [
    {"id": "supported", "words": 240, "citations": 4},
    {"id": "thin", "words": 600, "citations": 2},
    {"id": "bare", "words": 400, "citations": 0},
    {"id": "short", "words": 40, "citations": 0},
]


def test_thin_support_named() -> None:
    report = answer_length_report(ANSWERS)
    assert report.answers == 4
    assert report.thin_support == ("bare", "thin")
    assert report.uncited_long == ("bare",)


def test_median_words() -> None:
    assert answer_length_report(ANSWERS).median_words == pytest.approx(320.0)


def test_text_and_citation_list() -> None:
    report = answer_length_report([{"id": "x", "text": "one two three", "citations": ["a"]}])
    assert report.median_words == 3.0
    assert report.thin_support == ()


def test_empty_set() -> None:
    report = answer_length_report([])
    assert report.answers == 0
    assert report.thin_share is None


def test_bad_ratio_rejected() -> None:
    with pytest.raises(ValueError, match="positive"):
        answer_length_report([], max_words_per_citation=0)


def test_missing_words_rejected() -> None:
    with pytest.raises(ValueError, match="word"):
        answer_length_report([{"id": "x", "citations": 1}])
