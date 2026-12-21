from __future__ import annotations

import pytest

from grounded_rag.eval.query_length import query_length_report

OUTCOMES = (
    [{"query_words": 2, "refused": True, "citations": 0}] * 3
    + [{"query_words": 2, "refused": False, "citations": 2}]
    + [{"query_words": 12, "refused": False, "citations": 4}] * 4
)


def test_bucket_outcomes() -> None:
    report = query_length_report(OUTCOMES)
    assert report.questions == 8
    short = report.buckets[0]
    assert short.label == "1-3"
    assert short.refusal_rate == pytest.approx(0.75)
    assert report.worst_bucket == "1-3"


def test_citations_per_answer() -> None:
    report = query_length_report(OUTCOMES)
    mid = next(item for item in report.buckets if item.label == "9-16")
    assert mid.citations_per_answer == pytest.approx(4.0)


def test_query_text_counted() -> None:
    report = query_length_report([{"query": "what is this thing"}])
    bucket = next(item for item in report.buckets if item.label == "4-8")
    assert bucket.questions == 1


def test_no_questions() -> None:
    report = query_length_report([])
    assert report.questions == 0
    assert report.worst_bucket is None


def test_bad_outcome_rejected() -> None:
    with pytest.raises(ValueError, match="word"):
        query_length_report([{"refused": False}])
