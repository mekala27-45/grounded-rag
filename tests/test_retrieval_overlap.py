from __future__ import annotations

import pytest

from grounded_rag.eval.retrieval_overlap import retrieval_overlap_report

ROWS = [
    {"query": "stable", "before": ["a", "b"], "after": ["a", "b"]},
    {"query": "shifted", "before": ["a", "b"], "after": ["b", "c"]},
    {"query": "turned", "before": ["a"], "after": ["z"]},
]


def test_overlap_measures() -> None:
    report = retrieval_overlap_report(ROWS)
    assert report.queries == 3
    assert report.identical == 1
    assert report.turned_over == ("shifted", "turned")
    assert report.overlaps["shifted"] == pytest.approx(1 / 3)


def test_mean_overlap() -> None:
    report = retrieval_overlap_report(ROWS)
    assert report.mean_overlap == pytest.approx((1 + 1 / 3) / 3)


def test_empty_both_sides_identical() -> None:
    report = retrieval_overlap_report([{"query": "q", "before": [], "after": []}])
    assert report.overlaps["q"] == 1.0
    assert report.identical == 1


def test_no_queries() -> None:
    report = retrieval_overlap_report([])
    assert report.queries == 0
    assert report.mean_overlap is None


def test_bad_threshold_rejected() -> None:
    with pytest.raises(ValueError, match="turnover"):
        retrieval_overlap_report([], turnover_below=2.0)
