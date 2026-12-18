from __future__ import annotations

import pytest

from grounded_rag.eval.query_difficulty import query_difficulty_report

RESULTS = {
    "easy": [{"doc_id": "a", "score": 0.95}, {"doc_id": "b", "score": 0.6}],
    "weak": [{"doc_id": "a", "score": 0.2}, {"doc_id": "b", "score": 0.1}],
    "tied": [{"doc_id": "a", "score": 0.80}, {"doc_id": "b", "score": 0.79}],
    "empty": [],
}


def test_hard_queries_flagged_with_reasons():
    report = query_difficulty_report(RESULTS)
    by_query = {q.query: q for q in report.queries}
    assert by_query["easy"].flags == ()
    assert "low_top_score" in by_query["weak"].flags
    assert "thin_margin" in by_query["tied"].flags
    assert by_query["empty"].flags == ("no_results",)
    assert set(report.hard_queries) == {"weak", "tied", "empty"}


def test_hardest_first_order():
    report = query_difficulty_report(RESULTS)
    assert report.queries[0].query == "empty"
    assert report.queries[-1].query == "easy"


def test_mean_top_score():
    report = query_difficulty_report(RESULTS)
    assert report.mean_top_score == pytest.approx((0.95 + 0.2 + 0.8) / 3)


def test_pair_results_accepted():
    report = query_difficulty_report({"q": [("a", 0.9), ("b", 0.5)]})
    assert report.queries[0].top_score == 0.9
    assert report.queries[0].margin == pytest.approx(0.4)


def test_empty_batch():
    report = query_difficulty_report({})
    assert report.mean_top_score is None
    assert report.hard_queries == ()


def test_markdown_names_hard_queries():
    assert "weak" in query_difficulty_report(RESULTS).to_markdown()
