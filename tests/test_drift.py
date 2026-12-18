from __future__ import annotations

import pytest

from grounded_rag.eval.drift import compare_query_drift, compare_retrieval_drift


def results(*pairs: tuple[str, float]) -> list[dict[str, object]]:
    return [{"doc_id": doc_id, "score": score} for doc_id, score in pairs]


BASE = results(("a", 0.9), ("b", 0.8), ("c", 0.7), ("d", 0.6))


def test_identical_snapshots_show_no_drift() -> None:
    report = compare_retrieval_drift({"q": BASE}, {"q": BASE}, k=4)
    row = report.queries[0]
    assert row.overlap_at_k == 1.0
    assert row.rank_correlation == pytest.approx(1.0)
    assert row.mean_score_delta == pytest.approx(0.0)
    assert row.flags == ()
    assert report.drifted_queries == ()
    assert report.drift_rate == 0.0


def test_overlap_at_k_counts_shared_top_k() -> None:
    current = results(("a", 0.9), ("x", 0.8), ("y", 0.7), ("z", 0.6))
    row = compare_query_drift("q", BASE, current, k=4)
    assert row.shared_at_k == 1
    assert row.overlap_at_k == pytest.approx(0.25)
    assert "low_overlap" in row.flags


def test_reversed_order_flags_rank_shift_with_full_overlap() -> None:
    current = list(reversed(BASE))
    row = compare_query_drift("q", BASE, current, k=4)
    assert row.overlap_at_k == 1.0
    assert row.rank_correlation == pytest.approx(-1.0)
    assert "rank_shift" in row.flags
    assert "low_overlap" not in row.flags


def test_score_shift_uses_paired_delta() -> None:
    current = results(("a", 0.5), ("b", 0.4), ("c", 0.3), ("d", 0.2))
    row = compare_query_drift("q", BASE, current, k=4)
    assert row.paired_score_delta == pytest.approx(-0.4)
    assert row.mean_score_delta == pytest.approx(-0.4)
    assert "score_shift" in row.flags


def test_empty_inputs_report_none_means() -> None:
    report = compare_retrieval_drift({}, {})
    assert report.total_queries == 0
    assert report.mean_overlap_at_k is None
    assert report.mean_rank_correlation is None
    assert report.drift_rate is None
    assert "No queries" in report.to_markdown()
    assert report.to_dict()["queries"] == []


def test_missing_and_new_queries_are_flagged_not_dropped() -> None:
    report = compare_retrieval_drift({"old": BASE}, {"new": BASE}, k=4)
    assert report.total_queries == 2
    assert report.compared_queries == 0
    flags = {row.query: row.flags for row in report.queries}
    assert "missing_query" in flags["old"]
    assert "new_query" in flags["new"]
    assert set(report.drifted_queries) == {"old", "new"}


def test_empty_result_lists_are_flagged() -> None:
    row = compare_query_drift("q", BASE, [], k=4)
    assert row.overlap_at_k == 0.0
    assert "empty_current" in row.flags
    both_empty = compare_query_drift("q", [], [], k=4)
    assert both_empty.overlap_at_k == 1.0
    assert "empty_baseline" in both_empty.flags
    assert "empty_current" in both_empty.flags


def test_bare_ids_and_pairs_parse_without_scores() -> None:
    row = compare_query_drift("q", ["a", "b", "c"], [("a", 0.9), ("b", 0.8), ("c", 0.7)], k=3)
    assert row.overlap_at_k == 1.0
    assert row.baseline_mean_score is None
    assert row.mean_score_delta is None
    assert "score_shift" not in row.flags


def test_duplicate_docs_keep_first_rank() -> None:
    row = compare_query_drift("q", ["a", "a", "b"], ["a", "b"], k=2)
    assert row.baseline_count == 2
    assert row.overlap_at_k == 1.0


def test_aggregate_means_and_worst_first_order() -> None:
    baseline = {"stable": BASE, "moved": BASE}
    current = {"stable": BASE, "moved": results(("x", 0.9), ("y", 0.8))}
    report = compare_retrieval_drift(baseline, current, k=4)
    assert report.queries[0].query == "moved"
    assert report.mean_overlap_at_k == pytest.approx(0.5)
    assert report.drifted_queries == ("moved",)
    assert dict(report.flag_counts)["low_overlap"] == 1
    markdown = report.to_markdown()
    assert "Retrieval drift" in markdown
    assert "| moved |" in markdown


def test_invalid_arguments_raise() -> None:
    with pytest.raises(ValueError):
        compare_retrieval_drift({}, {}, k=0)
    with pytest.raises(ValueError):
        compare_retrieval_drift({}, {}, overlap_threshold=2.0)
    with pytest.raises(ValueError):
        compare_query_drift("q", [{"score": 0.5}], [], k=1)


def test_thresholds_are_configurable() -> None:
    current = results(("a", 0.9), ("b", 0.8), ("x", 0.7), ("y", 0.6))
    strict = compare_query_drift("q", BASE, current, k=4, overlap_threshold=0.75)
    relaxed = compare_query_drift("q", BASE, current, k=4, overlap_threshold=0.5)
    assert "low_overlap" in strict.flags
    assert "low_overlap" not in relaxed.flags
