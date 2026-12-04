from __future__ import annotations

import pytest

from grounded_rag.eval.comparison import compare_runs, oracle_run, paired_bootstrap
from grounded_rag.eval.ir_metrics import per_query_scores
from grounded_rag.scripts_entry import build_ablation_report

QRELS = {
    "q1": {"a": 1},
    "q2": {"b": 1},
    "q3": {"c": 1},
    "q4": {"d": 1},
}


def test_per_query_scores_aligns_with_qrels() -> None:
    run = {"q1": ["a", "x"], "q2": ["x", "b"], "extra": ["a"]}
    scores = per_query_scores(run, QRELS, k=2, metric="recall")
    # Judged queries missing from the run score zero, never vanish.
    assert scores == {"q1": 1.0, "q2": 1.0, "q3": 0.0, "q4": 0.0}


def test_per_query_scores_rejects_unknown_metric() -> None:
    with pytest.raises(ValueError, match="Unknown metric"):
        per_query_scores({"q1": ["a"]}, QRELS, k=1, metric="bleu")


def test_oracle_ranks_by_grade_then_doc_id() -> None:
    qrels = {"q1": {"b": 1, "a": 2, "c": 2, "z": 0}}
    assert oracle_run(qrels, k=2) == {"q1": ["a", "c"]}
    assert oracle_run(qrels, k=10) == {"q1": ["a", "c", "b"]}


def test_bootstrap_identical_runs_have_zero_difference() -> None:
    scores = {"q1": 0.5, "q2": 1.0, "q3": 0.0, "q4": 0.25}
    result = paired_bootstrap(
        scores, dict(scores), metric="nDCG@10", baseline="dense", candidate="hybrid"
    )
    assert result.mean_difference == 0.0
    assert result.ci_low == 0.0
    assert result.ci_high == 0.0
    assert result.p_value == 1.0
    assert (result.wins, result.ties, result.losses) == (0, 4, 0)


def test_bootstrap_uniform_lift_excludes_zero() -> None:
    baseline = {f"q{i}": 0.4 for i in range(20)}
    candidate = {f"q{i}": 0.6 for i in range(20)}
    result = paired_bootstrap(
        baseline, candidate, metric="nDCG@10", baseline="dense", candidate="hybrid"
    )
    assert result.mean_difference == pytest.approx(0.2)
    assert result.ci_low > 0.0
    assert result.p_value < 0.01
    assert result.wins == 20


def test_bootstrap_is_seeded_and_reproducible() -> None:
    baseline = {"q1": 0.1, "q2": 0.9, "q3": 0.3, "q4": 0.0, "q5": 0.7}
    candidate = {"q1": 0.4, "q2": 0.8, "q3": 0.3, "q4": 0.2, "q5": 0.9}
    first = paired_bootstrap(
        baseline, candidate, metric="nDCG@10", baseline="bm25", candidate="hybrid", seed=7
    )
    second = paired_bootstrap(
        baseline, candidate, metric="nDCG@10", baseline="bm25", candidate="hybrid", seed=7
    )
    assert first == second
    assert (first.wins, first.ties, first.losses) == (3, 1, 1)


def test_bootstrap_uses_only_shared_queries() -> None:
    baseline = {"q1": 0.0, "q2": 0.0, "only_baseline": 1.0}
    candidate = {"q1": 1.0, "q2": 1.0, "only_candidate": 0.0}
    result = paired_bootstrap(
        baseline, candidate, metric="nDCG@10", baseline="dense", candidate="hybrid"
    )
    assert result.queries == 2
    assert result.mean_difference == 1.0


def test_bootstrap_validates_inputs() -> None:
    scores = {"q1": 0.5, "q2": 0.5}
    with pytest.raises(ValueError, match="at least 100"):
        paired_bootstrap(scores, scores, metric="m", baseline="a", candidate="b", iterations=10)
    with pytest.raises(ValueError, match="confidence"):
        paired_bootstrap(scores, scores, metric="m", baseline="a", candidate="b", confidence=1.0)
    with pytest.raises(ValueError, match="at least two"):
        paired_bootstrap({"q1": 0.5}, {"q1": 0.5}, metric="m", baseline="a", candidate="b")


def test_compare_runs_scores_both_sides() -> None:
    baseline = {"q1": ["x", "a"], "q2": ["x", "b"], "q3": ["x", "c"], "q4": ["x", "d"]}
    candidate = {"q1": ["a"], "q2": ["b"], "q3": ["c"], "q4": ["d"]}
    result = compare_runs(baseline, candidate, QRELS, k=2, baseline="dense", candidate="hybrid")
    assert result.metric == "nDCG@2"
    assert result.mean_candidate == 1.0
    assert result.mean_baseline < 1.0
    assert result.wins == 4


def test_ablation_report_covers_modes_and_comparisons() -> None:
    runs = {
        "dense": {"q1": ["x", "a"], "q2": ["b"], "q3": ["x", "c"], "q4": ["d"]},
        "bm25": {"q1": ["a"], "q2": ["x", "b"], "q3": ["c"], "q4": ["x", "d"]},
        "hybrid": {"q1": ["a"], "q2": ["b"], "q3": ["c"], "q4": ["d"]},
    }
    report = build_ablation_report(runs, QRELS, [1, 2], bootstrap_iterations=500)
    assert report["primary_metric"] == "nDCG@2"
    assert set(report["modes"]) == {"dense", "bm25", "hybrid", "oracle"}
    assert report["modes"]["hybrid"]["nDCG@2"] == 1.0
    assert report["modes"]["oracle"]["nDCG@2"] == 1.0
    pairs = {(c["baseline"], c["candidate"]) for c in report["comparisons"]}
    assert pairs == {("dense", "hybrid"), ("bm25", "hybrid"), ("hybrid", "oracle")}
    assert report["bootstrap"] == {"iterations": 500, "seed": 42, "confidence": 0.95}


def test_ablation_report_requires_hybrid() -> None:
    with pytest.raises(ValueError, match="hybrid"):
        build_ablation_report({"dense": {"q1": ["a"]}}, QRELS, [1])


def test_compare_runs_penalizes_dropped_queries() -> None:
    baseline = {"q1": ["a"], "q2": ["b"], "q3": ["c"], "q4": ["d"]}
    candidate = {"q1": ["a"]}  # perfect on one query, silent on the rest
    result = compare_runs(baseline, candidate, QRELS, k=1, baseline="dense", candidate="hybrid")
    assert result.queries == 4
    assert result.mean_candidate == 0.25
    assert result.losses == 3


def test_bootstrap_rejects_non_finite_scores() -> None:
    with pytest.raises(ValueError, match="finite"):
        paired_bootstrap(
            {"q1": float("nan"), "q2": 0.5},
            {"q1": 0.5, "q2": 0.5},
            metric="m",
            baseline="a",
            candidate="b",
        )


def test_ablation_report_without_bm25_and_bad_k() -> None:
    runs = {
        "dense": {"q1": ["x", "a"], "q2": ["b"], "q3": ["c"], "q4": ["d"]},
        "hybrid": {"q1": ["a"], "q2": ["b"], "q3": ["c"], "q4": ["d"]},
    }
    report = build_ablation_report(runs, QRELS, [2], bootstrap_iterations=500)
    pairs = {(c["baseline"], c["candidate"]) for c in report["comparisons"]}
    assert pairs == {("dense", "hybrid"), ("hybrid", "oracle")}
    oracle_entry = next(c for c in report["comparisons"] if c["candidate"] == "oracle")
    assert "not a significance test" in oracle_entry["note"]
    assert report["schema_version"] == 2
    with pytest.raises(ValueError, match="k_values"):
        build_ablation_report(runs, QRELS, [])
    with pytest.raises(ValueError, match="k_values"):
        build_ablation_report(runs, QRELS, [2, 2])
