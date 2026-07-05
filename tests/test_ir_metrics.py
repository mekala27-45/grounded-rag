from __future__ import annotations

import math

from grounded_rag.eval.ir_metrics import (
    evaluate,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


def test_perfect_ranking_scores_one() -> None:
    ranked = ["a", "b", "c"]
    rels = {"a": 1, "b": 1}
    assert ndcg_at_k(ranked, rels, 3) == 1.0
    assert recall_at_k(ranked, rels, 3) == 1.0
    assert reciprocal_rank(ranked, rels) == 1.0


def test_recall_and_precision_partial() -> None:
    ranked = ["x", "a", "y", "b"]  # 2 relevant at positions 2 and 4
    rels = {"a": 1, "b": 1, "z": 1}  # 3 relevant total; z not retrieved
    assert recall_at_k(ranked, rels, 4) == 2 / 3
    assert precision_at_k(ranked, rels, 4) == 2 / 4


def test_mrr_uses_first_relevant() -> None:
    assert reciprocal_rank(["x", "y", "a"], {"a": 1}) == 1 / 3


def test_ndcg_rewards_earlier_relevant() -> None:
    rels = {"a": 1}
    early = ndcg_at_k(["a", "x", "y"], rels, 3)
    late = ndcg_at_k(["x", "y", "a"], rels, 3)
    assert early == 1.0
    assert late < early
    assert math.isclose(late, 1 / math.log2(4), rel_tol=1e-9)


def test_evaluate_averages_over_queries() -> None:
    run = {"q1": ["a", "b"], "q2": ["x", "c"]}
    qrels = {"q1": {"a": 1}, "q2": {"c": 1}}
    m = evaluate(run, qrels, [1, 2])
    assert m["queries"] == 2.0
    assert m["Recall@2"] == 1.0  # both relevant docs appear within top-2
    assert 0.0 < m["MRR"] <= 1.0
