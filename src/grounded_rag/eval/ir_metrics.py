"""Information-retrieval metrics computed against qrels.

All metrics take a *ranked list of doc ids* and the relevance judgments for that
query. ``evaluate`` averages them over every judged query — the numbers you can
put in a README and defend.
"""

from __future__ import annotations

import math
from collections.abc import Callable

Qrels = dict[str, int]  # doc_id -> relevance grade


def dcg_at_k(ranked: list[str], rels: Qrels, k: int) -> float:
    dcg = 0.0
    for i, doc_id in enumerate(ranked[:k]):
        gain = rels.get(doc_id, 0)
        if gain:
            dcg += gain / math.log2(i + 2)  # positions are 1-indexed in the log
    return dcg


def ndcg_at_k(ranked: list[str], rels: Qrels, k: int) -> float:
    ideal = sorted(rels.values(), reverse=True)
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal[:k]) if g)
    if idcg == 0:
        return 0.0
    return dcg_at_k(ranked, rels, k) / idcg


def recall_at_k(ranked: list[str], rels: Qrels, k: int) -> float:
    relevant = {d for d, g in rels.items() if g > 0}
    if not relevant:
        return 0.0
    return len(relevant & set(ranked[:k])) / len(relevant)


def precision_at_k(ranked: list[str], rels: Qrels, k: int) -> float:
    if k == 0:
        return 0.0
    relevant = {d for d, g in rels.items() if g > 0}
    return sum(1 for d in ranked[:k] if d in relevant) / k


def reciprocal_rank(ranked: list[str], rels: Qrels) -> float:
    relevant = {d for d, g in rels.items() if g > 0}
    for i, doc_id in enumerate(ranked):
        if doc_id in relevant:
            return 1.0 / (i + 1)
    return 0.0


def per_query_scores(
    run: dict[str, list[str]], qrels: dict[str, Qrels], k: int, metric: str = "ndcg"
) -> dict[str, float]:
    """One score per judged query, keyed by query id.

    A judged query missing from ``run`` scores as an empty ranking, so a run
    cannot improve its numbers by dropping hard queries. Paired comparisons
    need the per-query values, not just the mean: two runs can share a mean
    while winning on completely different queries.
    """
    if k <= 0:
        raise ValueError("k must be positive.")
    scorers: dict[str, Callable[[list[str], Qrels], float]] = {
        "ndcg": lambda ranked, rels: ndcg_at_k(ranked, rels, k),
        "recall": lambda ranked, rels: recall_at_k(ranked, rels, k),
        "precision": lambda ranked, rels: precision_at_k(ranked, rels, k),
        "mrr": lambda ranked, rels: reciprocal_rank(ranked, rels),
    }
    if metric not in scorers:
        raise ValueError(f"Unknown metric {metric!r}. Expected one of {sorted(scorers)}.")
    score = scorers[metric]
    return {q: score(run.get(q, []), qrels[q]) for q in qrels}


def evaluate(
    run: dict[str, list[str]], qrels: dict[str, Qrels], k_values: list[int]
) -> dict[str, float]:
    """Mean metrics over all judged queries.

    Judged queries missing from ``run`` count as empty rankings. A run with
    no overlap at all is treated as a wiring error, not a zero score.
    """
    if not any(q in run for q in qrels):
        raise ValueError("No overlapping queries between run and qrels.")
    query_ids = list(qrels)

    metrics: dict[str, float] = {}
    n = len(query_ids)
    for k in k_values:
        metrics[f"nDCG@{k}"] = sum(ndcg_at_k(run.get(q, []), qrels[q], k) for q in query_ids) / n
        metrics[f"Recall@{k}"] = (
            sum(recall_at_k(run.get(q, []), qrels[q], k) for q in query_ids) / n
        )
        metrics[f"P@{k}"] = sum(precision_at_k(run.get(q, []), qrels[q], k) for q in query_ids) / n
    metrics["MRR"] = sum(reciprocal_rank(run.get(q, []), qrels[q]) for q in query_ids) / n
    metrics["queries"] = float(n)
    return metrics
