"""Paired comparisons between retrieval runs.

Point estimates hide the question that matters in an ablation: is the hybrid
run actually better than dense-only or BM25-only on the *same* queries, or is
the gap inside query-to-query noise? This module answers with a paired
bootstrap over per-query score differences. Queries are resampled with
replacement, both runs keep the same resampled query set, and the mean
difference is recomputed each time. The percentile interval and sign p-value
come from that distribution.

The bootstrap is seeded and uses only the standard library, so a report can be
reproduced exactly from the seed and iteration count recorded in it.
"""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass

from grounded_rag.eval.ir_metrics import Qrels, per_query_scores

Run = dict[str, list[str]]


@dataclass(frozen=True)
class PairedComparison:
    """Bootstrap result for candidate minus baseline on one metric."""

    metric: str
    baseline: str
    candidate: str
    queries: int
    mean_baseline: float
    mean_candidate: float
    mean_difference: float
    ci_low: float
    ci_high: float
    confidence: float
    p_value: float
    wins: int
    ties: int
    losses: int
    iterations: int
    seed: int

    def to_dict(self) -> dict[str, float | int | str]:
        return asdict(self)


def oracle_run(qrels: dict[str, Qrels], k: int) -> Run:
    """Best possible ranking per query: judged relevant docs, grade first.

    Ties break on doc id so the run is deterministic. The oracle is a ceiling,
    not a system: it shows how much headroom retrieval still leaves on the
    table at this k.
    """
    if k <= 0:
        raise ValueError("k must be positive.")
    run: Run = {}
    for qid, rels in qrels.items():
        relevant = [(doc_id, grade) for doc_id, grade in rels.items() if grade > 0]
        relevant.sort(key=lambda item: (-item[1], item[0]))
        run[qid] = [doc_id for doc_id, _ in relevant[:k]]
    return run


def _percentile(sorted_values: list[float], quantile: float) -> float:
    """Linear-interpolated percentile of an already sorted list."""
    if len(sorted_values) == 1:
        return sorted_values[0]
    position = quantile * (len(sorted_values) - 1)
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    fraction = position - lower
    return sorted_values[lower] * (1.0 - fraction) + sorted_values[upper] * fraction


def paired_bootstrap(
    baseline_scores: dict[str, float],
    candidate_scores: dict[str, float],
    *,
    metric: str,
    baseline: str,
    candidate: str,
    iterations: int = 10_000,
    seed: int = 42,
    confidence: float = 0.95,
) -> PairedComparison:
    """Compare aligned per-query scores with a paired bootstrap.

    Only queries scored by both sides enter the comparison. Callers scoring
    runs against qrels get every judged query from ``per_query_scores``
    (missing queries score zero), so dropping hard queries cannot help.
    """
    if iterations < 100:
        raise ValueError("iterations must be at least 100 for a stable interval.")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1, exclusive.")

    query_ids = sorted(set(baseline_scores) & set(candidate_scores))
    if not all(
        math.isfinite(baseline_scores[q]) and math.isfinite(candidate_scores[q]) for q in query_ids
    ):
        raise ValueError("Scores must be finite.")
    if len(query_ids) < 2:
        raise ValueError("Paired bootstrap needs at least two shared queries.")

    differences = [candidate_scores[q] - baseline_scores[q] for q in query_ids]
    n = len(differences)
    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(iterations):
        total = 0.0
        for _ in range(n):
            total += differences[rng.randrange(n)]
        boot_means.append(total / n)
    boot_means.sort()

    alpha = 1.0 - confidence
    ci_low = _percentile(boot_means, alpha / 2.0)
    ci_high = _percentile(boot_means, 1.0 - alpha / 2.0)

    # Two-sided sign p-value with +1 smoothing, so a finite bootstrap never
    # reports an impossible exact zero.
    at_or_below_zero = sum(1 for value in boot_means if value <= 0.0)
    at_or_above_zero = sum(1 for value in boot_means if value >= 0.0)
    smaller_tail = min(at_or_below_zero, at_or_above_zero)
    p_value = min(1.0, 2.0 * (smaller_tail + 1) / (iterations + 1))

    return PairedComparison(
        metric=metric,
        baseline=baseline,
        candidate=candidate,
        queries=n,
        mean_baseline=sum(baseline_scores[q] for q in query_ids) / n,
        mean_candidate=sum(candidate_scores[q] for q in query_ids) / n,
        mean_difference=sum(differences) / n,
        ci_low=ci_low,
        ci_high=ci_high,
        confidence=confidence,
        p_value=p_value,
        wins=sum(1 for value in differences if value > 0.0),
        ties=sum(1 for value in differences if value == 0.0),
        losses=sum(1 for value in differences if value < 0.0),
        iterations=iterations,
        seed=seed,
    )


def compare_runs(
    baseline_run: Run,
    candidate_run: Run,
    qrels: dict[str, Qrels],
    *,
    k: int,
    baseline: str,
    candidate: str,
    metric: str = "ndcg",
    iterations: int = 10_000,
    seed: int = 42,
    confidence: float = 0.95,
) -> PairedComparison:
    """Score two runs per query, then run the paired bootstrap."""
    labels = {"ndcg": f"nDCG@{k}", "recall": f"Recall@{k}", "precision": f"P@{k}", "mrr": "MRR"}
    if metric not in labels:
        raise ValueError(f"Unknown metric {metric!r}. Expected one of {sorted(labels)}.")
    return paired_bootstrap(
        per_query_scores(baseline_run, qrels, k, metric),
        per_query_scores(candidate_run, qrels, k, metric),
        metric=labels[metric],
        baseline=baseline,
        candidate=candidate,
        iterations=iterations,
        seed=seed,
        confidence=confidence,
    )
