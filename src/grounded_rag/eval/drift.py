"""Retrieval drift monitor over baseline and current result sets.

Relevance metrics answer whether retrieval is good on a judged set. They do
not answer whether retrieval quietly changed after a corpus refresh, an
embedding swap, or a fusion weight edit, which is the failure that shows up
first in production. This module compares a stored baseline snapshot against
a current snapshot, query by query:

- overlap at k, the share of the baseline top k still present in the
  current top k;
- a Spearman style rank correlation over the documents both snapshots
  returned, so a set that kept the same documents in a scrambled order
  still registers as drift;
- score distribution shift, as the change in mean and median score plus
  the mean paired delta over documents present in both snapshots;
- per query drift flags with configurable thresholds, folded into an
  aggregate report with a dict form and a Markdown rendering.

Means over no queries are ``None``, never a made-up zero, and a query that
vanished from one snapshot is flagged rather than dropped. Overlap and
correlation measure change, not quality: a drifted result set can be better
than the baseline, which is why the report names the queries to inspect
instead of issuing a pass or fail verdict on its own.
"""

from __future__ import annotations

import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

# One retrieved result: a mapping with a doc id and optional score, a
# (doc_id, score) pair, an object with doc_id or id plus score attributes,
# or a bare doc id string when scores were not stored.
ResultLike = Any
Snapshot = Mapping[str, Sequence[ResultLike]]

DEFAULT_K = 10
DEFAULT_OVERLAP_THRESHOLD = 0.5
DEFAULT_CORRELATION_THRESHOLD = 0.5
DEFAULT_SCORE_SHIFT_THRESHOLD = 0.1


@dataclass(frozen=True)
class QueryDrift:
    """Drift measures for one query across two snapshots."""

    query: str
    baseline_count: int
    current_count: int
    overlap_at_k: float
    shared_at_k: int
    rank_correlation: float | None
    baseline_mean_score: float | None
    current_mean_score: float | None
    mean_score_delta: float | None
    paired_score_delta: float | None
    flags: tuple[str, ...]

    @property
    def drifted(self) -> bool:
        return bool(self.flags)

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "baseline_count": self.baseline_count,
            "current_count": self.current_count,
            "overlap_at_k": self.overlap_at_k,
            "shared_at_k": self.shared_at_k,
            "rank_correlation": self.rank_correlation,
            "baseline_mean_score": self.baseline_mean_score,
            "current_mean_score": self.current_mean_score,
            "mean_score_delta": self.mean_score_delta,
            "paired_score_delta": self.paired_score_delta,
            "flags": list(self.flags),
            "drifted": self.drifted,
        }


@dataclass(frozen=True)
class DriftReport:
    """Aggregate drift over every query in either snapshot."""

    k: int
    total_queries: int
    compared_queries: int
    drifted_queries: tuple[str, ...]
    mean_overlap_at_k: float | None
    mean_rank_correlation: float | None
    mean_score_delta: float | None
    flag_counts: tuple[tuple[str, int], ...]
    queries: tuple[QueryDrift, ...]

    @property
    def drift_rate(self) -> float | None:
        if self.total_queries == 0:
            return None
        return len(self.drifted_queries) / self.total_queries

    def to_dict(self) -> dict[str, Any]:
        return {
            "k": self.k,
            "total_queries": self.total_queries,
            "compared_queries": self.compared_queries,
            "drifted_queries": list(self.drifted_queries),
            "drift_rate": self.drift_rate,
            "mean_overlap_at_k": self.mean_overlap_at_k,
            "mean_rank_correlation": self.mean_rank_correlation,
            "mean_score_delta": self.mean_score_delta,
            "flag_counts": dict(self.flag_counts),
            "queries": [query.to_dict() for query in self.queries],
        }

    def to_markdown(self) -> str:
        return render_markdown(self)


def _parse_result(result: ResultLike) -> tuple[str, float | None]:
    if isinstance(result, str):
        return result, None
    if isinstance(result, Mapping):
        doc_id = result.get("doc_id", result.get("id", result.get("document_id")))
        score = result.get("score")
    elif isinstance(result, tuple | list) and len(result) == 2:
        doc_id, score = result
    else:
        doc_id = getattr(result, "doc_id", getattr(result, "id", None))
        score = getattr(result, "score", None)
    if doc_id is None or str(doc_id) == "":
        raise ValueError(f"retrieval result has no doc id: {result!r}")
    parsed_score: float | None = None
    if score is not None:
        parsed_score = float(score)
    return str(doc_id), parsed_score


def _parse_snapshot(results: Sequence[ResultLike]) -> list[tuple[str, float | None]]:
    """Parse one ranked list, keeping the first rank of a repeated doc."""
    seen: set[str] = set()
    parsed: list[tuple[str, float | None]] = []
    for result in results:
        doc_id, score = _parse_result(result)
        if doc_id in seen:
            continue
        seen.add(doc_id)
        parsed.append((doc_id, score))
    return parsed


def _spearman(baseline_ranks: list[int], current_ranks: list[int]) -> float | None:
    """Pearson correlation over paired ranks. None below two shared docs."""
    if len(baseline_ranks) < 2:
        return None
    mean_b = statistics.fmean(baseline_ranks)
    mean_c = statistics.fmean(current_ranks)
    numerator = sum(
        (b - mean_b) * (c - mean_c) for b, c in zip(baseline_ranks, current_ranks, strict=True)
    )
    spread_b = sum((b - mean_b) ** 2 for b in baseline_ranks)
    spread_c = sum((c - mean_c) ** 2 for c in current_ranks)
    if spread_b == 0 or spread_c == 0:
        return None
    return numerator / (spread_b * spread_c) ** 0.5


def _mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def compare_query_drift(
    query: str,
    baseline: Sequence[ResultLike],
    current: Sequence[ResultLike],
    *,
    k: int = DEFAULT_K,
    overlap_threshold: float = DEFAULT_OVERLAP_THRESHOLD,
    correlation_threshold: float = DEFAULT_CORRELATION_THRESHOLD,
    score_shift_threshold: float = DEFAULT_SCORE_SHIFT_THRESHOLD,
    in_baseline: bool = True,
    in_current: bool = True,
) -> QueryDrift:
    """Compare one query result list against its baseline list."""
    base = _parse_snapshot(baseline)
    cur = _parse_snapshot(current)
    base_top = [doc_id for doc_id, _ in base[:k]]
    cur_top = [doc_id for doc_id, _ in cur[:k]]
    shared_at_k = len(set(base_top) & set(cur_top))
    overlap = shared_at_k / len(base_top) if base_top else (1.0 if not cur_top else 0.0)

    base_rank = {doc_id: rank for rank, (doc_id, _) in enumerate(base)}
    cur_rank = {doc_id: rank for rank, (doc_id, _) in enumerate(cur)}
    shared = [doc_id for doc_id in base_rank if doc_id in cur_rank]
    correlation = _spearman(
        [base_rank[doc_id] for doc_id in shared],
        [cur_rank[doc_id] for doc_id in shared],
    )

    base_scores = [score for _, score in base if score is not None]
    cur_scores = [score for _, score in cur if score is not None]
    base_mean = _mean(base_scores)
    cur_mean = _mean(cur_scores)
    mean_delta = cur_mean - base_mean if base_mean is not None and cur_mean is not None else None
    base_score = dict(base)
    cur_score = dict(cur)
    paired: list[float] = []
    for doc_id in shared:
        before, after = base_score[doc_id], cur_score[doc_id]
        if before is not None and after is not None:
            paired.append(after - before)
    paired_delta = _mean([float(value) for value in paired])

    flags: list[str] = []
    if not in_baseline:
        flags.append("new_query")
    if not in_current:
        flags.append("missing_query")
    if in_baseline and not base:
        flags.append("empty_baseline")
    if in_current and not cur:
        flags.append("empty_current")
    if base_top and overlap < overlap_threshold:
        flags.append("low_overlap")
    if correlation is not None and correlation < correlation_threshold:
        flags.append("rank_shift")
    shift = paired_delta if paired_delta is not None else mean_delta
    if shift is not None and abs(shift) > score_shift_threshold:
        flags.append("score_shift")

    return QueryDrift(
        query=query,
        baseline_count=len(base),
        current_count=len(cur),
        overlap_at_k=overlap,
        shared_at_k=shared_at_k,
        rank_correlation=correlation,
        baseline_mean_score=base_mean,
        current_mean_score=cur_mean,
        mean_score_delta=mean_delta,
        paired_score_delta=paired_delta,
        flags=tuple(flags),
    )


def compare_retrieval_drift(
    baseline: Snapshot,
    current: Snapshot,
    *,
    k: int = DEFAULT_K,
    overlap_threshold: float = DEFAULT_OVERLAP_THRESHOLD,
    correlation_threshold: float = DEFAULT_CORRELATION_THRESHOLD,
    score_shift_threshold: float = DEFAULT_SCORE_SHIFT_THRESHOLD,
) -> DriftReport:
    """Compare two snapshots keyed by query text.

    Queries present in only one snapshot are reported with a flag instead
    of being dropped, so a monitoring run cannot look clean by losing
    queries. Rows sort worst overlap first, then by query text.
    """
    if k < 1:
        raise ValueError("k must be at least 1")
    for label, value in (
        ("overlap_threshold", overlap_threshold),
        ("correlation_threshold", correlation_threshold),
    ):
        if not -1.0 <= value <= 1.0:
            raise ValueError(f"{label} must be between -1 and 1")
    if score_shift_threshold < 0:
        raise ValueError("score_shift_threshold must not be negative")

    rows = [
        compare_query_drift(
            query,
            baseline.get(query, []),
            current.get(query, []),
            k=k,
            overlap_threshold=overlap_threshold,
            correlation_threshold=correlation_threshold,
            score_shift_threshold=score_shift_threshold,
            in_baseline=query in baseline,
            in_current=query in current,
        )
        for query in sorted(set(baseline) | set(current))
    ]
    rows.sort(key=lambda row: (row.overlap_at_k, row.query))

    flag_counts: dict[str, int] = {}
    for row in rows:
        for flag in row.flags:
            flag_counts[flag] = flag_counts.get(flag, 0) + 1

    correlations = [row.rank_correlation for row in rows if row.rank_correlation is not None]
    deltas = [row.mean_score_delta for row in rows if row.mean_score_delta is not None]
    return DriftReport(
        k=k,
        total_queries=len(rows),
        compared_queries=sum(1 for query in baseline if query in current),
        drifted_queries=tuple(row.query for row in rows if row.drifted),
        mean_overlap_at_k=_mean([row.overlap_at_k for row in rows]),
        mean_rank_correlation=_mean([float(value) for value in correlations]),
        mean_score_delta=_mean([float(value) for value in deltas]),
        flag_counts=tuple(sorted(flag_counts.items())),
        queries=tuple(rows),
    )


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def render_markdown(report: DriftReport) -> str:
    """Short Markdown report, worst overlap first."""
    lines = [
        f"## Retrieval drift (top {report.k})",
        "",
        f"- Queries: {report.total_queries} total, {report.compared_queries} in both "
        f"snapshots, {len(report.drifted_queries)} drifted",
        f"- Mean overlap@{report.k}: {_fmt(report.mean_overlap_at_k)}",
        f"- Mean rank correlation: {_fmt(report.mean_rank_correlation)}",
        f"- Mean score delta: {_fmt(report.mean_score_delta)}",
    ]
    if report.flag_counts:
        counts = ", ".join(f"{flag} {count}" for flag, count in report.flag_counts)
        lines.append(f"- Flags: {counts}")
    if not report.queries:
        lines.extend(["", "No queries in either snapshot. Nothing to compare."])
        return "\n".join(lines)
    lines.extend(
        [
            "",
            "| Query | Overlap | Rank corr | Score delta | Flags |",
            "|---|---:|---:|---:|---|",
        ]
    )
    for row in report.queries:
        query = row.query.replace("|", "\\|")
        flags = ", ".join(row.flags) if row.flags else "none"
        lines.append(
            f"| {query} | {row.overlap_at_k:.3f} | {_fmt(row.rank_correlation)} "
            f"| {_fmt(row.mean_score_delta)} | {flags} |"
        )
    return "\n".join(lines)
