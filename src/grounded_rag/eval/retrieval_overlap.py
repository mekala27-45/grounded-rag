"""Retrieval overlap report between two retrieval runs.

Drift monitors compare score distributions. Overlap compares the
actual chunks served for the same queries, which is what answers
feel. This report pairs retrieved chunk sets per query across runs
into Jaccard overlap, names queries whose evidence turned over, and
reports mean overlap.

Chunk identity is the identifier as supplied. A reindexed chunk with
a new identifier reads as turnover even when the text is unchanged.
"""

from __future__ import annotations

import statistics
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class RetrievalOverlapReport:
    """Evidence overlap shape between two retrieval runs."""

    queries: int
    mean_overlap: float | None
    turned_over: tuple[str, ...] = ()
    identical: int = 0
    overlaps: dict[str, float] = field(default_factory=dict)

    @property
    def turnover_share(self) -> float | None:
        if not self.queries:
            return None
        return len(self.turned_over) / self.queries

    def to_dict(self) -> dict:
        return {
            "queries": self.queries,
            "mean_overlap": self.mean_overlap,
            "turned_over": list(self.turned_over),
            "turnover_share": self.turnover_share,
            "identical": self.identical,
            "overlaps": self.overlaps,
        }

    def to_markdown(self) -> str:
        mean = self.mean_overlap
        mean_text = "n/a" if mean is None else f"{mean:.2f}"
        return (
            "## Retrieval overlap\n\n"
            f"Queries: {self.queries}. Mean overlap: {mean_text}. "
            f"Turned over: {len(self.turned_over)}. "
            f"Identical: {self.identical}.\n"
        )


def _chunk_set(value: Any) -> set[str]:
    if isinstance(value, list):
        return {str(item) for item in value}
    return set()


def retrieval_overlap_report(
    rows: Iterable[Mapping[str, Any]],
    *,
    turnover_below: float = 0.5,
) -> RetrievalOverlapReport:
    """Pair retrieved chunk sets per query into overlap measures."""
    if not 0.0 <= turnover_below <= 1.0:
        raise ValueError("turnover_below must be within [0, 1]")
    overlaps: dict[str, float] = {}
    turned: list[str] = []
    identical = 0
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("rows must be mappings")
        query = row.get("query", row.get("query_id"))
        if not isinstance(query, str) or not query.strip():
            raise ValueError("rows need a query")
        before = _chunk_set(row.get("before", row.get("baseline")))
        after = _chunk_set(row.get("after", row.get("current")))
        union = before | after
        overlap = len(before & after) / len(union) if union else 1.0
        overlaps[query] = overlap
        if before == after:
            identical += 1
        if overlap < turnover_below:
            turned.append(query)
    return RetrievalOverlapReport(
        queries=len(overlaps),
        mean_overlap=statistics.fmean(overlaps.values()) if overlaps else None,
        turned_over=tuple(sorted(turned)),
        identical=identical,
        overlaps=dict(sorted(overlaps.items())),
    )
