"""Query difficulty report over retrieval result scores.

Aggregate retrieval metrics average easy and hard queries together.
The hard tail is where refusals, weak citations, and user complaints
come from. This report reads per query result scores and names the
queries retrieval struggles with: low top score, thin margin between
the first and second result, and flat score spread where ranking is
close to arbitrary.

Difficulty here is a retrieval shape signal, not a relevance label.
A hard query in this report is one to inspect with judged relevance,
not one already proven wrong.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class QueryDifficulty:
    """Retrieval shape measures for one query."""

    query: str
    results: int
    top_score: float | None
    margin: float | None
    spread: float | None
    flags: tuple[str, ...]

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "results": self.results,
            "top_score": self.top_score,
            "margin": self.margin,
            "spread": self.spread,
            "flags": list(self.flags),
        }


@dataclass(frozen=True)
class DifficultyReport:
    """Hard query tail over one retrieval batch."""

    queries: tuple[QueryDifficulty, ...]

    @property
    def hard_queries(self) -> tuple[str, ...]:
        return tuple(q.query for q in self.queries if q.flags)

    @property
    def mean_top_score(self) -> float | None:
        values = [q.top_score for q in self.queries if q.top_score is not None]
        return sum(values) / len(values) if values else None

    def to_dict(self) -> dict:
        return {
            "query_count": len(self.queries),
            "mean_top_score": self.mean_top_score,
            "hard_queries": list(self.hard_queries),
            "queries": [query.to_dict() for query in self.queries],
        }

    def to_markdown(self) -> str:
        mean = self.mean_top_score
        mean_text = "n/a" if mean is None else f"{mean:.3f}"
        lines = [
            "## Query difficulty",
            "",
            f"Queries: {len(self.queries)}. Mean top score: {mean_text}. "
            f"Hard queries: {len(self.hard_queries)}.",
        ]
        for query in self.queries:
            if query.flags:
                lines.append(f"- {query.query}: {', '.join(query.flags)}")
        return "\n".join(lines) + "\n"


def _scores(results: Any) -> list[float]:
    values: list[float] = []
    if not isinstance(results, Iterable) or isinstance(results, str | bytes):
        return values
    for result in results:
        if isinstance(result, Mapping):
            raw = result.get("score")
        elif isinstance(result, Sequence) and len(result) == 2:
            raw = result[1]
        else:
            raw = getattr(result, "score", None)
        if isinstance(raw, bool) or not isinstance(raw, int | float):
            continue
        value = float(raw)
        if math.isfinite(value):
            values.append(value)
    return values


def query_difficulty_report(
    results_by_query: Mapping[str, Any],
    *,
    low_top_threshold: float = 0.3,
    thin_margin_threshold: float = 0.02,
    flat_spread_threshold: float = 0.05,
) -> DifficultyReport:
    """Flag queries with low top score, thin margin, or flat spread."""
    measured: list[QueryDifficulty] = []
    for query in sorted(results_by_query):
        scores = sorted(_scores(results_by_query[query]), reverse=True)
        top = scores[0] if scores else None
        margin = scores[0] - scores[1] if len(scores) >= 2 else None
        spread = statistics.pstdev(scores) if len(scores) >= 2 else None
        flags: list[str] = []
        if not scores:
            flags.append("no_results")
        if top is not None and top < low_top_threshold:
            flags.append("low_top_score")
        if margin is not None and margin < thin_margin_threshold:
            flags.append("thin_margin")
        if spread is not None and spread < flat_spread_threshold:
            flags.append("flat_spread")
        measured.append(QueryDifficulty(str(query), len(scores), top, margin, spread, tuple(flags)))
    measured.sort(key=lambda q: (q.top_score is not None, q.top_score or 0.0, q.query))
    return DifficultyReport(tuple(measured))
