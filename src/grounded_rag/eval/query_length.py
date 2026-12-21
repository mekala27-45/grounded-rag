"""Query length report against answer outcomes.

Short queries are ambiguous. Long queries carry constraints
retrieval can drop. Either end can concentrate refusals and thin
citations, and the fix differs by end. This report buckets queries
by word count and reports refusal and citation rates per bucket.

Buckets are fixed word ranges so runs compare cleanly. Query text
never appears in the report.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

BUCKETS = ((1, 3), (4, 8), (9, 16), (17, 32), (33, None))


@dataclass(frozen=True)
class QueryBucket:
    """Outcome shape for one query length bucket."""

    label: str
    questions: int
    refusals: int
    citations: int

    @property
    def refusal_rate(self) -> float | None:
        if not self.questions:
            return None
        return self.refusals / self.questions

    @property
    def citations_per_answer(self) -> float | None:
        answered = self.questions - self.refusals
        if not answered:
            return None
        return self.citations / answered

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "questions": self.questions,
            "refusals": self.refusals,
            "refusal_rate": self.refusal_rate,
            "citations_per_answer": self.citations_per_answer,
        }


@dataclass(frozen=True)
class QueryLengthReport:
    """Outcome shape across query length buckets."""

    questions: int
    buckets: tuple[QueryBucket, ...] = field(default_factory=tuple)

    @property
    def worst_bucket(self) -> str | None:
        filled = [item for item in self.buckets if item.questions >= 3]
        if not filled:
            return None
        return max(filled, key=lambda item: item.refusal_rate or 0.0).label

    def to_dict(self) -> dict:
        return {
            "questions": self.questions,
            "worst_bucket": self.worst_bucket,
            "buckets": [item.to_dict() for item in self.buckets],
        }

    def to_markdown(self) -> str:
        return (
            "## Query length\n\n"
            f"Questions: {self.questions}. Worst refusal bucket: "
            f"{self.worst_bucket}.\n"
        )


def _bucket_label(words: int) -> str:
    for low, high in BUCKETS:
        if words >= low and (high is None or words <= high):
            return f"{low}+" if high is None else f"{low}-{high}"
    return "1-3"


def query_length_report(
    outcomes: Iterable[Mapping[str, Any]],
) -> QueryLengthReport:
    """Bucket query lengths against refusal and citation outcomes."""
    counts: dict[str, list[int]] = {}
    questions = 0
    for outcome in outcomes:
        if not isinstance(outcome, Mapping):
            raise ValueError("outcomes must be mappings")
        words = outcome.get("query_words", outcome.get("words"))
        if words is None and isinstance(outcome.get("query"), str):
            words = len(outcome["query"].split())
        if isinstance(words, bool) or not isinstance(words, int) or words < 0:
            raise ValueError("outcomes need a query word count or query text")
        refused = outcome.get("refused", False)
        if not isinstance(refused, bool):
            raise ValueError("refused must be boolean")
        citations = outcome.get("citations", 0)
        if isinstance(citations, list):
            citations = len(citations)
        if isinstance(citations, bool) or not isinstance(citations, int) or citations < 0:
            raise ValueError("citations must be a non negative count or list")
        questions += 1
        values = counts.setdefault(_bucket_label(max(words, 1)), [0, 0, 0])
        values[0] += 1
        values[1] += int(refused)
        values[2] += citations
    labels = [f"{low}+" if high is None else f"{low}-{high}" for low, high in BUCKETS]
    buckets = tuple(QueryBucket(label, *counts.get(label, [0, 0, 0])) for label in labels)
    return QueryLengthReport(questions, buckets)
