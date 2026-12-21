"""Source diversity report over cited documents per answer.

Citation coverage counts collections. Diversity counts distinct
documents behind one answer. An answer citing five chunks from one
document is one source wearing five hats, and its failure mode is
that document being wrong. This report folds cited document
identifiers per answer into distinct source counts and single source
answer share.

Identifiers compare as supplied. Two identifiers for one document
read as two sources.
"""

from __future__ import annotations

import statistics
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class SourceDiversityReport:
    """Distinct cited source shape across answers."""

    answers: int
    cited_answers: int
    single_source: tuple[str, ...] = ()
    median_sources: float | None = None
    distribution: dict[int, int] = field(default_factory=dict)

    @property
    def single_source_share(self) -> float | None:
        if not self.cited_answers:
            return None
        return len(self.single_source) / self.cited_answers

    def to_dict(self) -> dict:
        return {
            "answers": self.answers,
            "cited_answers": self.cited_answers,
            "single_source": list(self.single_source),
            "single_source_share": self.single_source_share,
            "median_sources": self.median_sources,
            "distribution": {str(k): v for k, v in self.distribution.items()},
        }

    def to_markdown(self) -> str:
        return (
            "## Source diversity\n\n"
            f"Answers: {self.answers}. Cited: {self.cited_answers}. "
            f"Single source: {len(self.single_source)}.\n"
        )


def source_diversity_report(
    answers: Iterable[Mapping[str, Any]],
) -> SourceDiversityReport:
    """Fold cited document identifiers into diversity measures."""
    counts: list[int] = []
    single: list[str] = []
    distribution: dict[int, int] = {}
    total = 0
    cited = 0
    for answer in answers:
        if not isinstance(answer, Mapping):
            raise ValueError("answers must be mappings")
        total += 1
        documents = answer.get("cited_documents", answer.get("documents"))
        identifiers: set[str] = set()
        if isinstance(documents, list):
            identifiers = {str(item) for item in documents}
        if not identifiers:
            continue
        cited += 1
        counts.append(len(identifiers))
        distribution[len(identifiers)] = distribution.get(len(identifiers), 0) + 1
        if len(identifiers) == 1:
            identifier = answer.get("id", answer.get("answer_id"))
            single.append(str(identifier) if identifier is not None else "unknown")
    return SourceDiversityReport(
        answers=total,
        cited_answers=cited,
        single_source=tuple(sorted(single)),
        median_sources=statistics.median(counts) if counts else None,
        distribution=dict(sorted(distribution.items())),
    )
