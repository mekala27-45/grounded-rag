"""Citation coverage report by source collection.

Citation density says answers cite. Coverage by collection says
which sources answers actually lean on. A collection that is indexed
but never cited is either dead weight or unreachable, and a single
collection carrying most citations is a single point of failure for
answer quality. This report folds cited chunk collections into
shares and names dominant and silent collections.

Collections are read as supplied. An answer citing no collection
counts as uncited, never spread across collections by guess.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class CitationCoverageReport:
    """Citation share shape across source collections."""

    answers: int
    uncited_answers: int
    citations: int
    by_collection: dict[str, int] = field(default_factory=dict)
    silent_collections: tuple[str, ...] = ()

    def share(self, collection: str) -> float | None:
        if not self.citations:
            return None
        return self.by_collection.get(collection, 0) / self.citations

    @property
    def dominant(self) -> str | None:
        if not self.by_collection:
            return None
        return max(self.by_collection, key=lambda c: (self.by_collection[c], c))

    def to_dict(self) -> dict:
        return {
            "answers": self.answers,
            "uncited_answers": self.uncited_answers,
            "citations": self.citations,
            "by_collection": self.by_collection,
            "dominant": self.dominant,
            "silent_collections": list(self.silent_collections),
        }

    def to_markdown(self) -> str:
        return (
            "## Citation coverage\n\n"
            f"Answers: {self.answers}. Uncited: {self.uncited_answers}. "
            f"Citations: {self.citations}. Dominant: {self.dominant}. "
            f"Silent collections: {len(self.silent_collections)}.\n"
        )


def citation_coverage_report(
    answers: Iterable[Mapping[str, Any]],
    *,
    known_collections: Iterable[str] | None = None,
) -> CitationCoverageReport:
    """Fold cited collections per answer into coverage shares."""
    by_collection: dict[str, int] = {}
    total_answers = 0
    uncited = 0
    citations = 0
    for answer in answers:
        if not isinstance(answer, Mapping):
            raise ValueError("answers must be mappings")
        total_answers += 1
        cited = answer.get("cited_collections", answer.get("collections"))
        labels: list[str] = []
        if isinstance(cited, list):
            labels = [c.strip() for c in cited if isinstance(c, str) and c.strip()]
        elif isinstance(cited, str) and cited.strip():
            labels = [cited.strip()]
        if not labels:
            uncited += 1
            continue
        for label in labels:
            by_collection[label] = by_collection.get(label, 0) + 1
            citations += 1
    silent: tuple[str, ...] = ()
    if known_collections is not None:
        silent = tuple(sorted(name for name in known_collections if name not in by_collection))
    return CitationCoverageReport(
        answers=total_answers,
        uncited_answers=uncited,
        citations=citations,
        by_collection=dict(sorted(by_collection.items())),
        silent_collections=silent,
    )
