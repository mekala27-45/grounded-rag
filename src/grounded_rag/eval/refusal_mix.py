"""Refusal mix report over answer outcomes by collection.

A refusal rate says answers abstain. The mix says where: which
collection the refused questions targeted, and whether refusals
concentrate where the corpus is thin or spread where the threshold
is strict. This report folds outcomes into refusal rates by
collection and names collections refusing far above the fleet.

Collection labels are read as supplied. A question spanning
collections counts under its primary label only.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class CollectionRefusals:
    """Refusal shape for one collection."""

    collection: str
    questions: int
    refusals: int

    @property
    def refusal_rate(self) -> float | None:
        if not self.questions:
            return None
        return self.refusals / self.questions

    def to_dict(self) -> dict:
        return {
            "collection": self.collection,
            "questions": self.questions,
            "refusals": self.refusals,
            "refusal_rate": self.refusal_rate,
        }


@dataclass(frozen=True)
class RefusalMixReport:
    """Refusal shape across collections."""

    questions: int
    refusals: int
    collections: tuple[CollectionRefusals, ...] = field(default_factory=tuple)

    @property
    def refusal_rate(self) -> float | None:
        if not self.questions:
            return None
        return self.refusals / self.questions

    @property
    def hot_collections(self) -> tuple[str, ...]:
        fleet = self.refusal_rate
        if fleet is None:
            return ()
        return tuple(
            item.collection
            for item in self.collections
            if item.questions >= 5
            and item.refusal_rate is not None
            and item.refusal_rate > 2 * fleet
            and item.refusal_rate > fleet + 0.1
        )

    def to_dict(self) -> dict:
        return {
            "questions": self.questions,
            "refusals": self.refusals,
            "refusal_rate": self.refusal_rate,
            "hot_collections": list(self.hot_collections),
            "collections": [item.to_dict() for item in self.collections],
        }

    def to_markdown(self) -> str:
        rate = self.refusal_rate
        rate_text = "n/a" if rate is None else f"{rate:.1%}"
        return (
            "## Refusal mix\n\n"
            f"Questions: {self.questions}. Refusals: {self.refusals} "
            f"({rate_text}). Hot collections: {len(self.hot_collections)}.\n"
        )


def refusal_mix_report(
    outcomes: Iterable[Mapping[str, Any]],
) -> RefusalMixReport:
    """Fold answer outcomes into refusal rates by collection."""
    counts: dict[str, list[int]] = {}
    questions = 0
    refusals = 0
    for outcome in outcomes:
        if not isinstance(outcome, Mapping):
            raise ValueError("outcomes must be mappings")
        refused = outcome.get("refused", outcome.get("abstained"))
        if not isinstance(refused, bool):
            raise ValueError("outcomes need a boolean refused")
        collection = outcome.get("collection", outcome.get("source"))
        label = (
            collection.strip() if isinstance(collection, str) and collection.strip() else "default"
        )
        questions += 1
        values = counts.setdefault(label, [0, 0])
        values[0] += 1
        if refused:
            refusals += 1
            values[1] += 1
    collections = tuple(
        sorted(
            (CollectionRefusals(label, values[0], values[1]) for label, values in counts.items()),
            key=lambda item: (-(item.refusal_rate or 0.0), item.collection),
        )
    )
    return RefusalMixReport(questions, refusals, collections)
