"""Source freshness report over indexed documents.

Retrieval quality decays quietly when the corpus ages. A document set
that was current at launch answers with last quarter facts a year
later, and relevance metrics on old judged sets will not notice. This
report reads document dates and buckets the corpus by age, names the
stale share past a freshness window, and reports the median age per
source collection when one is supplied.

Undated documents are counted apart, never treated as fresh. A corpus
that cannot date its documents cannot claim freshness either.
"""

from __future__ import annotations

import math
import statistics
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

SECONDS_PER_DAY = 86_400.0


@dataclass(frozen=True)
class FreshnessReport:
    """Corpus age shape against a freshness window."""

    total: int
    undated: int
    stale: int
    window_days: float
    median_age_days: float | None
    oldest_age_days: float | None
    by_collection: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def stale_share(self) -> float | None:
        dated = self.total - self.undated
        return self.stale / dated if dated else None

    def to_dict(self) -> dict:
        return {
            "total": self.total,
            "undated": self.undated,
            "stale": self.stale,
            "stale_share": self.stale_share,
            "window_days": self.window_days,
            "median_age_days": self.median_age_days,
            "oldest_age_days": self.oldest_age_days,
            "by_collection": self.by_collection,
        }

    def to_markdown(self) -> str:
        share = self.stale_share
        share_text = "n/a" if share is None else f"{share:.1%}"
        return (
            "## Source freshness\n\n"
            f"Documents: {self.total}. Undated: {self.undated}. "
            f"Stale past {self.window_days:g} days: {self.stale} ({share_text}).\n"
        )


def _epoch(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, str) and value.strip():
        text = value.strip().replace("Z", "+00:00")
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError:
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        return parsed.timestamp()
    return None


def source_freshness_report(
    documents: Iterable[Mapping[str, Any]],
    *,
    now: float | None = None,
    window_days: float = 365.0,
) -> FreshnessReport:
    """Bucket documents by age against a freshness window."""
    if window_days <= 0:
        raise ValueError("window_days must be positive")
    moment = time.time() if now is None else float(now)
    ages: list[float] = []
    undated = 0
    stale = 0
    total = 0
    collection_ages: dict[str, list[float]] = {}
    collection_counts: dict[str, int] = {}
    for document in documents:
        if not isinstance(document, Mapping):
            raise ValueError("documents must be mappings")
        total += 1
        collection = document.get("collection", document.get("source"))
        label = (
            collection.strip() if isinstance(collection, str) and collection.strip() else "default"
        )
        collection_counts[label] = collection_counts.get(label, 0) + 1
        stamp = _epoch(
            document.get("published_at", document.get("date", document.get("updated_at")))
        )
        if stamp is None:
            undated += 1
            continue
        age_days = max((moment - stamp) / SECONDS_PER_DAY, 0.0)
        ages.append(age_days)
        collection_ages.setdefault(label, []).append(age_days)
        if age_days > window_days:
            stale += 1
    by_collection = {
        label: {
            "documents": collection_counts[label],
            "median_age_days": (
                statistics.median(collection_ages[label]) if collection_ages.get(label) else None
            ),
            "stale": sum(1 for age in collection_ages.get(label, []) if age > window_days),
        }
        for label in sorted(collection_counts)
    }
    return FreshnessReport(
        total=total,
        undated=undated,
        stale=stale,
        window_days=float(window_days),
        median_age_days=statistics.median(ages) if ages else None,
        oldest_age_days=max(ages) if ages else None,
        by_collection=by_collection,
    )
