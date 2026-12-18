"""Refusal threshold calibration over evidence sufficiency scores.

The pipeline refuses when evidence looks too weak. That cutoff is a
number someone picked, and a picked number drifts as the corpus and
the questions change. This module sweeps the cutoff over a labeled
set where each case carries a sufficiency score and whether the
evidence actually supported an answer. At every candidate threshold
it reports how many supported cases would be refused, how many
unsupported cases would slip through, and the precision, recall, and
F1 of answering.

The sweep makes the tradeoff explicit instead of hiding it in a
constant. A team that would rather refuse than hallucinate can read
the threshold where unsupported answers reach zero and see exactly
how many good answers that costs. Means over no cases are ``None``,
and a sweep with only one label present says so instead of inventing
a best threshold.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ThresholdPoint:
    """Answer and refuse outcomes at one sufficiency threshold."""

    threshold: float
    answered_supported: int
    answered_unsupported: int
    refused_supported: int
    refused_unsupported: int

    @property
    def precision(self) -> float | None:
        answered = self.answered_supported + self.answered_unsupported
        return self.answered_supported / answered if answered else None

    @property
    def recall(self) -> float | None:
        supported = self.answered_supported + self.refused_supported
        return self.answered_supported / supported if supported else None

    @property
    def f1(self) -> float | None:
        precision, recall = self.precision, self.recall
        if precision is None or recall is None or precision + recall == 0:
            return None
        return 2 * precision * recall / (precision + recall)

    def to_dict(self) -> dict:
        return {
            "threshold": self.threshold,
            "answered_supported": self.answered_supported,
            "answered_unsupported": self.answered_unsupported,
            "refused_supported": self.refused_supported,
            "refused_unsupported": self.refused_unsupported,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
        }


@dataclass(frozen=True)
class CalibrationReport:
    """Threshold sweep over one labeled sufficiency set."""

    cases: int
    supported: int
    unsupported: int
    points: tuple[ThresholdPoint, ...]

    @property
    def best_f1(self) -> ThresholdPoint | None:
        scored = [point for point in self.points if point.f1 is not None]
        if not scored or self.supported == 0 or self.unsupported == 0:
            return None
        return max(scored, key=lambda point: (point.f1 or 0.0, -point.threshold))

    @property
    def zero_leak(self) -> ThresholdPoint | None:
        """Lowest threshold that answers no unsupported case, if one exists."""
        clean = [
            point
            for point in self.points
            if point.answered_unsupported == 0 and point.answered_supported > 0
        ]
        return min(clean, key=lambda point: point.threshold) if clean else None

    def to_dict(self) -> dict:
        best = self.best_f1
        leak = self.zero_leak
        return {
            "cases": self.cases,
            "supported": self.supported,
            "unsupported": self.unsupported,
            "best_f1_threshold": best.threshold if best else None,
            "zero_leak_threshold": leak.threshold if leak else None,
            "points": [point.to_dict() for point in self.points],
        }

    def to_markdown(self) -> str:
        lines = [
            "## Refusal threshold calibration",
            "",
            f"Cases: {self.cases} ({self.supported} supported, "
            f"{self.unsupported} unsupported).",
            "",
            "| threshold | precision | recall | f1 | unsupported answered |",
            "| --- | --- | --- | --- | --- |",
        ]
        for point in self.points:

            def fmt(value: float | None) -> str:
                return "n/a" if value is None else f"{value:.3f}"

            lines.append(
                f"| {point.threshold:.3f} | {fmt(point.precision)} | "
                f"{fmt(point.recall)} | {fmt(point.f1)} | "
                f"{point.answered_unsupported} |"
            )
        return "\n".join(lines) + "\n"


def _case_pair(case: Any) -> tuple[float, bool]:
    if isinstance(case, Mapping):
        score = case.get("score", case.get("sufficiency"))
        supported = case.get("supported", case.get("answerable"))
    elif isinstance(case, Sequence) and not isinstance(case, str | bytes) and len(case) == 2:
        score, supported = case
    else:
        score = getattr(case, "score", getattr(case, "sufficiency", None))
        supported = getattr(case, "supported", getattr(case, "answerable", None))
    if isinstance(score, bool) or not isinstance(score, int | float):
        raise ValueError("each case needs a numeric sufficiency score")
    value = float(score)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError("sufficiency scores must be finite and within [0, 1]")
    if not isinstance(supported, bool):
        raise ValueError("each case needs a boolean supported label")
    return value, supported


def calibrate_refusal_threshold(
    cases: Iterable[Any],
    *,
    thresholds: Iterable[float] | None = None,
) -> CalibrationReport:
    """Sweep answer thresholds over labeled sufficiency cases.

    A case is answered when its score is at or above the threshold.
    Default thresholds are every distinct score plus one step above
    the maximum, which is the refuse everything point.
    """
    pairs = [_case_pair(case) for case in cases]
    if thresholds is None:
        distinct = sorted({score for score, _ in pairs})
        candidates = [*distinct, min(1.0, distinct[-1] + 0.001 if distinct else 1.0)]
        if not pairs:
            candidates = [0.0, 1.0]
    else:
        candidates = sorted({float(t) for t in thresholds})
        if any(not math.isfinite(t) or not 0.0 <= t <= 1.0 for t in candidates):
            raise ValueError("thresholds must be finite and within [0, 1]")
        if not candidates:
            raise ValueError("at least one threshold is required")

    points: list[ThresholdPoint] = []
    for threshold in candidates:
        answered_supported = sum(1 for s, ok in pairs if ok and s >= threshold)
        answered_unsupported = sum(1 for s, ok in pairs if not ok and s >= threshold)
        refused_supported = sum(1 for s, ok in pairs if ok and s < threshold)
        refused_unsupported = sum(1 for s, ok in pairs if not ok and s < threshold)
        points.append(
            ThresholdPoint(
                threshold,
                answered_supported,
                answered_unsupported,
                refused_supported,
                refused_unsupported,
            )
        )
    supported = sum(1 for _, ok in pairs if ok)
    return CalibrationReport(len(pairs), supported, len(pairs) - supported, tuple(points))
