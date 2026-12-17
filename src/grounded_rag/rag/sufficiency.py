"""Evidence sufficiency: should this answer ship, or should it refuse?

Retrieval strength and evidence sufficiency are different questions, and
conflating them causes two opposite failures:

- Strong retrieval, weak evidence. The top document scores well, but the
  drafted answer is mostly claims the cited documents do not support.
  A retrieval-only gate ships the surviving fragment as if the question
  were answered.
- Marginal retrieval, sufficient evidence. The top document barely clears
  the relevance floor, but every drafted claim is cited and supported.
  A retrieval-only gate with a higher floor would refuse a grounded answer.

So the pipeline makes two separate decisions:

1. Retrieval gate (before generation): does anything clear the relevance
   floor at all? ``RetrievalStrength`` reports the top score, the runner-up,
   their spread, and the margin by which the top score clears the floor,
   normalized to 0-1.
2. Sufficiency decision (after claim verification): a weighted score over
   the claim support rate (supported claims / drafted claims), citation
   coverage (claims carrying only valid citations / drafted claims), and
   the normalized retrieval margin. The answer ships only when at least
   one claim survived verification and the score meets the threshold.

The default threshold is a starting point, not a measured optimum.
``calibrate_sufficiency_threshold`` fits it on labeled outcomes (score,
should-answer pairs from human review or a judged set) by sweeping
candidate thresholds and keeping the one with the best F1, so the cutoff
can be set from data instead of taste.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from grounded_rag.rag.claim_verification import ClaimCheck
from grounded_rag.types import ScoredDoc

DEFAULT_SUFFICIENCY_THRESHOLD = 0.60


@dataclass(frozen=True)
class SufficiencyWeights:
    """Component weights for the sufficiency score. Must sum to 1."""

    claim_support: float = 0.60
    citation_coverage: float = 0.25
    retrieval_margin: float = 0.15

    def __post_init__(self) -> None:
        parts = (self.claim_support, self.citation_coverage, self.retrieval_margin)
        if any(w < 0.0 for w in parts):
            raise ValueError("Sufficiency weights must be non-negative.")
        if abs(sum(parts) - 1.0) > 1e-9:
            raise ValueError("Sufficiency weights must sum to 1.")


@dataclass(frozen=True)
class RetrievalStrength:
    """How strong retrieval was, independent of whether the answer ships."""

    top_score: float
    runner_up_score: float | None
    spread: float | None  # top - runner-up; None with fewer than two docs
    # Margin by which the top score clears the relevance floor, scaled so
    # the floor is 0 and a perfect score is 1. Clipped to 0-1.
    margin: float
    clears_floor: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "top_score": self.top_score,
            "runner_up_score": self.runner_up_score,
            "spread": self.spread,
            "margin": self.margin,
            "clears_floor": self.clears_floor,
        }


@dataclass(frozen=True)
class SufficiencyReport:
    """The sufficiency decision and every component that produced it."""

    score: float
    threshold: float
    sufficient: bool
    # sufficient | retrieval_below_floor | no_supported_claims |
    # below_sufficiency_threshold
    reason: str
    claim_support_rate: float
    citation_coverage: float
    retrieval: RetrievalStrength
    weights: SufficiencyWeights

    def as_dict(self) -> dict[str, Any]:
        return {
            "score": self.score,
            "threshold": self.threshold,
            "sufficient": self.sufficient,
            "reason": self.reason,
            "claim_support_rate": self.claim_support_rate,
            "citation_coverage": self.citation_coverage,
            "retrieval": self.retrieval.as_dict(),
            "weights": {
                "claim_support": self.weights.claim_support,
                "citation_coverage": self.weights.citation_coverage,
                "retrieval_margin": self.weights.retrieval_margin,
            },
        }


def retrieval_strength(docs: list[ScoredDoc], min_relevance: float) -> RetrievalStrength:
    """Summarize retrieval scores against the relevance floor."""
    if not docs:
        return RetrievalStrength(
            top_score=0.0, runner_up_score=None, spread=None, margin=0.0, clears_floor=False
        )
    scores = sorted((d.score for d in docs), reverse=True)
    top = scores[0]
    runner_up = scores[1] if len(scores) > 1 else None
    if min_relevance >= 1.0:
        margin = 1.0 if top >= min_relevance else 0.0
    else:
        margin = (top - min_relevance) / (1.0 - min_relevance)
    return RetrievalStrength(
        top_score=round(top, 4),
        runner_up_score=round(runner_up, 4) if runner_up is not None else None,
        spread=round(top - runner_up, 4) if runner_up is not None else None,
        margin=round(min(1.0, max(0.0, margin)), 4),
        clears_floor=top >= min_relevance,
    )


def estimate_sufficiency(
    docs: list[ScoredDoc],
    checks: list[ClaimCheck],
    *,
    min_relevance: float,
    threshold: float = DEFAULT_SUFFICIENCY_THRESHOLD,
    weights: SufficiencyWeights | None = None,
) -> SufficiencyReport:
    """Decide whether the verified answer has sufficient evidence to ship.

    ``checks`` is empty when the retrieval gate refused before generation;
    the report then carries zero support and coverage with reason
    ``retrieval_below_floor``. A report can also refuse after generation:
    no supported claims, or a score below ``threshold`` even though some
    claims survived. The retrieval margin alone can never carry an answer:
    at the default weights it contributes at most 0.15 of the score.
    """
    if not 0.0 < threshold <= 1.0:
        raise ValueError("Sufficiency threshold must be in (0, 1].")
    w = weights or SufficiencyWeights()
    retrieval = retrieval_strength(docs, min_relevance)

    total = len(checks)
    supported = sum(1 for c in checks if c.supported)
    cited = sum(1 for c in checks if c.reason not in ("uncited", "invalid_citation"))
    support_rate = supported / total if total else 0.0
    coverage = cited / total if total else 0.0

    score = round(
        w.claim_support * support_rate
        + w.citation_coverage * coverage
        + w.retrieval_margin * retrieval.margin,
        4,
    )

    if not retrieval.clears_floor:
        sufficient, reason = False, "retrieval_below_floor"
    elif supported == 0:
        sufficient, reason = False, "no_supported_claims"
    elif score < threshold:
        sufficient, reason = False, "below_sufficiency_threshold"
    else:
        sufficient, reason = True, "sufficient"

    return SufficiencyReport(
        score=score,
        threshold=threshold,
        sufficient=sufficient,
        reason=reason,
        claim_support_rate=round(support_rate, 4),
        citation_coverage=round(coverage, 4),
        retrieval=retrieval,
        weights=w,
    )


@dataclass(frozen=True)
class ThresholdCalibration:
    """A fitted sufficiency threshold and its confusion counts."""

    threshold: float
    precision: float
    recall: float
    f1: float
    true_positives: int
    false_positives: int
    false_negatives: int
    true_negatives: int


def calibrate_sufficiency_threshold(
    samples: Sequence[tuple[float, bool]],
) -> ThresholdCalibration:
    """Fit the threshold on labeled (sufficiency score, should-answer) pairs.

    Sweeps every observed score as a candidate threshold (predict answer
    when score >= threshold) and keeps the candidate with the best F1.
    Ties break toward higher precision, then toward the lower threshold,
    so equal-F1 fits refuse less. Both classes must be present; a set with
    only answerable or only refuse cases cannot locate a cutoff.
    """
    if not samples:
        raise ValueError("Calibration needs at least one labeled sample.")
    if any(not 0.0 <= score <= 1.0 for score, _ in samples):
        raise ValueError("Sufficiency scores must be in [0, 1].")
    positives = sum(1 for _, should_answer in samples if should_answer)
    if positives == 0 or positives == len(samples):
        raise ValueError("Calibration needs both answerable and refuse samples.")

    best: ThresholdCalibration | None = None
    for candidate in sorted({score for score, _ in samples}):
        tp = sum(1 for s, y in samples if s >= candidate and y)
        fp = sum(1 for s, y in samples if s >= candidate and not y)
        fn = positives - tp
        tn = len(samples) - positives - fp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / positives
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        result = ThresholdCalibration(
            threshold=round(candidate, 4),
            precision=round(precision, 4),
            recall=round(recall, 4),
            f1=round(f1, 4),
            true_positives=tp,
            false_positives=fp,
            false_negatives=fn,
            true_negatives=tn,
        )
        if best is None or (result.f1, result.precision, -result.threshold) > (
            best.f1,
            best.precision,
            -best.threshold,
        ):
            best = result
    assert best is not None  # samples is non-empty, so the sweep ran
    return best
