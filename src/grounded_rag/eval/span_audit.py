"""Evidence span audit over a batch of verified answers.

Claim verification keeps or drops each sentence, and evidence span
localization finds the best supporting sentence inside each cited
document. Per answer that is enough to debug one reply. Across an eval
set the questions change: how much of a typical claim does its best span
actually cover, how many supported claims rest on a strong span rather
than a thin one, and where do number and negation disagreements pile up.

This module folds the claim checks of many answers into that view:

- a coverage distribution over each claim best span, in fixed buckets,
  with claims that have no span counted apart so they cannot hide inside
  the lowest bucket;
- the share of supported claims whose best span clears a strong
  coverage threshold;
- number and negation mismatch counts, both at claim level (the
  verification reason) and at span level (the best span disagrees even
  when another cited document carried the claim);
- the weakest claims, weakest best span first, so a reader starts where
  support is thinnest.

Shares with an empty denominator are ``None``, never a made-up zero: an
eval set with no supported claims has no strong span share, and printing
0% would read as a finding instead of missing data. Coverage stays a
lexical measure, so a strong span is evidence worth inspecting, not a
proof that the claim follows from it.
"""

from __future__ import annotations

import statistics
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from grounded_rag.rag.claim_verification import ClaimCheck, Verification

# Bucket edges over best span coverage. The last bucket includes 1.0.
_BUCKET_EDGES: tuple[tuple[float, float], ...] = (
    (0.0, 0.25),
    (0.25, 0.5),
    (0.5, 0.75),
    (0.75, 0.9),
    (0.9, 1.0),
)

DEFAULT_STRONG_THRESHOLD = 0.75
DEFAULT_WEAKEST_LIMIT = 5


@dataclass(frozen=True)
class CoverageBucket:
    """Claims whose best span coverage falls in one range."""

    lower: float
    upper: float
    count: int
    share: float | None  # share of claims with a span; None when none have one

    @property
    def label(self) -> str:
        closing = "]" if self.upper >= 1.0 else ")"
        return f"[{self.lower:.2f}, {self.upper:.2f}{closing}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "lower": self.lower,
            "upper": self.upper,
            "count": self.count,
            "share": self.share,
        }


@dataclass(frozen=True)
class WeakClaim:
    """One claim ranked by how thin its best supporting span is."""

    claim: str
    supported: bool
    reason: str
    support_score: float
    best_coverage: float | None  # None when the claim has no span at all
    citations: tuple[int, ...]
    missing_words: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim": self.claim,
            "supported": self.supported,
            "reason": self.reason,
            "support_score": self.support_score,
            "best_coverage": self.best_coverage,
            "citations": list(self.citations),
            "missing_words": list(self.missing_words),
        }


@dataclass(frozen=True)
class SpanAuditReport:
    """Span level support across a batch of answers."""

    total_answers: int
    total_claims: int
    supported_claims: int
    unsupported_claims: int
    claims_with_spans: int
    claims_without_spans: int
    total_spans: int
    strong_threshold: float
    supported_with_strong_span: int
    share_supported_with_strong_span: float | None
    mean_best_coverage: float | None
    median_best_coverage: float | None
    coverage_buckets: tuple[CoverageBucket, ...]
    number_mismatch_claims: int
    negation_mismatch_claims: int
    spans_missing_numbers: int
    spans_negation_mismatch: int
    weakest_claims: tuple[WeakClaim, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_answers": self.total_answers,
            "total_claims": self.total_claims,
            "supported_claims": self.supported_claims,
            "unsupported_claims": self.unsupported_claims,
            "claims_with_spans": self.claims_with_spans,
            "claims_without_spans": self.claims_without_spans,
            "total_spans": self.total_spans,
            "strong_threshold": self.strong_threshold,
            "supported_with_strong_span": self.supported_with_strong_span,
            "share_supported_with_strong_span": self.share_supported_with_strong_span,
            "mean_best_coverage": self.mean_best_coverage,
            "median_best_coverage": self.median_best_coverage,
            "coverage_buckets": [bucket.to_dict() for bucket in self.coverage_buckets],
            "number_mismatch_claims": self.number_mismatch_claims,
            "negation_mismatch_claims": self.negation_mismatch_claims,
            "spans_missing_numbers": self.spans_missing_numbers,
            "spans_negation_mismatch": self.spans_negation_mismatch,
            "weakest_claims": [claim.to_dict() for claim in self.weakest_claims],
        }

    def to_markdown(self) -> str:
        return render_markdown(self)


def _best_coverage(check: ClaimCheck) -> float | None:
    if not check.evidence_spans:
        return None
    return max(span.coverage for span in check.evidence_spans)


def _validate(checks: Sequence[ClaimCheck], strong_threshold: float, weakest_limit: int) -> None:
    if not 0.0 <= strong_threshold <= 1.0:
        raise ValueError("strong_threshold must be between 0.0 and 1.0")
    if isinstance(weakest_limit, bool) or weakest_limit < 0:
        raise ValueError("weakest_limit must be a non negative integer")
    for check in checks:
        for span in check.evidence_spans:
            if not 0.0 <= span.coverage <= 1.0:
                raise ValueError(f"span coverage out of range: {span.coverage}")


def _bucket_counts(best_coverages: Sequence[float]) -> tuple[CoverageBucket, ...]:
    counts = [0] * len(_BUCKET_EDGES)
    for coverage in best_coverages:
        for position, (lower, upper) in enumerate(_BUCKET_EDGES):
            if lower <= coverage < upper or (upper >= 1.0 and coverage == 1.0):
                counts[position] += 1
                break
    total = len(best_coverages)
    return tuple(
        CoverageBucket(
            lower=lower,
            upper=upper,
            count=count,
            share=round(count / total, 4) if total else None,
        )
        for (lower, upper), count in zip(_BUCKET_EDGES, counts, strict=True)
    )


def _weakest(checks: Sequence[ClaimCheck], limit: int) -> tuple[WeakClaim, ...]:
    def rank(check: ClaimCheck) -> tuple[float, float, str]:
        best = _best_coverage(check)
        # No span at all ranks below any span, then thinner coverage,
        # then lower support score, then claim text so ties are stable.
        return (-1.0 if best is None else best, check.support_score, check.claim)

    weakest = []
    for check in sorted(checks, key=rank)[:limit]:
        best_span = (
            max(check.evidence_spans, key=lambda span: span.coverage)
            if check.evidence_spans
            else None
        )
        weakest.append(
            WeakClaim(
                claim=check.claim,
                supported=check.supported,
                reason=check.reason,
                support_score=check.support_score,
                best_coverage=best_span.coverage if best_span else None,
                citations=tuple(check.citations),
                missing_words=best_span.missing_words if best_span else (),
            )
        )
    return tuple(weakest)


def audit_claim_checks(
    checks: Iterable[ClaimCheck],
    *,
    total_answers: int = 0,
    strong_threshold: float = DEFAULT_STRONG_THRESHOLD,
    weakest_limit: int = DEFAULT_WEAKEST_LIMIT,
) -> SpanAuditReport:
    """Aggregate span support over a flat sequence of claim checks."""
    materialized = list(checks)
    _validate(materialized, strong_threshold, weakest_limit)
    best_coverages = [
        coverage for check in materialized if (coverage := _best_coverage(check)) is not None
    ]
    supported = [check for check in materialized if check.supported]
    supported_strong = sum(
        1
        for check in supported
        if (best := _best_coverage(check)) is not None and best >= strong_threshold
    )
    spans = [span for check in materialized for span in check.evidence_spans]
    return SpanAuditReport(
        total_answers=total_answers,
        total_claims=len(materialized),
        supported_claims=len(supported),
        unsupported_claims=len(materialized) - len(supported),
        claims_with_spans=len(best_coverages),
        claims_without_spans=len(materialized) - len(best_coverages),
        total_spans=len(spans),
        strong_threshold=strong_threshold,
        supported_with_strong_span=supported_strong,
        share_supported_with_strong_span=(
            round(supported_strong / len(supported), 4) if supported else None
        ),
        mean_best_coverage=(round(statistics.fmean(best_coverages), 4) if best_coverages else None),
        median_best_coverage=(
            round(statistics.median(best_coverages), 4) if best_coverages else None
        ),
        coverage_buckets=_bucket_counts(best_coverages),
        number_mismatch_claims=sum(
            1 for check in materialized if check.reason == "number_mismatch"
        ),
        negation_mismatch_claims=sum(
            1 for check in materialized if check.reason == "negation_mismatch"
        ),
        spans_missing_numbers=sum(
            1 for span in spans if span.claim_numbers and not span.numbers_present
        ),
        spans_negation_mismatch=sum(1 for span in spans if not span.negation_matches),
        weakest_claims=_weakest(materialized, weakest_limit),
    )


def audit_evidence_spans(
    answers: Iterable[Verification | Sequence[ClaimCheck]],
    *,
    strong_threshold: float = DEFAULT_STRONG_THRESHOLD,
    weakest_limit: int = DEFAULT_WEAKEST_LIMIT,
) -> SpanAuditReport:
    """Aggregate span support across answers.

    Each answer is a ``Verification`` from claim verification or a plain
    sequence of its claim checks, whichever the eval run stored.
    """
    materialized = list(answers)
    checks: list[ClaimCheck] = []
    for answer in materialized:
        if isinstance(answer, Verification):
            checks.extend(answer.checks)
        else:
            checks.extend(answer)
    return audit_claim_checks(
        checks,
        total_answers=len(materialized),
        strong_threshold=strong_threshold,
        weakest_limit=weakest_limit,
    )


def _share_text(share: float | None) -> str:
    return "n/a" if share is None else f"{share:.1%}"


def _coverage_text(coverage: float | None) -> str:
    return "no span" if coverage is None else f"{coverage:.2f}"


def _escape_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ").strip()


def render_markdown(report: SpanAuditReport) -> str:
    """Render the audit as a short markdown report."""
    lines = [
        "## Evidence span audit",
        "",
        f"- Answers: {report.total_answers}",
        f"- Claims: {report.total_claims} "
        f"({report.supported_claims} supported, {report.unsupported_claims} unsupported)",
        f"- Claims with an evidence span: {report.claims_with_spans} "
        f"of {report.total_claims} ({report.total_spans} spans total)",
        f"- Supported claims with a strong span "
        f"(coverage at least {report.strong_threshold:.2f}): "
        f"{report.supported_with_strong_span} of {report.supported_claims} "
        f"({_share_text(report.share_supported_with_strong_span)})",
        f"- Mean best span coverage: {_coverage_text(report.mean_best_coverage)}; "
        f"median: {_coverage_text(report.median_best_coverage)}",
        f"- Number mismatches: {report.number_mismatch_claims} claims, "
        f"{report.spans_missing_numbers} spans missing claim numbers",
        f"- Negation mismatches: {report.negation_mismatch_claims} claims, "
        f"{report.spans_negation_mismatch} spans",
        "",
        "| Best span coverage | Claims | Share of claims with a span |",
        "| --- | ---: | ---: |",
    ]
    for bucket in report.coverage_buckets:
        lines.append(f"| {bucket.label} | {bucket.count} | {_share_text(bucket.share)} |")
    lines.append(f"| no span | {report.claims_without_spans} | n/a |")
    lines.extend(["", "### Weakest claims", ""])
    if not report.weakest_claims:
        lines.append("No claims to rank.")
    for claim in report.weakest_claims:
        lines.append(
            f"- [{_coverage_text(claim.best_coverage)}] {_escape_cell(claim.claim)} "
            f"({claim.reason})"
        )
    return "\n".join(lines) + "\n"


__all__ = [
    "DEFAULT_STRONG_THRESHOLD",
    "DEFAULT_WEAKEST_LIMIT",
    "CoverageBucket",
    "SpanAuditReport",
    "WeakClaim",
    "audit_claim_checks",
    "audit_evidence_spans",
    "render_markdown",
]
