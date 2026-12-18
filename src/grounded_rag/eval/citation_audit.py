"""Citation audit over a batch of evaluated answers.

Claim verification already decides, per answer, which drafted sentences
survive and why the rest were dropped. One answer at a time does not show
whether those drops are rare accidents or a pattern. This module folds the
verification output of a whole eval set into the rates a reader needs:

- invalid citation rate: citation markers pointing outside the packed
  context list, per marker and per claim, plus the share of answers that
  contain at least one;
- unsupported claim rate: drafted claims verification dropped, overall and
  split by drop reason (uncited, invalid citation, low overlap, number or
  negation mismatch);
- refusal summary: how often the pipeline refused, what the refusals
  looked like (no claims drafted, no claim supported, or supported claims
  held back by the sufficiency gate), and, when the eval set carries
  should-refuse labels, refusal precision, recall, F1, and accuracy.

Rates with an empty denominator are ``None``, never a made-up zero: an eval
set where every answer refused before generation has no unsupported claim
rate, and reporting 0% would read as a clean bill of health. The same rule
applies to refusal precision without labels. Unlabeled refusals still get
the breakdown above, but precision needs ground truth, so it stays ``None``
until labels are supplied.

The audit reads existing verification outputs only. It never re-runs
retrieval or generation, so it can score a stored eval run as long as each
answer kept its claim checks and its packed context count.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING

from grounded_rag.rag.claim_verification import ClaimCheck, Verification

if TYPE_CHECKING:
    from grounded_rag.rag.pipeline import RAGResult

# Drop reasons claim verification emits, in report order. Unknown reasons
# from a future verifier are kept and reported after these, not dropped.
_KNOWN_REASONS = (
    "supported",
    "uncited",
    "invalid_citation",
    "low_overlap",
    "number_mismatch",
    "negation_mismatch",
)


@dataclass(frozen=True)
class AuditedAnswer:
    """One eval answer and the verification output it already produced.

    ``n_contexts`` is the packed context count the citations index into.
    Leave it ``None`` only when that count was not stored: claim-level
    invalid rates still come from the check reasons, but the per-marker
    invalid rate becomes ``None`` whenever a claim cites a mix that cannot
    be split into valid and invalid markers. ``should_refuse`` is the
    ground-truth label for refusal precision; leave it ``None`` for
    unlabeled answers.
    """

    qid: str
    refused: bool
    checks: tuple[ClaimCheck, ...] = ()
    n_contexts: int | None = None
    should_refuse: bool | None = None

    @classmethod
    def from_result(
        cls, qid: str, result: RAGResult, *, should_refuse: bool | None = None
    ) -> AuditedAnswer:
        """Adapt a pipeline result, keeping its checks and context count."""
        return cls(
            qid=qid,
            refused=not result.sufficient,
            checks=tuple(result.claim_checks),
            n_contexts=len(result.contexts),
            should_refuse=should_refuse,
        )

    @classmethod
    def from_verification(
        cls,
        qid: str,
        verification: Verification,
        *,
        refused: bool,
        n_contexts: int | None = None,
        should_refuse: bool | None = None,
    ) -> AuditedAnswer:
        """Adapt a bare verification when no full pipeline result was kept."""
        return cls(
            qid=qid,
            refused=refused,
            checks=tuple(verification.checks),
            n_contexts=n_contexts,
            should_refuse=should_refuse,
        )


@dataclass(frozen=True)
class RefusalSummary:
    """Refusal counts, their shape, and labeled precision when available."""

    refused: int
    answered: int
    refusal_rate: float
    # Refusals split by what verification saw before the decision.
    refused_no_claims: int  # retrieval gate: nothing was drafted
    refused_no_supported: int  # drafted, but every claim was dropped
    refused_with_supported: int  # supported claims held by sufficiency
    answered_with_dropped_claims: int
    # Labeled subset only. Precision is the share of refusals that should
    # have refused; recall is the share of should-refuse cases caught.
    labeled: int
    true_refusals: int
    false_refusals: int
    missed_refusals: int
    true_answers: int
    precision: float | None
    recall: float | None
    f1: float | None
    accuracy: float | None


@dataclass(frozen=True)
class AnswerAuditRow:
    """Per-answer counts behind the aggregate rates."""

    qid: str
    refused: bool
    claims: int
    supported: int
    unsupported: int
    invalid_citation_claims: int
    unsupported_rate: float | None


@dataclass(frozen=True)
class CitationAuditReport:
    """Aggregate citation and claim quality over one eval batch."""

    answers: int
    claims: int
    supported_claims: int
    unsupported_claims: int
    unsupported_claim_rate: float | None
    reason_counts: dict[str, int]
    citation_markers: int
    invalid_citation_markers: int | None
    invalid_citation_rate: float | None
    invalid_citation_claims: int
    invalid_citation_claim_rate: float | None
    answers_with_invalid_citations: int
    answers_with_invalid_citation_rate: float
    uncited_claims: int
    uncited_claim_rate: float | None
    mean_support_score: float | None
    refusal: RefusalSummary
    rows: list[AnswerAuditRow] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    def render_markdown(self) -> str:
        """A paste-ready audit: headline rates, reasons, refusals, rows."""
        lines = [
            "## Citation audit",
            "",
            f"{self.answers} answers, {self.claims} drafted claims, "
            f"{self.citation_markers} citation markers.",
            "",
            "| Metric | Value |",
            "|---|---:|",
            f"| Unsupported claim rate | {_pct(self.unsupported_claim_rate)} "
            f"({self.unsupported_claims}/{self.claims}) |",
            f"| Invalid citation rate (per marker) | {_pct(self.invalid_citation_rate)} "
            f"({_count(self.invalid_citation_markers)}/{self.citation_markers}) |",
            f"| Claims with an invalid citation | "
            f"{_pct(self.invalid_citation_claim_rate)} "
            f"({self.invalid_citation_claims}/{self.claims}) |",
            f"| Answers with an invalid citation | "
            f"{_pct(self.answers_with_invalid_citation_rate)} "
            f"({self.answers_with_invalid_citations}/{self.answers}) |",
            f"| Uncited claim rate | {_pct(self.uncited_claim_rate)} "
            f"({self.uncited_claims}/{self.claims}) |",
            f"| Mean claim support score | {_score(self.mean_support_score)} |",
            f"| Refusal rate | {_pct(self.refusal.refusal_rate)} "
            f"({self.refusal.refused}/{self.answers}) |",
            "",
            "### Claim outcomes by reason",
            "",
            "| Reason | Claims | Share of drafted |",
            "|---|---:|---:|",
        ]
        for reason, count in self.reason_counts.items():
            share = count / self.claims if self.claims else None
            lines.append(f"| {reason} | {count} | {_pct(share)} |")
        lines += [
            "",
            "### Refusals",
            "",
            "| Outcome | Answers |",
            "|---|---:|",
            f"| Answered | {self.refusal.answered} |",
            f"| Answered after dropping claims | " f"{self.refusal.answered_with_dropped_claims} |",
            f"| Refused, no claims drafted | {self.refusal.refused_no_claims} |",
            f"| Refused, no supported claims | {self.refusal.refused_no_supported} |",
            f"| Refused with supported claims held back | "
            f"{self.refusal.refused_with_supported} |",
            "",
        ]
        if self.refusal.labeled:
            lines += [
                f"Refusal precision on {self.refusal.labeled} labeled answers: "
                f"precision {_pct(self.refusal.precision)}, "
                f"recall {_pct(self.refusal.recall)}, "
                f"F1 {_score(self.refusal.f1)}, "
                f"accuracy {_pct(self.refusal.accuracy)} "
                f"({self.refusal.true_refusals} true refusals, "
                f"{self.refusal.false_refusals} false refusals, "
                f"{self.refusal.missed_refusals} missed refusals, "
                f"{self.refusal.true_answers} true answers).",
                "",
            ]
        else:
            lines += [
                "Refusal precision needs should-refuse labels; none were "
                "supplied, so only the refusal breakdown above is reported.",
                "",
            ]
        lines += [
            "### Per answer",
            "",
            "| Question | Outcome | Claims | Supported | Unsupported | "
            "Invalid-citation claims | Unsupported rate |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for row in self.rows:
            outcome = "refused" if row.refused else "answered"
            lines.append(
                f"| {_cell(row.qid)} | {outcome} | {row.claims} | {row.supported} "
                f"| {row.unsupported} | {row.invalid_citation_claims} "
                f"| {_pct(row.unsupported_rate)} |"
            )
        return "\n".join(lines)


def _pct(rate: float | None) -> str:
    return "n/a" if rate is None else f"{rate:.1%}"


def _score(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def _count(value: int | None) -> str:
    return "n/a" if value is None else str(value)


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def _rate(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 4) if denominator else None


def _validate(answers: Sequence[AuditedAnswer]) -> None:
    if not answers:
        raise ValueError("Citation audit needs at least one eval answer.")
    seen: set[str] = set()
    for answer in answers:
        if not answer.qid.strip():
            raise ValueError("Every audited answer needs a qid.")
        if answer.qid in seen:
            raise ValueError(f"Duplicate audited answer id {answer.qid!r}.")
        seen.add(answer.qid)
        if answer.n_contexts is not None and answer.n_contexts < 0:
            raise ValueError(f"n_contexts for {answer.qid!r} cannot be negative.")
        for check in answer.checks:
            if check.supported != (check.reason == "supported"):
                raise ValueError(
                    f"Claim check for {answer.qid!r} is inconsistent: "
                    f"supported={check.supported} with reason {check.reason!r}."
                )
            if not math.isfinite(check.support_score) or not 0.0 <= check.support_score <= 1.0:
                raise ValueError(
                    f"Support score for {answer.qid!r} must be in [0, 1], "
                    f"got {check.support_score!r}."
                )
            if any(isinstance(c, bool) or not isinstance(c, int) for c in check.citations):
                raise ValueError(f"Citations for {answer.qid!r} must be integers.")


def _invalid_markers(answer: AuditedAnswer, check: ClaimCheck) -> int | None:
    """Invalid markers in one claim, or None when they cannot be split."""
    markers = set(check.citations)
    if answer.n_contexts is not None:
        return sum(1 for c in markers if c < 1 or c > answer.n_contexts)
    if check.reason != "invalid_citation":
        return 0
    # At least one marker is invalid, but without the context count the
    # valid and invalid markers in this claim cannot be told apart.
    return None


def audit_citations(answers: Sequence[AuditedAnswer]) -> CitationAuditReport:
    """Fold per-answer verification output into batch citation rates.

    A claim counts as unsupported when verification dropped it, whatever
    the reason. A citation marker is one distinct cited index within one
    claim, matching how claim checks record citations. Refusal precision
    uses only answers carrying a should-refuse label.
    """
    _validate(answers)

    claims = supported = invalid_claims = uncited = 0
    markers = 0
    invalid_markers: int | None = 0
    answers_with_invalid = 0
    support_total = 0.0
    reasons: Counter[str] = Counter()
    rows: list[AnswerAuditRow] = []

    refused = refused_no_claims = refused_no_supported = refused_with_supported = 0
    answered_with_dropped = 0
    labeled = true_refusals = false_refusals = missed_refusals = true_answers = 0

    for answer in answers:
        answer_supported = sum(1 for c in answer.checks if c.supported)
        answer_invalid_claims = 0
        for check in answer.checks:
            claims += 1
            reasons[check.reason] += 1
            support_total += check.support_score
            markers += len(set(check.citations))
            claim_invalid = _invalid_markers(answer, check)
            if claim_invalid is None:
                invalid_markers = None
                answer_invalid_claims += 1
            else:
                if invalid_markers is not None:
                    invalid_markers += claim_invalid
                if claim_invalid:
                    answer_invalid_claims += 1
            if check.supported:
                supported += 1
            if check.reason == "uncited":
                uncited += 1
        invalid_claims += answer_invalid_claims
        if answer_invalid_claims:
            answers_with_invalid += 1
        unsupported = len(answer.checks) - answer_supported
        rows.append(
            AnswerAuditRow(
                qid=answer.qid,
                refused=answer.refused,
                claims=len(answer.checks),
                supported=answer_supported,
                unsupported=unsupported,
                invalid_citation_claims=answer_invalid_claims,
                unsupported_rate=_rate(unsupported, len(answer.checks)),
            )
        )

        if answer.refused:
            refused += 1
            if not answer.checks:
                refused_no_claims += 1
            elif answer_supported == 0:
                refused_no_supported += 1
            else:
                refused_with_supported += 1
        elif unsupported:
            answered_with_dropped += 1

        if answer.should_refuse is not None:
            labeled += 1
            if answer.refused and answer.should_refuse:
                true_refusals += 1
            elif answer.refused:
                false_refusals += 1
            elif answer.should_refuse:
                missed_refusals += 1
            else:
                true_answers += 1

    unsupported_claims = claims - supported
    precision = _rate(true_refusals, true_refusals + false_refusals)
    recall = _rate(true_refusals, true_refusals + missed_refusals)
    if precision is None or recall is None:
        f1 = None
    elif precision + recall == 0.0:
        f1 = 0.0
    else:
        f1 = round(2 * precision * recall / (precision + recall), 4)

    ordered_reasons = {reason: reasons[reason] for reason in _KNOWN_REASONS if reasons[reason]}
    ordered_reasons.update(
        {reason: count for reason, count in sorted(reasons.items()) if reason not in _KNOWN_REASONS}
    )

    return CitationAuditReport(
        answers=len(answers),
        claims=claims,
        supported_claims=supported,
        unsupported_claims=unsupported_claims,
        unsupported_claim_rate=_rate(unsupported_claims, claims),
        reason_counts=ordered_reasons,
        citation_markers=markers,
        invalid_citation_markers=invalid_markers,
        invalid_citation_rate=(
            _rate(invalid_markers, markers) if invalid_markers is not None else None
        ),
        invalid_citation_claims=invalid_claims,
        invalid_citation_claim_rate=_rate(invalid_claims, claims),
        answers_with_invalid_citations=answers_with_invalid,
        answers_with_invalid_citation_rate=round(answers_with_invalid / len(answers), 4),
        uncited_claims=uncited,
        uncited_claim_rate=_rate(uncited, claims),
        mean_support_score=round(support_total / claims, 4) if claims else None,
        refusal=RefusalSummary(
            refused=refused,
            answered=len(answers) - refused,
            refusal_rate=round(refused / len(answers), 4),
            refused_no_claims=refused_no_claims,
            refused_no_supported=refused_no_supported,
            refused_with_supported=refused_with_supported,
            answered_with_dropped_claims=answered_with_dropped,
            labeled=labeled,
            true_refusals=true_refusals,
            false_refusals=false_refusals,
            missed_refusals=missed_refusals,
            true_answers=true_answers,
            precision=precision,
            recall=recall,
            f1=f1,
            accuracy=_rate(true_refusals + true_answers, labeled),
        ),
        rows=rows,
    )
