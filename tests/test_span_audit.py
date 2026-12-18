from __future__ import annotations

import json

import pytest

from grounded_rag.eval.span_audit import (
    audit_claim_checks,
    audit_evidence_spans,
    render_markdown,
)
from grounded_rag.llm.base import ContextDoc
from grounded_rag.rag.claim_verification import ClaimCheck, Verification, verify_answer
from grounded_rag.rag.evidence_spans import EvidenceSpan


def _span(
    coverage: float,
    *,
    document_index: int = 1,
    claim_numbers: tuple[str, ...] = (),
    numbers_present: bool = True,
    claim_has_negation: bool = False,
    negation_present: bool = False,
    missing_words: tuple[str, ...] = (),
) -> EvidenceSpan:
    return EvidenceSpan(
        document_index=document_index,
        sentence_index=0,
        start=0,
        end=10,
        text="0123456789",
        coverage=coverage,
        matched_words=(),
        missing_words=missing_words,
        claim_numbers=claim_numbers,
        span_numbers=(),
        numbers_present=numbers_present,
        claim_has_negation=claim_has_negation,
        negation_present=negation_present,
    )


def _check(
    claim: str,
    supported: bool,
    reason: str,
    spans: tuple[EvidenceSpan, ...] = (),
    score: float = 0.5,
) -> ClaimCheck:
    return ClaimCheck(claim, [1], supported, score, reason, spans)


def _answers() -> list[Verification]:
    first = Verification(
        answer="kept",
        checks=[
            _check("strong claim", True, "supported", (_span(0.95),), 0.95),
            _check("mid claim", True, "supported", (_span(0.6), _span(0.8, document_index=2)), 0.8),
            _check("thin claim", True, "supported", (_span(0.4),), 0.4),
            _check("uncited claim", False, "uncited", (), 0.0),
        ],
    )
    second = Verification(
        answer="",
        checks=[
            _check(
                "wrong number claim",
                False,
                "number_mismatch",
                (_span(0.9, claim_numbers=("42",), numbers_present=False),),
                0.9,
            ),
            _check(
                "flipped claim",
                False,
                "negation_mismatch",
                (_span(0.1, claim_has_negation=True, negation_present=False),),
                0.7,
            ),
        ],
    )
    return [first, second]


def test_empty_input_is_all_zeroes_with_no_shares() -> None:
    report = audit_evidence_spans([])
    assert report.total_answers == 0
    assert report.total_claims == 0
    assert report.share_supported_with_strong_span is None
    assert report.mean_best_coverage is None
    assert report.median_best_coverage is None
    assert [bucket.count for bucket in report.coverage_buckets] == [0, 0, 0, 0, 0]
    assert all(bucket.share is None for bucket in report.coverage_buckets)
    assert report.weakest_claims == ()
    assert "No claims to rank." in report.to_markdown()


def test_headline_counts_and_strong_share() -> None:
    report = audit_evidence_spans(_answers())
    assert report.total_answers == 2
    assert report.total_claims == 6
    assert report.supported_claims == 3
    assert report.unsupported_claims == 3
    assert report.claims_with_spans == 5
    assert report.claims_without_spans == 1
    assert report.total_spans == 6
    # Best coverages: 0.95 and 0.8 clear 0.75, 0.4 does not.
    assert report.supported_with_strong_span == 2
    assert report.share_supported_with_strong_span == round(2 / 3, 4)
    assert report.mean_best_coverage == round((0.95 + 0.8 + 0.4 + 0.9 + 0.1) / 5, 4)
    assert report.median_best_coverage == 0.8


def test_coverage_buckets_use_best_span_per_claim() -> None:
    report = audit_evidence_spans(_answers())
    # Best coverages 0.95, 0.8, 0.4, 0.9, 0.1 across the five buckets.
    assert [bucket.count for bucket in report.coverage_buckets] == [1, 1, 0, 1, 2]
    assert [bucket.share for bucket in report.coverage_buckets] == [0.2, 0.2, 0.0, 0.2, 0.4]
    assert report.coverage_buckets[-1].label == "[0.90, 1.00]"


def test_bucket_edges_and_full_coverage() -> None:
    checks = [
        _check("a", True, "supported", (_span(0.25),)),
        _check("b", True, "supported", (_span(0.75),)),
        _check("c", True, "supported", (_span(1.0),)),
        _check("d", True, "supported", (_span(0.0),)),
    ]
    report = audit_claim_checks(checks)
    assert [bucket.count for bucket in report.coverage_buckets] == [1, 1, 0, 1, 1]


def test_number_and_negation_mismatch_counts() -> None:
    report = audit_evidence_spans(_answers())
    assert report.number_mismatch_claims == 1
    assert report.negation_mismatch_claims == 1
    assert report.spans_missing_numbers == 1
    assert report.spans_negation_mismatch == 1


def test_span_level_mismatch_counts_even_when_claim_supported() -> None:
    checks = [
        _check(
            "kept by another document",
            True,
            "supported",
            (
                _span(0.9, claim_numbers=("7",), numbers_present=False),
                _span(0.85, document_index=2, claim_has_negation=True),
            ),
        )
    ]
    report = audit_claim_checks(checks)
    assert report.number_mismatch_claims == 0
    assert report.spans_missing_numbers == 1
    assert report.spans_negation_mismatch == 1


def test_weakest_claims_rank_no_span_first_then_coverage() -> None:
    report = audit_evidence_spans(_answers(), weakest_limit=3)
    assert [claim.claim for claim in report.weakest_claims] == [
        "uncited claim",
        "flipped claim",
        "thin claim",
    ]
    assert report.weakest_claims[0].best_coverage is None
    assert report.weakest_claims[1].best_coverage == 0.1
    assert audit_evidence_spans(_answers(), weakest_limit=0).weakest_claims == ()


def test_weakest_claim_carries_missing_words_of_best_span() -> None:
    checks = [
        _check(
            "partial claim",
            True,
            "supported",
            (
                _span(0.3, missing_words=("alpha", "beta")),
                _span(0.6, document_index=2, missing_words=("beta",)),
            ),
        )
    ]
    weakest = audit_claim_checks(checks).weakest_claims[0]
    assert weakest.best_coverage == 0.6
    assert weakest.missing_words == ("beta",)
    assert weakest.citations == (1,)


def test_no_supported_claims_means_no_strong_share() -> None:
    report = audit_claim_checks([_check("dropped", False, "low_overlap", (_span(0.9),))])
    assert report.supported_claims == 0
    assert report.supported_with_strong_span == 0
    assert report.share_supported_with_strong_span is None


def test_plain_check_sequences_and_custom_threshold() -> None:
    answers = [[_check("a", True, "supported", (_span(0.6),))], []]
    report = audit_evidence_spans(answers, strong_threshold=0.5)
    assert report.total_answers == 2
    assert report.total_claims == 1
    assert report.share_supported_with_strong_span == 1.0
    strict = audit_evidence_spans(answers, strong_threshold=0.9)
    assert strict.share_supported_with_strong_span == 0.0


def test_dict_and_markdown_rendering() -> None:
    report = audit_evidence_spans(_answers())
    payload = report.to_dict()
    assert json.loads(json.dumps(payload)) == payload
    assert payload["coverage_buckets"][0]["label"] == "[0.00, 0.25)"
    assert payload["weakest_claims"][0]["claim"] == "uncited claim"
    markdown = render_markdown(report)
    assert markdown == report.to_markdown()
    assert "## Evidence span audit" in markdown
    assert "| [0.90, 1.00] | 2 | 40.0% |" in markdown
    assert "| no span | 1 | n/a |" in markdown
    assert "- [no span] uncited claim (uncited)" in markdown


def test_invalid_inputs_raise() -> None:
    with pytest.raises(ValueError, match="strong_threshold"):
        audit_claim_checks([], strong_threshold=1.5)
    with pytest.raises(ValueError, match="weakest_limit"):
        audit_claim_checks([], weakest_limit=-1)
    with pytest.raises(ValueError, match="coverage out of range"):
        audit_claim_checks([_check("bad", True, "supported", (_span(1.2),))])


def test_real_verification_output_flows_through() -> None:
    contexts = [
        ContextDoc(
            index=1,
            doc_id="d1",
            title="Vitamin D",
            text="Vitamin D supplementation reduces respiratory infections in deficient adults.",
            score=1.0,
        )
    ]
    verification = verify_answer(
        "Vitamin D supplementation reduces respiratory infections [1].", contexts
    )
    report = audit_evidence_spans([verification])
    assert report.total_claims == 1
    assert report.supported_claims == 1
    assert report.claims_with_spans == 1
    assert report.mean_best_coverage is not None and report.mean_best_coverage > 0.5
