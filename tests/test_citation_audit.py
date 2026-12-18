from __future__ import annotations

import json

import pytest

from grounded_rag.eval.citation_audit import AuditedAnswer, audit_citations
from grounded_rag.llm.base import ContextDoc
from grounded_rag.rag.claim_verification import ClaimCheck, verify_answer
from grounded_rag.rag.pipeline import RAGResult
from grounded_rag.types import ScoredDoc


def _check(citations: list[int], supported: bool, score: float, reason: str) -> ClaimCheck:
    return ClaimCheck("claim", citations, supported, score, reason)


def _batch() -> list[AuditedAnswer]:
    return [
        AuditedAnswer(
            "q1",
            refused=False,
            checks=(
                _check([1], True, 0.9, "supported"),
                _check([2], False, 0.1, "low_overlap"),
                _check([9], False, 0.0, "invalid_citation"),
                _check([], False, 0.0, "uncited"),
            ),
            n_contexts=2,
            should_refuse=False,
        ),
        AuditedAnswer(
            "q2",
            refused=True,
            checks=(
                _check([1], True, 0.8, "supported"),
                _check([2], False, 0.7, "number_mismatch"),
            ),
            n_contexts=2,
            should_refuse=False,
        ),
        AuditedAnswer("q3", refused=True, n_contexts=0, should_refuse=True),
        AuditedAnswer(
            "q4",
            refused=False,
            checks=(
                _check([1, 2], True, 1.0, "supported"),
                _check([2], False, 0.6, "negation_mismatch"),
            ),
            n_contexts=2,
            should_refuse=True,
        ),
        AuditedAnswer(
            "q5", refused=False, checks=(_check([1], True, 0.5, "supported"),), n_contexts=1
        ),
    ]


def test_headline_rates_hand_computed() -> None:
    report = audit_citations(_batch()[:4])
    assert (report.answers, report.claims) == (4, 8)
    assert (report.supported_claims, report.unsupported_claims) == (3, 5)
    assert report.unsupported_claim_rate == pytest.approx(5 / 8)
    assert report.citation_markers == 8
    assert report.invalid_citation_markers == 1
    assert report.invalid_citation_rate == pytest.approx(1 / 8)
    assert report.invalid_citation_claim_rate == pytest.approx(1 / 8)
    assert report.answers_with_invalid_citation_rate == pytest.approx(1 / 4)
    assert report.uncited_claim_rate == pytest.approx(1 / 8)
    assert report.mean_support_score == pytest.approx(4.1 / 8)
    assert report.reason_counts == {
        "supported": 3,
        "uncited": 1,
        "invalid_citation": 1,
        "low_overlap": 1,
        "number_mismatch": 1,
        "negation_mismatch": 1,
    }
    assert [row.unsupported_rate for row in report.rows] == [0.75, 0.5, None, 0.5]


def test_refusal_breakdown_and_labeled_precision() -> None:
    refusal = audit_citations(_batch()[:4]).refusal
    assert (refusal.refused, refusal.answered) == (2, 2)
    assert refusal.refusal_rate == pytest.approx(0.5)
    assert refusal.refused_no_claims == 1
    assert refusal.refused_no_supported == 0
    assert refusal.refused_with_supported == 1
    assert refusal.answered_with_dropped_claims == 2
    assert (refusal.labeled, refusal.true_refusals, refusal.false_refusals) == (4, 1, 1)
    assert (refusal.missed_refusals, refusal.true_answers) == (1, 1)
    assert refusal.precision == pytest.approx(0.5)
    assert refusal.recall == pytest.approx(0.5)
    assert refusal.f1 == pytest.approx(0.5)
    assert refusal.accuracy == pytest.approx(0.5)


def test_unlabeled_answers_do_not_invent_refusal_precision() -> None:
    report = audit_citations(_batch()[4:])
    assert report.refusal.labeled == 0
    assert report.refusal.precision is None
    assert report.refusal.recall is None
    assert report.refusal.f1 is None
    assert "needs should-refuse labels" in report.render_markdown()


def test_all_refused_before_generation_has_undefined_claim_rates() -> None:
    report = audit_citations([AuditedAnswer("q1", refused=True, n_contexts=0, should_refuse=True)])
    assert report.claims == 0
    assert report.unsupported_claim_rate is None
    assert report.invalid_citation_rate is None
    assert report.invalid_citation_claim_rate is None
    assert report.mean_support_score is None
    assert report.refusal.refused_no_claims == 1
    assert report.refusal.precision == pytest.approx(1.0)
    assert "n/a (0/0)" in report.render_markdown()


def test_no_predicted_or_actual_refusals_leaves_precision_undefined() -> None:
    report = audit_citations(
        [
            AuditedAnswer(
                "q1",
                refused=False,
                checks=(_check([1], True, 0.9, "supported"),),
                n_contexts=1,
                should_refuse=False,
            )
        ]
    )
    assert report.refusal.precision is None
    assert report.refusal.recall is None
    assert report.refusal.f1 is None
    assert report.refusal.accuracy == pytest.approx(1.0)


def test_missing_context_count_keeps_claim_rate_but_not_marker_rate() -> None:
    report = audit_citations(
        [
            AuditedAnswer(
                "q1",
                refused=False,
                checks=(
                    _check([1, 9], False, 0.0, "invalid_citation"),
                    _check([1], True, 0.9, "supported"),
                ),
            )
        ]
    )
    assert report.invalid_citation_claims == 1
    assert report.invalid_citation_claim_rate == pytest.approx(0.5)
    assert report.invalid_citation_markers is None
    assert report.invalid_citation_rate is None
    assert "n/a (n/a/3)" in report.render_markdown()


def test_zero_and_negative_citations_count_as_invalid_markers() -> None:
    report = audit_citations(
        [
            AuditedAnswer(
                "q1",
                refused=True,
                checks=(_check([0, -1, 2], False, 0.0, "invalid_citation"),),
                n_contexts=2,
            )
        ]
    )
    assert report.invalid_citation_markers == 2
    assert report.invalid_citation_rate == pytest.approx(2 / 3, abs=1e-4)
    assert report.refusal.refused_no_supported == 1


def test_unknown_drop_reason_is_preserved_after_known_reasons() -> None:
    report = audit_citations(
        [
            AuditedAnswer(
                "q1",
                refused=False,
                checks=(
                    _check([1], False, 0.2, "future_reason"),
                    _check([1], True, 0.9, "supported"),
                ),
                n_contexts=1,
            )
        ]
    )
    assert list(report.reason_counts) == ["supported", "future_reason"]
    assert report.unsupported_claim_rate == pytest.approx(0.5)


def test_from_result_uses_pipeline_checks_and_context_count() -> None:
    result = RAGResult(
        question="Does it help?",
        answer="It helps [1].",
        contexts=[ScoredDoc("d1", "Title", "Evidence.", 0.9)],
        sufficient=True,
        citations=[1],
        claim_checks=[
            _check([1], True, 0.9, "supported"),
            _check([4], False, 0.0, "invalid_citation"),
        ],
    )
    report = audit_citations([AuditedAnswer.from_result("q1", result, should_refuse=False)])
    assert report.invalid_citation_rate == pytest.approx(0.5)
    assert report.refusal.answered == 1


def test_from_verification_audits_real_verification_output() -> None:
    contexts = [
        ContextDoc(1, "d1", "Statins", "Statins lower LDL cholesterol.", 0.9),
    ]
    verification = verify_answer(
        "Statins lower LDL cholesterol [1]. Exercise improves mood. " "Statins cure insomnia [7].",
        contexts,
    )
    report = audit_citations(
        [
            AuditedAnswer.from_verification(
                "q1", verification, refused=False, n_contexts=len(contexts)
            )
        ]
    )
    assert report.claims == 3
    assert report.supported_claims == 1
    assert report.unsupported_claim_rate == pytest.approx(2 / 3, abs=1e-4)
    assert report.invalid_citation_rate == pytest.approx(0.5)
    assert report.uncited_claims == 1


def test_markdown_and_dict_are_complete_and_escaped() -> None:
    report = audit_citations(
        [
            AuditedAnswer(
                "q|1",
                refused=True,
                checks=(_check([3], False, 0.0, "invalid_citation"),),
                n_contexts=2,
                should_refuse=True,
            )
        ]
    )
    markdown = report.render_markdown()
    assert "## Citation audit" in markdown
    assert "| Unsupported claim rate | 100.0% (1/1) |" in markdown
    assert "| Invalid citation rate (per marker) | 100.0% (1/1) |" in markdown
    assert "Refusal precision on 1 labeled answers: precision 100.0%" in markdown
    assert "| q\\|1 | refused |" in markdown
    data = json.loads(json.dumps(report.to_dict()))
    assert data["refusal"]["precision"] == 1.0
    assert data["rows"][0]["qid"] == "q|1"


def test_invalid_inputs_raise() -> None:
    with pytest.raises(ValueError, match="at least one"):
        audit_citations([])
    with pytest.raises(ValueError, match="Duplicate"):
        audit_citations([AuditedAnswer("q1", refused=True), AuditedAnswer("q1", refused=False)])
    with pytest.raises(ValueError, match="inconsistent"):
        audit_citations(
            [AuditedAnswer("q1", refused=False, checks=(_check([1], True, 0.9, "uncited"),))]
        )
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        audit_citations(
            [AuditedAnswer("q1", refused=False, checks=(_check([1], True, 1.5, "supported"),))]
        )
    with pytest.raises(ValueError, match="negative"):
        audit_citations([AuditedAnswer("q1", refused=True, n_contexts=-1)])
