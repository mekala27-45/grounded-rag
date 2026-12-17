from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from grounded_rag.api.app import create_app
from grounded_rag.config import AppConfig
from grounded_rag.llm.base import ContextDoc
from grounded_rag.rag.claim_verification import ClaimCheck
from grounded_rag.rag.pipeline import RAGPipeline
from grounded_rag.rag.sufficiency import (
    SufficiencyWeights,
    calibrate_sufficiency_threshold,
    estimate_sufficiency,
    retrieval_strength,
)
from grounded_rag.retrieval.retriever import HybridRetriever
from grounded_rag.types import ScoredDoc


def _doc(score: float, doc_id: str = "d") -> ScoredDoc:
    return ScoredDoc(doc_id, "t", "x", score)


def _check(supported: bool, reason: str) -> ClaimCheck:
    return ClaimCheck(
        claim="claim",
        citations=[1] if reason != "uncited" else [],
        supported=supported,
        support_score=0.9 if supported else 0.1,
        reason=reason,
    )


def test_retrieval_strength_reports_margin_and_spread() -> None:
    strength = retrieval_strength([_doc(0.65, "a"), _doc(0.40, "b")], min_relevance=0.30)
    assert strength.top_score == 0.65
    assert strength.runner_up_score == 0.40
    assert strength.spread == 0.25
    # (0.65 - 0.30) / (1 - 0.30) = 0.5: halfway from the floor to perfect.
    assert strength.margin == 0.5
    assert strength.clears_floor


def test_retrieval_strength_empty_and_single_doc() -> None:
    empty = retrieval_strength([], min_relevance=0.30)
    assert empty.top_score == 0.0
    assert empty.runner_up_score is None
    assert empty.spread is None
    assert empty.margin == 0.0
    assert not empty.clears_floor

    single = retrieval_strength([_doc(0.20)], min_relevance=0.30)
    assert single.runner_up_score is None
    assert single.margin == 0.0  # below the floor clips to zero
    assert not single.clears_floor


def test_strong_retrieval_weak_support_refuses() -> None:
    # Top score is perfect, but only one of four drafted claims is supported.
    # Retrieval strength cannot carry the answer on its own.
    checks = [_check(True, "supported")] + [_check(False, "low_overlap")] * 3
    report = estimate_sufficiency([_doc(1.0)], checks, min_relevance=0.30)
    assert report.retrieval.margin == 1.0
    assert report.claim_support_rate == 0.25
    assert report.citation_coverage == 1.0
    assert report.score == 0.55  # 0.60*0.25 + 0.25*1.0 + 0.15*1.0
    assert not report.sufficient
    assert report.reason == "below_sufficiency_threshold"


def test_marginal_retrieval_full_support_answers() -> None:
    # Top score barely clears the floor, but every claim is cited and
    # supported, so the evidence is sufficient even though retrieval is weak.
    checks = [_check(True, "supported"), _check(True, "supported")]
    report = estimate_sufficiency([_doc(0.31), _doc(0.30, "b")], checks, min_relevance=0.30)
    assert report.retrieval.margin == pytest.approx(0.0143, abs=1e-4)
    assert report.claim_support_rate == 1.0
    assert report.citation_coverage == 1.0
    assert report.score >= 0.85
    assert report.sufficient
    assert report.reason == "sufficient"


def test_below_floor_refuses_before_generation() -> None:
    report = estimate_sufficiency([_doc(0.10)], [], min_relevance=0.30)
    assert not report.sufficient
    assert report.reason == "retrieval_below_floor"
    assert report.claim_support_rate == 0.0
    assert report.citation_coverage == 0.0
    assert report.score == 0.0


def test_no_supported_claims_refuses_even_when_cited() -> None:
    checks = [_check(False, "low_overlap"), _check(False, "number_mismatch")]
    report = estimate_sufficiency([_doc(0.95)], checks, min_relevance=0.30)
    assert report.citation_coverage == 1.0
    assert not report.sufficient
    assert report.reason == "no_supported_claims"


def test_uncited_and_invalid_claims_cut_coverage() -> None:
    checks = [
        _check(True, "supported"),
        _check(False, "uncited"),
        _check(False, "invalid_citation"),
        _check(True, "supported"),
    ]
    report = estimate_sufficiency([_doc(0.65)], checks, min_relevance=0.30)
    assert report.claim_support_rate == 0.5
    assert report.citation_coverage == 0.5
    # 0.60*0.5 + 0.25*0.5 + 0.15*0.5 = 0.50, under the default threshold.
    assert report.score == 0.50
    assert not report.sufficient
    assert report.reason == "below_sufficiency_threshold"


def test_weights_must_be_non_negative_and_sum_to_one() -> None:
    with pytest.raises(ValueError, match="sum to 1"):
        SufficiencyWeights(claim_support=0.5, citation_coverage=0.5, retrieval_margin=0.5)
    with pytest.raises(ValueError, match="non-negative"):
        SufficiencyWeights(claim_support=1.2, citation_coverage=-0.2, retrieval_margin=0.0)


def test_custom_weights_and_threshold() -> None:
    checks = [_check(True, "supported"), _check(False, "low_overlap")]
    weights = SufficiencyWeights(claim_support=0.8, citation_coverage=0.1, retrieval_margin=0.1)
    report = estimate_sufficiency(
        [_doc(1.0)], checks, min_relevance=0.30, threshold=0.65, weights=weights
    )
    # 0.8*0.5 + 0.1*1.0 + 0.1*1.0 = 0.60, under the stricter threshold.
    assert report.score == 0.60
    assert not report.sufficient
    with pytest.raises(ValueError, match="threshold"):
        estimate_sufficiency([_doc(1.0)], checks, min_relevance=0.30, threshold=0.0)


def test_calibrate_threshold_finds_separating_cutoff() -> None:
    samples = [(0.9, True), (0.8, True), (0.7, True), (0.4, False), (0.3, False), (0.2, False)]
    fitted = calibrate_sufficiency_threshold(samples)
    assert fitted.threshold == 0.7
    assert fitted.precision == 1.0
    assert fitted.recall == 1.0
    assert fitted.f1 == 1.0
    assert (fitted.true_positives, fitted.false_positives) == (3, 0)
    assert (fitted.false_negatives, fitted.true_negatives) == (0, 3)


def test_calibrate_threshold_trades_off_overlap() -> None:
    # One refuse case scores above one answerable case; no cutoff is perfect.
    samples = [(0.9, True), (0.6, True), (0.65, False), (0.3, False)]
    fitted = calibrate_sufficiency_threshold(samples)
    # 0.6 keeps both answerable (recall 1) at precision 2/3: F1 0.8, which
    # beats 0.9 (precision 1, recall 0.5, F1 0.667) and 0.65 (F1 0.5).
    assert fitted.threshold == 0.6
    assert fitted.f1 == 0.8
    assert fitted.false_positives == 1
    assert fitted.false_negatives == 0


def test_calibrate_threshold_rejects_unusable_samples() -> None:
    with pytest.raises(ValueError, match="at least one"):
        calibrate_sufficiency_threshold([])
    with pytest.raises(ValueError, match="both"):
        calibrate_sufficiency_threshold([(0.9, True), (0.8, True)])
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        calibrate_sufficiency_threshold([(1.5, True), (0.2, False)])


class _MostlyInventedLLM:
    """One supported sentence and three invented ones citing a real doc."""

    def answer(self, question: str, contexts: list[ContextDoc]) -> str:
        return (
            "Vitamin D supplementation reduces the risk of acute respiratory "
            "infections in deficient adults [1]. "
            "Aging reverses completely in every patient [1]. "
            "Eyesight returns overnight for all users [1]. "
            "Athletic performance doubles within a week [1]."
        )

    def stream(self, question: str, contexts: list[ContextDoc]) -> Iterator[str]:
        yield self.answer(question, contexts)


def test_pipeline_refuses_when_sufficiency_below_threshold(
    retriever: HybridRetriever, config: AppConfig
) -> None:
    pipeline = RAGPipeline(retriever, _MostlyInventedLLM(), config)
    result = pipeline.answer("vitamin D respiratory infection supplementation")
    # One claim survives verification, but support rate 1/4 keeps the
    # sufficiency score under the threshold, so the answer is refused.
    assert not result.sufficient
    assert "sufficient evidence" in result.answer.lower()
    assert result.citations == []
    assert result.dropped_claims == 3
    assert result.sufficiency is not None
    assert result.sufficiency.reason == "below_sufficiency_threshold"
    assert result.sufficiency.claim_support_rate == 0.25
    assert result.sufficiency.retrieval.clears_floor


def test_pipeline_reports_sufficiency_on_answer_and_refusal(
    pipeline: RAGPipeline,
) -> None:
    answered = pipeline.answer("vitamin D respiratory infection supplementation")
    assert answered.sufficient
    assert answered.sufficiency is not None
    assert answered.sufficiency.sufficient
    assert answered.sufficiency.reason == "sufficient"
    assert answered.sufficiency.score >= answered.sufficiency.threshold

    refused = pipeline.answer("quantum entanglement teleportation photons qubits")
    assert not refused.sufficient
    assert refused.sufficiency is not None
    assert refused.sufficiency.reason == "retrieval_below_floor"
    assert not refused.sufficiency.retrieval.clears_floor


def test_stream_done_event_carries_sufficiency(pipeline: RAGPipeline) -> None:
    events = list(pipeline.stream_events("statins cholesterol cardiovascular"))
    done = events[-1]
    assert done["type"] == "done"
    assert done["sufficient"] is True
    assert done["sufficiency"]["reason"] == "sufficient"
    assert done["sufficiency"]["retrieval"]["clears_floor"] is True

    refused = list(pipeline.stream_events("quantum entanglement teleportation photons qubits"))
    done = refused[-1]
    assert done["sufficient"] is False
    assert done["sufficiency"]["reason"] == "retrieval_below_floor"


def test_api_response_carries_sufficiency(pipeline: RAGPipeline) -> None:
    app = create_app()
    app.state.pipeline = pipeline
    client = TestClient(app)
    resp = client.post("/query", json={"question": "vitamin D respiratory infection"})
    assert resp.status_code == 200
    sufficiency = resp.json()["sufficiency"]
    assert sufficiency["sufficient"] is True
    assert sufficiency["reason"] == "sufficient"
    assert sufficiency["claim_support_rate"] > 0.0
    assert sufficiency["retrieval"]["clears_floor"] is True
    assert sufficiency["weights"] == {
        "claim_support": 0.6,
        "citation_coverage": 0.25,
        "retrieval_margin": 0.15,
    }
