from __future__ import annotations

from collections.abc import Iterator

from grounded_rag.config import AppConfig
from grounded_rag.llm.base import ContextDoc
from grounded_rag.rag.claim_verification import verify_answer
from grounded_rag.rag.pipeline import RAGPipeline
from grounded_rag.retrieval.retriever import HybridRetriever

_CONTEXTS = [
    ContextDoc(
        index=1,
        doc_id="d1",
        title="Vitamin D and respiratory infections",
        text=(
            "Vitamin D supplementation reduces the risk of acute respiratory "
            "infections in deficient adults. The trial enrolled 1200 adults."
        ),
        score=0.9,
    ),
    ContextDoc(
        index=2,
        doc_id="d2",
        title="Statins and cholesterol",
        text="Statins lower LDL cholesterol and reduce major cardiovascular events.",
        score=0.8,
    ),
]


def test_supported_claim_survives() -> None:
    result = verify_answer(
        "Vitamin D supplementation reduces respiratory infection risk [1].", _CONTEXTS
    )
    assert result.answer.startswith("Vitamin D")
    assert result.checks[0].supported
    assert result.checks[0].reason == "supported"
    assert result.kept_citations == [1]
    assert not result.revised


def test_claim_citing_wrong_document_is_dropped() -> None:
    result = verify_answer(
        "Statins lower LDL cholesterol [2]. "
        "Vitamin D supplementation cures diabetes in children [2].",
        _CONTEXTS,
    )
    assert "Statins" in result.answer
    assert "diabetes" not in result.answer
    assert result.revised
    assert result.dropped[0].reason == "low_overlap"


def test_uncited_and_invalid_claims_are_dropped() -> None:
    result = verify_answer(
        "Exercise improves mood. Statins lower LDL cholesterol [9]. "
        "Statins reduce cardiovascular events [2].",
        _CONTEXTS,
    )
    reasons = [c.reason for c in result.dropped]
    assert reasons == ["uncited", "invalid_citation"]
    assert result.kept_citations == [2]


def test_number_mismatch_is_dropped_even_with_overlap() -> None:
    result = verify_answer("The trial enrolled 4500 adults [1].", _CONTEXTS)
    assert result.answer == ""
    assert result.dropped[0].reason == "number_mismatch"


def test_matching_number_survives() -> None:
    result = verify_answer("The trial enrolled 1,200 adults [1].", _CONTEXTS)
    assert result.checks[0].supported


def test_added_negation_is_dropped() -> None:
    result = verify_answer(
        "Vitamin D supplementation does not reduce respiratory infections [1].",
        _CONTEXTS,
    )
    assert result.answer == ""
    assert result.dropped[0].reason == "negation_mismatch"


def test_threshold_is_configurable() -> None:
    answer = "Supplementation helps deficient adults [1]."
    strict = verify_answer(answer, _CONTEXTS, threshold=0.9)
    loose = verify_answer(answer, _CONTEXTS, threshold=0.3)
    assert not strict.checks[0].supported
    assert loose.checks[0].supported


class _MixedLLM:
    """One supported sentence, one invented sentence citing a real doc."""

    def answer(self, question: str, contexts: list[ContextDoc]) -> str:
        return (
            "Vitamin D supplementation reduces the risk of acute respiratory "
            "infections in deficient adults [1]. "
            "Vitamin D supplementation reverses aging in every patient [1]."
        )

    def stream(self, question: str, contexts: list[ContextDoc]) -> Iterator[str]:
        yield self.answer(question, contexts)


class _InventedLLM:
    def answer(self, question: str, contexts: list[ContextDoc]) -> str:
        return "Vitamin D supplementation reverses aging in every patient [1]."

    def stream(self, question: str, contexts: list[ContextDoc]) -> Iterator[str]:
        yield self.answer(question, contexts)


def test_pipeline_drops_unsupported_sentence(retriever: HybridRetriever, config: AppConfig) -> None:
    pipeline = RAGPipeline(retriever, _MixedLLM(), config)
    result = pipeline.answer("vitamin D respiratory infection supplementation")
    assert result.sufficient
    assert "aging" not in result.answer
    assert result.revised
    assert result.dropped_claims == 1
    assert result.citations == [1]


def test_pipeline_refuses_when_no_claim_survives(
    retriever: HybridRetriever, config: AppConfig
) -> None:
    pipeline = RAGPipeline(retriever, _InventedLLM(), config)
    result = pipeline.answer("vitamin D respiratory infection supplementation")
    assert not result.sufficient
    assert "sufficient evidence" in result.answer.lower()
    assert result.citations == []
    assert result.dropped_claims == 1


def test_stream_never_emits_unsupported_claim(
    retriever: HybridRetriever, config: AppConfig
) -> None:
    pipeline = RAGPipeline(retriever, _MixedLLM(), config)
    events = list(pipeline.stream_events("vitamin D respiratory infection supplementation"))
    streamed = "".join(e["text"] for e in events if e["type"] == "token")
    assert "aging" not in streamed
    done = events[-1]
    assert done["type"] == "done"
    assert done["sufficient"] is True
    assert done["dropped_claims"] == 1
    assert done["revised"] is True
    assert len(done["claim_checks"]) == 2
