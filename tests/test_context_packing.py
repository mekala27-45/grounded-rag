"""Context packing: budget, redundancy, truncation, and the budget sweep."""

from __future__ import annotations

import pytest

from grounded_rag.config import AppConfig
from grounded_rag.llm.stub import StubLLM
from grounded_rag.rag.context_packing import (
    estimate_tokens,
    evaluate_budgets,
    pack_contexts,
)
from grounded_rag.rag.pipeline import RAGPipeline
from grounded_rag.retrieval.retriever import HybridRetriever
from grounded_rag.types import ScoredDoc


def _doc(doc_id: str, text: str, score: float, title: str = "T") -> ScoredDoc:
    return ScoredDoc(doc_id=doc_id, title=title, text=text, score=score)


def test_estimate_tokens_counts_words_and_punctuation() -> None:
    assert estimate_tokens("Vitamin D reduces risk.") == 5
    assert estimate_tokens("") == 0
    assert estimate_tokens("  spaced   out  ") == 2


def test_generous_budget_keeps_everything_in_rank_order() -> None:
    docs = [_doc("a", "alpha evidence here", 0.9), _doc("b", "beta evidence here", 0.8)]
    packed = pack_contexts(docs, token_budget=1000)
    assert [c.doc_id for c in packed.contexts] == ["a", "b"]
    assert [c.index for c in packed.contexts] == [1, 2]
    assert packed.dropped_doc_ids == []
    assert packed.tokens_used == packed.tokens_unpacked
    assert packed.savings_ratio == 0.0


def test_top_document_is_kept_and_truncated_at_sentence_boundary() -> None:
    first = "First sentence stays whole. " + "filler word " * 60 + "tail."
    docs = [_doc("a", first, 0.9), _doc("b", "short beta", 0.8)]
    packed = pack_contexts(docs, token_budget=40)
    assert packed.contexts[0].doc_id == "a"
    assert packed.contexts[0].text.startswith("First sentence stays whole.")
    assert packed.truncated_doc_ids == ["a"]
    assert packed.tokens_used <= 40


def test_near_duplicate_is_dropped_even_with_budget_to_spare() -> None:
    text = "statins lower ldl cholesterol and reduce cardiovascular events in adults"
    docs = [
        _doc("a", text, 0.9, title="Statins"),
        _doc("dup", text, 0.85, title="Statins"),
        _doc("b", "sleep improves memory consolidation overnight", 0.7, title="Sleep"),
    ]
    packed = pack_contexts(docs, token_budget=1000)
    assert [c.doc_id for c in packed.contexts] == ["a", "b"]
    assert packed.dropped_doc_ids == ["dup"]
    # Citation numbers stay contiguous after the drop.
    assert [c.index for c in packed.contexts] == [1, 2]


def test_density_prefers_short_relevant_over_long_weak() -> None:
    docs = [
        _doc("top", "top evidence sentence", 0.95),
        _doc("long", " ".join(f"word{i}" for i in range(80)), 0.40),
        _doc("short", "short strong evidence", 0.80),
    ]
    # Room for the top doc plus one more, not both.
    packed = pack_contexts(docs, token_budget=30)
    kept = [c.doc_id for c in packed.contexts]
    assert kept[0] == "top"
    assert "short" in kept
    assert "long" in packed.dropped_doc_ids
    assert packed.tokens_used <= 30
    assert packed.savings_ratio > 0.5


def test_empty_and_invalid_inputs() -> None:
    packed = pack_contexts([], token_budget=100)
    assert packed.contexts == []
    assert packed.tokens_used == 0
    with pytest.raises(ValueError, match="token_budget"):
        pack_contexts([_doc("a", "x", 0.5)], token_budget=0)
    with pytest.raises(ValueError, match="redundancy_threshold"):
        pack_contexts([_doc("a", "x", 0.5)], token_budget=10, redundancy_threshold=0.0)


def test_evaluate_budgets_measures_retained_relevant_recall() -> None:
    candidates = {
        "q1": [
            _doc("rel", "relevant evidence sentence", 0.9),
            _doc("noise", " ".join(f"noise{i}" for i in range(60)), 0.3),
        ],
        "q2": [_doc("other", "unrelated short text", 0.9)],
    }
    qrels = {"q1": {"rel": 1, "noise": 0}, "q2": {}}
    points = evaluate_budgets(candidates, qrels, budgets=[25, 1000])
    tight, generous = points
    # The relevant top document survives even the tight budget.
    assert tight.retained_relevant_recall == 1.0
    assert tight.queries_with_relevant_retained == 1.0
    assert tight.mean_tokens_used < generous.mean_tokens_used
    assert generous.retained_relevant_recall == 1.0
    assert generous.mean_dropped == 0.0
    with pytest.raises(ValueError, match="budgets"):
        evaluate_budgets(candidates, qrels, budgets=[100, 100])


def test_pipeline_reports_packing_and_cites_packed_contexts(
    retriever: HybridRetriever, config: AppConfig
) -> None:
    tight = config.model_copy(
        update={"generation": config.generation.model_copy(update={"context_token_budget": 45})}
    )
    result = RAGPipeline(retriever, StubLLM(), tight).answer(
        "vitamin D respiratory infection supplementation"
    )
    assert result.sufficient
    assert result.contexts[0].doc_id == "d1"
    assert result.context_token_budget == 45
    assert result.context_tokens <= 45
    assert result.citations
    assert max(result.citations) <= len(result.contexts)
    assert not result.invalid_citations
