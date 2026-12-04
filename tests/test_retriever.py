from __future__ import annotations

from typing import cast

import pytest

from grounded_rag.config import AppConfig
from grounded_rag.index.embeddings import HashingEmbedder
from grounded_rag.index.store import Hit, VectorStore
from grounded_rag.retrieval.retriever import HybridRetriever, build_retriever
from grounded_rag.types import Document


def test_retrieves_topically_relevant_doc(retriever: HybridRetriever) -> None:
    results = retriever.retrieve("vitamin D respiratory infection supplementation", top_k=3)
    assert results[0].doc_id == "d1"
    assert results[0].score > 0.0


def test_unrelated_query_scores_low(retriever: HybridRetriever) -> None:
    results = retriever.retrieve("quantum entanglement teleportation photons", top_k=3)
    # No corpus doc shares vocabulary -> dense relevance near zero.
    assert max(d.score for d in results) < 0.2


def test_hybrid_and_dense_only_agree_on_strong_match(
    documents: list[Document], config: AppConfig
) -> None:
    dense_only = build_retriever(
        config.model_copy(
            update={"retrieval": config.retrieval.model_copy(update={"use_bm25": False})}
        ),
        documents,
        HashingEmbedder(dim=256),
    )
    top = dense_only.retrieve("statins cholesterol cardiovascular", top_k=1)
    assert top[0].doc_id == "d3"


def test_rankings_expose_each_mode(retriever: HybridRetriever) -> None:
    rankings = retriever.rankings("vitamin D respiratory infection", top_k=3)
    assert set(rankings) == {"dense", "bm25", "hybrid"}
    assert all(len(ids) == 3 for ids in rankings.values())
    assert rankings["hybrid"][0] == "d1"
    # The serving path and the eval path must agree on the hybrid order.
    assert rankings["hybrid"] == retriever.rank_ids("vitamin D respiratory infection", 3)


def test_rankings_omit_bm25_when_disabled(documents: list[Document], config: AppConfig) -> None:
    dense_only = build_retriever(
        config.model_copy(
            update={"retrieval": config.retrieval.model_copy(update={"use_bm25": False})}
        ),
        documents,
        HashingEmbedder(dim=256),
    )
    assert set(dense_only.rankings("statins cholesterol", top_k=2)) == {"dense", "hybrid"}


class _StaleStore:
    """Vector store whose top hit points at a deleted document."""

    def search(self, vector: object, top_k: int) -> list[Hit]:
        hits = [Hit("deleted-doc", 0.99), Hit("d1", 0.5), Hit("d1", 0.49), Hit("d3", 0.4)]
        return hits[:top_k]


def test_unknown_doc_ids_do_not_eat_result_slots(documents: list[Document]) -> None:
    retriever = HybridRetriever(
        cast(VectorStore, _StaleStore()), HashingEmbedder(dim=256), documents, rrf_k=60
    )
    results = retriever.retrieve("vitamin D", top_k=2)
    assert [d.doc_id for d in results] == ["d1", "d3"]


def test_top_k_must_be_positive(retriever: HybridRetriever) -> None:
    with pytest.raises(ValueError, match="top_k"):
        retriever.rankings("vitamin D", top_k=0)
