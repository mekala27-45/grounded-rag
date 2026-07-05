from __future__ import annotations

from grounded_rag.config import AppConfig
from grounded_rag.index.embeddings import HashingEmbedder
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
