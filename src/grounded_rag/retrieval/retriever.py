"""Hybrid retriever: dense (Qdrant) + BM25, fused with Reciprocal Rank Fusion.

RRF combines rankings without needing to calibrate their score scales:

    fused(d) = Σ_rankers 1 / (rrf_k + rank_r(d))

The returned ``ScoredDoc.score`` is the *dense cosine similarity* (an interpretable
0-1 relevance used by the guardrail); ordering is by the fused rank.
"""

from __future__ import annotations

from grounded_rag.config import AppConfig
from grounded_rag.index.bm25 import BM25Index
from grounded_rag.index.embeddings import Embedder
from grounded_rag.index.store import VectorStore
from grounded_rag.logging_setup import get_logger
from grounded_rag.types import Document, ScoredDoc

log = get_logger(__name__)


class HybridRetriever:
    def __init__(
        self,
        store: VectorStore,
        embedder: Embedder,
        documents: list[Document],
        rrf_k: int,
        bm25: BM25Index | None = None,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.bm25 = bm25
        self.rrf_k = rrf_k
        self.docs = {d.doc_id: d for d in documents}

    def _rrf(self, rankings: list[dict[str, int]]) -> dict[str, float]:
        fused: dict[str, float] = {}
        for ranking in rankings:
            for doc_id, rank in ranking.items():
                fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (self.rrf_k + rank + 1)
        return fused

    def retrieve(self, query: str, top_k: int) -> list[ScoredDoc]:
        pool = max(top_k * 4, 40)
        qvec = self.embedder.embed([query])[0]
        dense = self.store.search(qvec, pool)
        dense_score = {h.doc_id: h.score for h in dense}
        rankings: list[dict[str, int]] = [{h.doc_id: r for r, h in enumerate(dense)}]

        if self.bm25 is not None:
            bm = self.bm25.search(query, pool)
            rankings.append({doc_id: r for r, (doc_id, _) in enumerate(bm)})

        fused = self._rrf(rankings)
        ranked = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:top_k]

        results: list[ScoredDoc] = []
        for doc_id, _ in ranked:
            doc = self.docs.get(doc_id)
            if doc is None:
                continue
            results.append(
                ScoredDoc(
                    doc_id=doc_id,
                    title=doc.title,
                    text=doc.text,
                    score=dense_score.get(doc_id, 0.0),
                )
            )
        return results

    def rank_ids(self, query: str, top_k: int) -> list[str]:
        """Just the ranked doc ids — used by the eval harness."""
        return [d.doc_id for d in self.retrieve(query, top_k)]


def build_retriever(
    config: AppConfig, documents: list[Document], embedder: Embedder
) -> HybridRetriever:
    """Index documents into a fresh vector store (+ BM25) and return a retriever."""
    store = VectorStore(config.index.qdrant_location, config.index.collection, embedder.dim)
    vectors = embedder.embed([d.content for d in documents])
    store.index(documents, vectors)
    bm25 = BM25Index(documents) if config.retrieval.use_bm25 else None
    log.info("retriever.built", documents=len(documents), hybrid=bm25 is not None)
    return HybridRetriever(store, embedder, documents, config.retrieval.rrf_k, bm25)
