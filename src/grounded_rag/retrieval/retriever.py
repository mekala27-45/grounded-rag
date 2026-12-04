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

    def _search(self, query: str, top_k: int) -> tuple[dict[str, list[str]], dict[str, float]]:
        """Dense, BM25, and fused rankings from one pass over both indexes.

        Unknown doc ids (a stale vector store pointing at removed documents)
        and duplicate hits are dropped before truncation within the candidate
        pool, so stale entries do not eat result slots.
        """
        if top_k <= 0:
            raise ValueError("top_k must be positive.")
        pool = max(top_k * 4, 40)
        qvec = self.embedder.embed([query])[0]
        dense = []
        seen: set[str] = set()
        for hit in self.store.search(qvec, pool):
            if hit.doc_id in self.docs and hit.doc_id not in seen:
                seen.add(hit.doc_id)
                dense.append(hit)
        dense_score = {h.doc_id: h.score for h in dense}
        rank_maps: list[dict[str, int]] = [{h.doc_id: r for r, h in enumerate(dense)}]
        rankings: dict[str, list[str]] = {"dense": [h.doc_id for h in dense[:top_k]]}

        if self.bm25 is not None:
            bm = []
            seen_bm: set[str] = set()
            for doc_id, score in self.bm25.search(query, pool):
                if doc_id in self.docs and doc_id not in seen_bm:
                    seen_bm.add(doc_id)
                    bm.append((doc_id, score))
            rank_maps.append({doc_id: r for r, (doc_id, _) in enumerate(bm)})
            rankings["bm25"] = [doc_id for doc_id, _ in bm[:top_k]]

        fused = self._rrf(rank_maps)
        ranked = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)
        rankings["hybrid"] = [doc_id for doc_id, _ in ranked[:top_k]]
        return rankings, dense_score

    def rankings(self, query: str, top_k: int) -> dict[str, list[str]]:
        """Ranked doc ids per mode (dense, bm25 when enabled, hybrid).

        The eval harness uses this to ablate the fusion against each half on
        identical candidate pools, instead of rebuilding indexes per mode.
        """
        return self._search(query, top_k)[0]

    def retrieve(self, query: str, top_k: int) -> list[ScoredDoc]:
        rankings, dense_score = self._search(query, top_k)

        results: list[ScoredDoc] = []
        for doc_id in rankings["hybrid"]:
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
        """Just the hybrid ranked doc ids."""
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
