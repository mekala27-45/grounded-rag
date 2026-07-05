"""BM25 keyword index — the sparse/lexical half of hybrid retrieval.

Dense embeddings capture meaning but miss exact terms (gene names, acronyms);
BM25 nails those. Fusing the two (see retrieval/retriever.py) beats either alone.
"""

from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

from grounded_rag.types import Document

_TOKEN = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class BM25Index:
    def __init__(self, documents: list[Document]) -> None:
        self.doc_ids = [d.doc_id for d in documents]
        self._bm25 = BM25Okapi([_tokenize(d.content) for d in documents])

    def search(self, query: str, top_k: int) -> list[tuple[str, float]]:
        scores = self._bm25.get_scores(_tokenize(query))
        ranked = sorted(zip(self.doc_ids, scores, strict=True), key=lambda kv: kv[1], reverse=True)
        return [(doc_id, float(score)) for doc_id, score in ranked[:top_k]]
