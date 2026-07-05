from __future__ import annotations

from grounded_rag.index.bm25 import BM25Index
from grounded_rag.types import Document


def test_bm25_ranks_keyword_match_first() -> None:
    docs = [
        Document("d1", "Cats", "The quick brown fox jumps over the lazy dog."),
        Document("d2", "Chemistry", "Sodium chloride dissolves readily in water."),
        Document("d3", "Physics", "Photons exhibit both wave and particle behavior."),
    ]
    index = BM25Index(docs)
    results = index.search("sodium chloride water", top_k=3)
    assert results[0][0] == "d2"
    assert results[0][1] > results[1][1]
