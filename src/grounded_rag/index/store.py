"""Qdrant vector store wrapper (in-memory for tests/self-contained runs, or a
real server via URL). Points use a sequential int id; the original doc id and
text live in the payload.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from grounded_rag.logging_setup import get_logger
from grounded_rag.types import Document

log = get_logger(__name__)


@dataclass(frozen=True)
class Hit:
    doc_id: str
    score: float


class VectorStore:
    def __init__(self, location: str, collection: str, dim: int) -> None:
        self.collection = collection
        self.dim = dim
        if location == ":memory:":
            self.client = QdrantClient(location=":memory:")
        else:
            self.client = QdrantClient(url=location)

    def index(self, documents: list[Document], vectors: list[NDArray[np.float32]]) -> None:
        self.client.recreate_collection(
            self.collection,
            vectors_config=VectorParams(size=self.dim, distance=Distance.COSINE),
        )
        points = [
            PointStruct(id=i, vector=vec.tolist(), payload={"doc_id": doc.doc_id})
            for i, (doc, vec) in enumerate(zip(documents, vectors, strict=True))
        ]
        # Upsert in batches to keep memory bounded on large corpora.
        for start in range(0, len(points), 512):
            self.client.upsert(self.collection, points[start : start + 512])
        log.info("store.indexed", collection=self.collection, points=len(points))

    def search(self, vector: NDArray[np.float32], top_k: int) -> list[Hit]:
        result = self.client.query_points(self.collection, query=vector.tolist(), limit=top_k)
        hits: list[Hit] = []
        for p in result.points:
            payload = p.payload or {}
            hits.append(Hit(doc_id=str(payload.get("doc_id", "")), score=float(p.score)))
        return hits
