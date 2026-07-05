"""The RAG pipeline: retrieve → guardrail → grounded generate → validate cites."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from grounded_rag.config import AppConfig, Settings
from grounded_rag.llm.base import ContextDoc, LLMClient
from grounded_rag.logging_setup import get_logger
from grounded_rag.rag.guardrails import (
    INSUFFICIENT_EVIDENCE,
    has_sufficient_evidence,
    validate_citations,
)
from grounded_rag.retrieval.retriever import HybridRetriever
from grounded_rag.types import ScoredDoc

log = get_logger(__name__)


@dataclass
class RAGResult:
    question: str
    answer: str
    contexts: list[ScoredDoc]
    sufficient: bool
    citations: list[int] = field(default_factory=list)
    invalid_citations: list[int] = field(default_factory=list)


class RAGPipeline:
    def __init__(self, retriever: HybridRetriever, llm: LLMClient, config: AppConfig) -> None:
        self.retriever = retriever
        self.llm = llm
        self.config = config

    def _contexts(self, docs: list[ScoredDoc]) -> list[ContextDoc]:
        return [
            ContextDoc(index=i + 1, doc_id=d.doc_id, title=d.title, text=d.text, score=d.score)
            for i, d in enumerate(docs)
        ]

    def retrieve(self, question: str) -> list[ScoredDoc]:
        return self.retriever.retrieve(question, self.config.generation.max_context_docs)

    def answer(self, question: str) -> RAGResult:
        docs = self.retrieve(question)
        if not has_sufficient_evidence(docs, self.config.generation.min_relevance):
            log.info("rag.insufficient", question=question[:80])
            return RAGResult(question, INSUFFICIENT_EVIDENCE, docs, sufficient=False)
        contexts = self._contexts(docs)
        answer = self.llm.answer(question, contexts)
        valid, invalid = validate_citations(answer, len(contexts))
        if invalid:
            log.warning("rag.hallucinated_citations", invalid=invalid)
        return RAGResult(question, answer, docs, True, valid, invalid)

    def stream_events(self, question: str) -> Iterator[dict[str, Any]]:
        """Yield typed events: contexts first, then answer tokens, then a summary."""
        docs = self.retrieve(question)
        yield {
            "type": "contexts",
            "contexts": [
                {"index": i + 1, "doc_id": d.doc_id, "title": d.title, "score": round(d.score, 4)}
                for i, d in enumerate(docs)
            ],
        }
        if not has_sufficient_evidence(docs, self.config.generation.min_relevance):
            yield {"type": "token", "text": INSUFFICIENT_EVIDENCE}
            yield {"type": "done", "sufficient": False, "citations": []}
            return
        contexts = self._contexts(docs)
        buffer = ""
        for piece in self.llm.stream(question, contexts):
            buffer += piece
            yield {"type": "token", "text": piece}
        valid, invalid = validate_citations(buffer, len(contexts))
        yield {"type": "done", "sufficient": True, "citations": valid, "invalid_citations": invalid}


def build_pipeline(config: AppConfig, settings: Settings) -> RAGPipeline:
    """Load data, build a real embedder + retriever + LLM. Heavy — used at startup."""
    from grounded_rag.data.scifact import download_and_load
    from grounded_rag.index.embeddings import FastEmbedEmbedder
    from grounded_rag.llm.factory import build_llm
    from grounded_rag.retrieval.retriever import build_retriever

    if settings.qdrant_location:
        config = config.model_copy(
            update={
                "index": config.index.model_copy(
                    update={"qdrant_location": settings.qdrant_location}
                )
            }
        )
    data = download_and_load(config.data)
    embedder = FastEmbedEmbedder(config.embedding.model, config.embedding.dim)
    retriever = build_retriever(config, data.documents, embedder)
    llm = build_llm(config, settings)
    return RAGPipeline(retriever, llm, config)
