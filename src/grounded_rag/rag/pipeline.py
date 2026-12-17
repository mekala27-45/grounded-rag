"""The RAG pipeline: retrieve, pack, guardrail, generate, verify, revise."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from grounded_rag.config import AppConfig, Settings
from grounded_rag.llm.base import ContextDoc, LLMClient
from grounded_rag.logging_setup import get_logger
from grounded_rag.rag.claim_verification import ClaimCheck, Verification, verify_answer
from grounded_rag.rag.context_packing import PackedContext, pack_contexts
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
    # The packed contexts the model saw, in citation order. Citation numbers
    # index this list, never the wider retrieved set.
    contexts: list[ScoredDoc]
    sufficient: bool
    citations: list[int] = field(default_factory=list)
    invalid_citations: list[int] = field(default_factory=list)
    context_tokens: int = 0
    context_token_budget: int = 0
    dropped_doc_ids: list[str] = field(default_factory=list)
    truncated_doc_ids: list[str] = field(default_factory=list)
    claim_checks: list[ClaimCheck] = field(default_factory=list)
    dropped_claims: int = 0
    revised: bool = False


class RAGPipeline:
    def __init__(self, retriever: HybridRetriever, llm: LLMClient, config: AppConfig) -> None:
        self.retriever = retriever
        self.llm = llm
        self.config = config

    def _pack(self, docs: list[ScoredDoc]) -> PackedContext:
        gen = self.config.generation
        return pack_contexts(
            docs,
            gen.context_token_budget,
            redundancy_threshold=gen.redundancy_threshold,
        )

    @staticmethod
    def _packed_docs(packed: PackedContext) -> list[ScoredDoc]:
        return [
            ScoredDoc(doc_id=c.doc_id, title=c.title, text=c.text, score=c.score)
            for c in packed.contexts
        ]

    def _verify(self, answer: str, contexts: list[ContextDoc]) -> Verification:
        return verify_answer(
            answer,
            contexts,
            threshold=self.config.generation.claim_support_threshold,
        )

    def retrieve(self, question: str) -> list[ScoredDoc]:
        return self.retriever.retrieve(question, self.config.generation.max_context_docs)

    def answer(self, question: str) -> RAGResult:
        docs = self.retrieve(question)
        packed = self._pack(docs)
        packed_docs = self._packed_docs(packed)
        if not has_sufficient_evidence(docs, self.config.generation.min_relevance):
            log.info("rag.insufficient", question=question[:80])
            return RAGResult(
                question,
                INSUFFICIENT_EVIDENCE,
                packed_docs,
                False,
                context_tokens=packed.tokens_used,
                context_token_budget=packed.token_budget,
                dropped_doc_ids=packed.dropped_doc_ids,
                truncated_doc_ids=packed.truncated_doc_ids,
            )
        raw_answer = self.llm.answer(question, packed.contexts)
        _valid, invalid = validate_citations(raw_answer, len(packed.contexts))
        if invalid:
            log.warning("rag.hallucinated_citations", invalid=invalid)
        verification = self._verify(raw_answer, packed.contexts)
        if verification.dropped:
            log.warning(
                "rag.claims_dropped",
                dropped=len(verification.dropped),
                reasons=[c.reason for c in verification.dropped],
            )
        answer = verification.answer or INSUFFICIENT_EVIDENCE
        sufficient = bool(verification.answer)
        log.info(
            "rag.packed",
            tokens_used=packed.tokens_used,
            token_budget=packed.token_budget,
            dropped=len(packed.dropped_doc_ids),
            truncated=len(packed.truncated_doc_ids),
        )
        return RAGResult(
            question,
            answer,
            packed_docs,
            sufficient,
            verification.kept_citations,
            invalid,
            context_tokens=packed.tokens_used,
            context_token_budget=packed.token_budget,
            dropped_doc_ids=packed.dropped_doc_ids,
            truncated_doc_ids=packed.truncated_doc_ids,
            claim_checks=verification.checks,
            dropped_claims=len(verification.dropped),
            revised=verification.revised,
        )

    def stream_events(self, question: str) -> Iterator[dict[str, Any]]:
        """Yield typed events: contexts first, then answer tokens, then a summary."""
        docs = self.retrieve(question)
        packed = self._pack(docs)
        yield {
            "type": "contexts",
            "contexts": [
                {"index": c.index, "doc_id": c.doc_id, "title": c.title, "score": round(c.score, 4)}
                for c in packed.contexts
            ],
            "context_tokens": packed.tokens_used,
            "context_token_budget": packed.token_budget,
            "dropped_doc_ids": packed.dropped_doc_ids,
            "truncated_doc_ids": packed.truncated_doc_ids,
        }
        if not has_sufficient_evidence(docs, self.config.generation.min_relevance):
            yield {"type": "token", "text": INSUFFICIENT_EVIDENCE}
            yield {"type": "done", "sufficient": False, "citations": []}
            return
        contexts = packed.contexts
        # Buffer the full answer and verify before emitting any of it, so an
        # unsupported claim never reaches the client. Contexts still stream
        # first; answer text follows once verification has run.
        buffer = "".join(self.llm.stream(question, contexts))
        _valid, invalid = validate_citations(buffer, len(contexts))
        verification = self._verify(buffer, contexts)
        answer = verification.answer or INSUFFICIENT_EVIDENCE
        for piece in answer.split(" "):
            yield {"type": "token", "text": piece + " "}
        yield {
            "type": "done",
            "sufficient": bool(verification.answer),
            "citations": verification.kept_citations,
            "invalid_citations": invalid,
            "dropped_claims": len(verification.dropped),
            "revised": verification.revised,
            "claim_checks": [
                {
                    "claim": c.claim,
                    "citations": c.citations,
                    "supported": c.supported,
                    "support_score": c.support_score,
                    "reason": c.reason,
                }
                for c in verification.checks
            ],
        }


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
