"""FastAPI app: /query, /query/stream (NDJSON), /health, /metrics.

The pipeline is heavy to build (it downloads SciFact and embeds 5k abstracts), so
it's built once in the lifespan. If that fails, the app still starts and /query
returns 503 — observable and fail-safe. Tests inject a lightweight pipeline.
"""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from grounded_rag.api.schemas import (
    ClaimCheckOut,
    ContextOut,
    HealthResponse,
    QueryRequest,
    QueryResponse,
    RetrievalStrengthOut,
    SufficiencyOut,
    SufficiencyWeightsOut,
)
from grounded_rag.config import get_config, get_settings
from grounded_rag.logging_setup import configure_logging, get_logger
from grounded_rag.rag.pipeline import RAGPipeline

log = get_logger(__name__)

QUERIES = Counter("grag_queries_total", "Queries by outcome.", ["outcome"])
LATENCY = Histogram("grag_query_latency_seconds", "End-to-end /query latency.")
CONTEXT_TOKENS = Histogram(
    "grag_context_tokens",
    "Estimated evidence tokens packed into the prompt.",
    buckets=(50, 150, 300, 600, 900, 1200, 2000, 4000),
)
CONTEXT_DROPPED = Counter(
    "grag_context_docs_dropped_total", "Retrieved docs dropped by context packing."
)
CLAIMS_DROPPED = Counter(
    "grag_claims_dropped_total", "Answer claims dropped by support verification.", ["reason"]
)
SUFFICIENCY_SCORE = Histogram(
    "grag_evidence_sufficiency",
    "Evidence sufficiency score for the verified answer.",
    buckets=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
)
REFUSALS = Counter("grag_refusals_total", "Refusals by sufficiency reason.", ["reason"])
TOP_SCORE = Histogram(
    "grag_top_relevance",
    "Top retrieved relevance score.",
    buckets=(0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_format)
    try:
        from grounded_rag.rag.pipeline import build_pipeline

        app.state.pipeline = build_pipeline(get_config(), settings)
        log.info("api.pipeline_ready")
    except Exception as exc:
        app.state.pipeline = None
        log.warning("api.pipeline_unavailable", reason=str(exc))
    yield


def create_app() -> FastAPI:
    app = FastAPI(title="GroundedRAG", version="0.1.0", lifespan=lifespan)

    def _pipeline() -> RAGPipeline:
        pipeline: RAGPipeline | None = getattr(app.state, "pipeline", None)
        if pipeline is None:
            raise HTTPException(status_code=503, detail="Pipeline not ready.")
        return pipeline

    @app.get("/health", response_model=HealthResponse, tags=["ops"])
    def health() -> HealthResponse:
        ready = getattr(app.state, "pipeline", None) is not None
        return HealthResponse(status="ok", pipeline_ready=ready)

    @app.get("/metrics", tags=["ops"])
    def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.post("/query", response_model=QueryResponse, tags=["rag"])
    def query(req: QueryRequest) -> QueryResponse:
        pipeline = _pipeline()
        start = time.perf_counter()
        result = pipeline.answer(req.question)
        LATENCY.observe(time.perf_counter() - start)
        QUERIES.labels(outcome="sufficient" if result.sufficient else "insufficient").inc()
        CONTEXT_TOKENS.observe(result.context_tokens)
        if result.dropped_doc_ids:
            CONTEXT_DROPPED.inc(len(result.dropped_doc_ids))
        for check in result.claim_checks:
            if not check.supported:
                CLAIMS_DROPPED.labels(reason=check.reason).inc()
        if result.contexts:
            TOP_SCORE.observe(max(c.score for c in result.contexts))
        if result.sufficiency is not None:
            SUFFICIENCY_SCORE.observe(result.sufficiency.score)
            if not result.sufficiency.sufficient:
                REFUSALS.labels(reason=result.sufficiency.reason).inc()
        return QueryResponse(
            question=result.question,
            answer=result.answer,
            sufficient=result.sufficient,
            citations=result.citations,
            invalid_citations=result.invalid_citations,
            contexts=[
                ContextOut(index=i + 1, doc_id=d.doc_id, title=d.title, score=round(d.score, 4))
                for i, d in enumerate(result.contexts)
            ],
            context_tokens=result.context_tokens,
            context_token_budget=result.context_token_budget,
            dropped_doc_ids=result.dropped_doc_ids,
            truncated_doc_ids=result.truncated_doc_ids,
            claim_checks=[
                ClaimCheckOut(
                    claim=c.claim,
                    citations=c.citations,
                    supported=c.supported,
                    support_score=c.support_score,
                    reason=c.reason,
                )
                for c in result.claim_checks
            ],
            dropped_claims=result.dropped_claims,
            revised=result.revised,
            sufficiency=(
                SufficiencyOut(
                    score=result.sufficiency.score,
                    threshold=result.sufficiency.threshold,
                    sufficient=result.sufficiency.sufficient,
                    reason=result.sufficiency.reason,
                    claim_support_rate=result.sufficiency.claim_support_rate,
                    citation_coverage=result.sufficiency.citation_coverage,
                    retrieval=RetrievalStrengthOut(
                        top_score=result.sufficiency.retrieval.top_score,
                        runner_up_score=result.sufficiency.retrieval.runner_up_score,
                        spread=result.sufficiency.retrieval.spread,
                        margin=result.sufficiency.retrieval.margin,
                        clears_floor=result.sufficiency.retrieval.clears_floor,
                    ),
                    weights=SufficiencyWeightsOut(
                        claim_support=result.sufficiency.weights.claim_support,
                        citation_coverage=result.sufficiency.weights.citation_coverage,
                        retrieval_margin=result.sufficiency.weights.retrieval_margin,
                    ),
                )
                if result.sufficiency is not None
                else None
            ),
        )

    @app.post("/query/stream", tags=["rag"])
    def query_stream(req: QueryRequest) -> StreamingResponse:
        pipeline = _pipeline()

        def ndjson() -> Iterator[str]:
            for event in pipeline.stream_events(req.question):
                yield json.dumps(event) + "\n"

        return StreamingResponse(ndjson(), media_type="application/x-ndjson")

    return app


app = create_app()
