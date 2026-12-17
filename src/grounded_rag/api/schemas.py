"""Request/response contracts for the API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, description="A scientific claim or question.")


class ContextOut(BaseModel):
    index: int
    doc_id: str
    title: str
    score: float


class ClaimCheckOut(BaseModel):
    claim: str
    citations: list[int]
    supported: bool
    support_score: float
    reason: str


class RetrievalStrengthOut(BaseModel):
    top_score: float
    runner_up_score: float | None
    spread: float | None
    margin: float
    clears_floor: bool


class SufficiencyWeightsOut(BaseModel):
    claim_support: float
    citation_coverage: float
    retrieval_margin: float


class SufficiencyOut(BaseModel):
    score: float
    threshold: float
    sufficient: bool
    reason: str
    claim_support_rate: float
    citation_coverage: float
    retrieval: RetrievalStrengthOut
    weights: SufficiencyWeightsOut


class QueryResponse(BaseModel):
    question: str
    answer: str
    sufficient: bool
    citations: list[int]
    invalid_citations: list[int]
    contexts: list[ContextOut]
    context_tokens: int = 0
    context_token_budget: int = 0
    dropped_doc_ids: list[str] = []
    truncated_doc_ids: list[str] = []
    claim_checks: list[ClaimCheckOut] = []
    dropped_claims: int = 0
    revised: bool = False
    sufficiency: SufficiencyOut | None = None


class HealthResponse(BaseModel):
    status: str
    pipeline_ready: bool
