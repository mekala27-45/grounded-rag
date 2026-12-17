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


class HealthResponse(BaseModel):
    status: str
    pipeline_ready: bool
