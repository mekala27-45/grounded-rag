"""Guardrails: refuse without evidence, and validate the model's citations.

Two failure modes RAG systems ship with:
  1. answering confidently when retrieval found nothing relevant, and
  2. citing sources that don't exist ("[7]" when only 5 were provided).
These functions catch both, deterministically.
"""

from __future__ import annotations

import re

from grounded_rag.types import ScoredDoc

INSUFFICIENT_EVIDENCE = "I don't have sufficient evidence in the corpus to answer that confidently."

_CITATION = re.compile(r"\[(\d+)\]")


def has_sufficient_evidence(docs: list[ScoredDoc], min_relevance: float) -> bool:
    return bool(docs) and max(d.score for d in docs) >= min_relevance


def extract_citations(answer: str) -> list[int]:
    return sorted({int(m) for m in _CITATION.findall(answer)})


def validate_citations(answer: str, n_contexts: int) -> tuple[list[int], list[int]]:
    """Split cited indices into (valid, hallucinated) given how many contexts existed."""
    cited = extract_citations(answer)
    valid = [c for c in cited if 1 <= c <= n_contexts]
    invalid = [c for c in cited if c < 1 or c > n_contexts]
    return valid, invalid
