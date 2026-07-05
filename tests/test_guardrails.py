from __future__ import annotations

from grounded_rag.rag.guardrails import (
    extract_citations,
    has_sufficient_evidence,
    validate_citations,
)
from grounded_rag.types import ScoredDoc


def _doc(score: float) -> ScoredDoc:
    return ScoredDoc("d", "t", "x", score)


def test_sufficient_evidence_threshold() -> None:
    assert has_sufficient_evidence([_doc(0.5), _doc(0.1)], min_relevance=0.3)
    assert not has_sufficient_evidence([_doc(0.2), _doc(0.1)], min_relevance=0.3)
    assert not has_sufficient_evidence([], min_relevance=0.3)


def test_extract_citations_dedupes_and_sorts() -> None:
    assert extract_citations("supported [2] and also [1] and again [2]") == [1, 2]


def test_validate_citations_flags_hallucinated() -> None:
    valid, invalid = validate_citations("claim [1] and [4] and [2]", n_contexts=3)
    assert valid == [1, 2]
    assert invalid == [4]  # only 3 contexts existed
