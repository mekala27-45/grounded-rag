from __future__ import annotations

from grounded_rag.rag.pipeline import RAGPipeline


def test_sufficient_answer_is_grounded_and_cited(pipeline: RAGPipeline) -> None:
    result = pipeline.answer("vitamin D respiratory infection supplementation")
    assert result.sufficient
    assert result.contexts[0].doc_id == "d1"
    assert result.citations  # stub cites [1]/[2]
    assert not result.invalid_citations


def test_insufficient_query_is_refused(pipeline: RAGPipeline) -> None:
    result = pipeline.answer("quantum entanglement teleportation photons qubits")
    assert not result.sufficient
    assert "sufficient evidence" in result.answer.lower()
    assert result.citations == []


def test_stream_events_order(pipeline: RAGPipeline) -> None:
    events = list(pipeline.stream_events("statins cholesterol cardiovascular"))
    types = [e["type"] for e in events]
    assert types[0] == "contexts"
    assert "token" in types
    assert types[-1] == "done"
    assert events[-1]["sufficient"] is True
