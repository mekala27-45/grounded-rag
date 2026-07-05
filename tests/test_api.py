from __future__ import annotations

import json

from fastapi.testclient import TestClient

from grounded_rag.api.app import create_app
from grounded_rag.rag.pipeline import RAGPipeline

# TestClient without a `with` block does not fire lifespan, so the injected
# pipeline on app.state is what the handlers use.


def test_health_and_query(pipeline: RAGPipeline) -> None:
    app = create_app()
    app.state.pipeline = pipeline
    client = TestClient(app)

    assert client.get("/health").json()["pipeline_ready"] is True

    resp = client.post("/query", json={"question": "vitamin D respiratory infection"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["sufficient"] is True
    assert body["contexts"][0]["doc_id"] == "d1"
    assert body["citations"]


def test_query_503_without_pipeline() -> None:
    app = create_app()
    client = TestClient(app)
    assert client.post("/query", json={"question": "x"}).status_code == 503
    assert client.get("/health").json()["pipeline_ready"] is False


def test_query_stream(pipeline: RAGPipeline) -> None:
    app = create_app()
    app.state.pipeline = pipeline
    client = TestClient(app)
    with client.stream("POST", "/query/stream", json={"question": "statins cholesterol"}) as resp:
        assert resp.status_code == 200
        events = [json.loads(line) for line in resp.iter_lines() if line]
    assert events[0]["type"] == "contexts"
    assert events[-1]["type"] == "done"
