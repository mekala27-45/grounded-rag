"""Offline fixtures: a small corpus, a hashing embedder, and a stub-LLM pipeline."""

from __future__ import annotations

import pytest

from grounded_rag.config import AppConfig, get_config
from grounded_rag.index.embeddings import HashingEmbedder
from grounded_rag.llm.stub import StubLLM
from grounded_rag.rag.pipeline import RAGPipeline
from grounded_rag.retrieval.retriever import HybridRetriever, build_retriever
from grounded_rag.types import Document

_DOCS = [
    Document(
        "d1",
        "Vitamin D and respiratory infections",
        "Vitamin D supplementation reduces the risk of acute respiratory infections in "
        "deficient adults according to a meta analysis.",
    ),
    Document(
        "d2",
        "Photosynthesis basics",
        "Plants convert sunlight water and carbon dioxide into glucose using chlorophyll.",
    ),
    Document(
        "d3",
        "Statins and cholesterol",
        "Statins lower LDL cholesterol and reduce major cardiovascular events.",
    ),
    Document(
        "d4",
        "Vaccine immune memory",
        "Vaccination induces durable immune memory against target pathogens.",
    ),
    Document(
        "d5",
        "Sleep and cognition",
        "Adequate sleep improves memory consolidation and cognitive performance.",
    ),
    Document(
        "d6",
        "Exercise and mood",
        "Regular aerobic exercise reduces symptoms of depression and anxiety.",
    ),
]


@pytest.fixture
def documents() -> list[Document]:
    return _DOCS


@pytest.fixture
def config() -> AppConfig:
    return get_config()


@pytest.fixture
def retriever(documents: list[Document], config: AppConfig) -> HybridRetriever:
    return build_retriever(config, documents, HashingEmbedder(dim=256))


@pytest.fixture
def pipeline(retriever: HybridRetriever, config: AppConfig) -> RAGPipeline:
    return RAGPipeline(retriever, StubLLM(), config)
