"""Typed configuration + environment settings."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"


class DataCfg(BaseModel):
    url: str
    sha256: str
    cache_dir: str
    split: str


class EmbeddingCfg(BaseModel):
    model: str
    dim: int
    batch_size: int


class IndexCfg(BaseModel):
    collection: str
    qdrant_location: str


class RetrievalCfg(BaseModel):
    top_k: int
    use_bm25: bool
    rrf_k: int


class EvalCfg(BaseModel):
    k_values: list[int]
    report_path: str
    # Paired bootstrap for the dense / BM25 / hybrid ablation. Seeded so a
    # report reproduces exactly; more iterations cut Monte Carlo error.
    bootstrap_iterations: int = Field(default=10_000, ge=100)
    bootstrap_seed: int = 42
    bootstrap_confidence: float = Field(default=0.95, gt=0.0, lt=1.0)
    # Context budgets swept in the eval report, in estimated tokens.
    context_budgets: list[int] = Field(default=[150, 300, 600, 1200])


class LLMCfg(BaseModel):
    provider: str
    model: str
    temperature: float
    max_tokens: int


class GenerationCfg(BaseModel):
    min_relevance: float
    max_context_docs: int = Field(gt=0)
    # Estimated-token budget for the evidence block of the prompt. Packing
    # keeps the top document, then buys relevance per token with a
    # redundancy discount. See rag/context_packing.py.
    context_token_budget: int = Field(default=1200, gt=0)
    redundancy_threshold: float = Field(default=0.85, gt=0.0, le=1.0)
    # Minimum content word overlap for a cited sentence to count as
    # supported by the documents it cites. See rag/claim_verification.py.
    claim_support_threshold: float = Field(default=0.35, gt=0.0, le=1.0)
    # Minimum evidence sufficiency score for a verified answer to ship.
    # Combines claim support rate, citation coverage, and retrieval margin;
    # separate from the min_relevance retrieval gate. See rag/sufficiency.py.
    sufficiency_threshold: float = Field(default=0.60, gt=0.0, le=1.0)


class AppConfig(BaseModel):
    data: DataCfg
    embedding: EmbeddingCfg
    index: IndexCfg
    retrieval: RetrievalCfg
    eval: EvalCfg
    llm: LLMCfg
    generation: GenerationCfg


class Settings(BaseSettings):
    """Environment overrides (see .env.example)."""

    model_config = SettingsConfigDict(
        env_file=".env", extra="ignore", populate_by_name=True, protected_namespaces=()
    )
    log_level: str = Field(default="INFO", alias="GRAG_LOG_LEVEL")
    log_format: str = Field(default="console", alias="GRAG_LOG_FORMAT")
    llm_provider: str | None = Field(default=None, alias="GRAG_LLM_PROVIDER")
    llm_model: str | None = Field(default=None, alias="GRAG_LLM_MODEL")
    qdrant_location: str | None = Field(default=None, alias="GRAG_QDRANT_LOCATION")
    ollama_host: str = Field(default="http://localhost:11434", alias="OLLAMA_HOST")
    openai_api_key: str | None = Field(default=None, alias="OPENAI_API_KEY")
    anthropic_api_key: str | None = Field(default=None, alias="ANTHROPIC_API_KEY")


def load_config(path: Path | str = DEFAULT_CONFIG_PATH) -> AppConfig:
    raw: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return AppConfig.model_validate(raw)


@lru_cache(maxsize=1)
def get_config() -> AppConfig:
    return load_config()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
