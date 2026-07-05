"""Select an LLM client from config + environment settings."""

from __future__ import annotations

from grounded_rag.config import AppConfig, Settings
from grounded_rag.llm.base import LLMClient
from grounded_rag.llm.ollama import OllamaLLM
from grounded_rag.llm.openai_client import OpenAILLM
from grounded_rag.llm.stub import StubLLM
from grounded_rag.logging_setup import get_logger

log = get_logger(__name__)


def build_llm(config: AppConfig, settings: Settings) -> LLMClient:
    provider = settings.llm_provider or config.llm.provider
    model = settings.llm_model or config.llm.model
    log.info("llm.provider", provider=provider, model=model)

    if provider == "stub":
        return StubLLM()
    if provider == "ollama":
        return OllamaLLM(settings.ollama_host, model, config.llm.temperature, config.llm.max_tokens)
    if provider == "openai":
        if not settings.openai_api_key:
            raise ValueError("provider=openai but OPENAI_API_KEY is not set")
        return OpenAILLM(
            settings.openai_api_key, model, config.llm.temperature, config.llm.max_tokens
        )
    raise ValueError(f"unknown LLM provider: {provider!r}")
