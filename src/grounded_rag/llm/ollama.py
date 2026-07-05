"""Ollama client — local, no API key. Talks to the /api/chat endpoint."""

from __future__ import annotations

import json
from collections.abc import Iterator

import httpx

from grounded_rag.llm.base import SYSTEM_PROMPT, ContextDoc, build_user_prompt


class OllamaLLM:
    def __init__(
        self, host: str, model: str, temperature: float = 0.0, max_tokens: int = 400
    ) -> None:
        self.host = host.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def _payload(
        self, question: str, contexts: list[ContextDoc], stream: bool
    ) -> dict[str, object]:
        return {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(question, contexts)},
            ],
            "stream": stream,
            "options": {"temperature": self.temperature, "num_predict": self.max_tokens},
        }

    def answer(self, question: str, contexts: list[ContextDoc]) -> str:
        resp = httpx.post(
            f"{self.host}/api/chat", json=self._payload(question, contexts, False), timeout=180
        )
        resp.raise_for_status()
        content = resp.json()["message"]["content"]
        return str(content)

    def stream(self, question: str, contexts: list[ContextDoc]) -> Iterator[str]:
        with httpx.stream(
            "POST",
            f"{self.host}/api/chat",
            json=self._payload(question, contexts, True),
            timeout=180,
        ) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line:
                    continue
                chunk = json.loads(line)
                piece = chunk.get("message", {}).get("content", "")
                if piece:
                    yield piece
