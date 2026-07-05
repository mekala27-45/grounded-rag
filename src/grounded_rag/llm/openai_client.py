"""OpenAI-compatible chat client (works with OpenAI and compatible gateways)."""

from __future__ import annotations

import json
from collections.abc import Iterator

import httpx

from grounded_rag.llm.base import SYSTEM_PROMPT, ContextDoc, build_user_prompt


class OpenAILLM:
    def __init__(
        self,
        api_key: str,
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 400,
        base_url: str = "https://api.openai.com/v1",
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.base_url = base_url.rstrip("/")

    def _payload(
        self, question: str, contexts: list[ContextDoc], stream: bool
    ) -> dict[str, object]:
        return {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(question, contexts)},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": stream,
        }

    @property
    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"}

    def answer(self, question: str, contexts: list[ContextDoc]) -> str:
        resp = httpx.post(
            f"{self.base_url}/chat/completions",
            json=self._payload(question, contexts, False),
            headers=self._headers,
            timeout=180,
        )
        resp.raise_for_status()
        return str(resp.json()["choices"][0]["message"]["content"])

    def stream(self, question: str, contexts: list[ContextDoc]) -> Iterator[str]:
        with httpx.stream(
            "POST",
            f"{self.base_url}/chat/completions",
            json=self._payload(question, contexts, True),
            headers=self._headers,
            timeout=180,
        ) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line or not line.startswith("data: "):
                    continue
                data = line[len("data: ") :]
                if data == "[DONE]":
                    break
                delta = json.loads(data)["choices"][0]["delta"].get("content")
                if delta:
                    yield delta
