"""LLM interface + the grounded prompt shared by every provider."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class ContextDoc:
    index: int  # 1-based citation number shown to the model and user
    doc_id: str
    title: str
    text: str
    score: float


SYSTEM_PROMPT = (
    "You are a careful scientific assistant. Answer using ONLY the numbered evidence "
    "provided. Cite every claim inline with its source number like [1] or [2]. If the "
    "evidence does not support an answer, say you cannot answer from the evidence. "
    "Never invent facts or citations."
)


def build_user_prompt(question: str, contexts: list[ContextDoc]) -> str:
    evidence = "\n\n".join(f"[{c.index}] {c.title}\n{c.text}" for c in contexts)
    return (
        f"Evidence:\n{evidence}\n\n"
        f"Question / claim: {question}\n\n"
        "Answer concisely using inline [n] citations:"
    )


@runtime_checkable
class LLMClient(Protocol):
    def answer(self, question: str, contexts: list[ContextDoc]) -> str: ...

    def stream(self, question: str, contexts: list[ContextDoc]) -> Iterator[str]: ...
