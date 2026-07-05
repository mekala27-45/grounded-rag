"""A deterministic, dependency-free 'LLM' for tests and no-key demos.

It doesn't generate — it extracts. It stitches the leading sentence of the top
contexts into a cited answer, so the pipeline, guardrail, and citation-validation
logic can be exercised offline and reproducibly.
"""

from __future__ import annotations

from collections.abc import Iterator

from grounded_rag.llm.base import ContextDoc


class StubLLM:
    def __init__(self, max_sentences: int = 2) -> None:
        self.max_sentences = max_sentences

    def answer(self, question: str, contexts: list[ContextDoc]) -> str:
        if not contexts:
            return "I cannot answer from the evidence provided."
        parts = []
        for c in contexts[: self.max_sentences]:
            sentence = c.text.split(". ")[0].strip().rstrip(".")
            parts.append(f"{sentence} [{c.index}].")
        return "Based on the retrieved evidence: " + " ".join(parts)

    def stream(self, question: str, contexts: list[ContextDoc]) -> Iterator[str]:
        for token in self.answer(question, contexts).split(" "):
            yield token + " "
