"""Core domain types shared across modules."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    text: str

    @property
    def content(self) -> str:
        """Title + body — what gets embedded and shown as evidence."""
        return f"{self.title}\n{self.text}".strip()


@dataclass(frozen=True)
class ScoredDoc:
    doc_id: str
    title: str
    text: str
    score: float
