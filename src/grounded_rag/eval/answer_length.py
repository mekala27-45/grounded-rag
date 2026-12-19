"""Answer length report against citation support.

Long answers with thin citations are where unsupported claims hide.
Short answers with dense citations can still miss the question, but
that failure is visible. This report folds answer word counts and
citation counts into words per citation, names answers past a
support ratio, and reports the length distribution.

Word count is whitespace split as supplied. The ratio is a triage
signal for review, not a groundedness verdict.
"""

from __future__ import annotations

import statistics
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class AnswerLengthReport:
    """Length and citation support shape across answers."""

    answers: int
    median_words: float | None
    thin_support: tuple[str, ...] = ()
    uncited_long: tuple[str, ...] = ()
    max_words_per_citation: float = 120.0

    @property
    def thin_share(self) -> float | None:
        if not self.answers:
            return None
        return len(self.thin_support) / self.answers

    def to_dict(self) -> dict:
        return {
            "answers": self.answers,
            "median_words": self.median_words,
            "thin_support": list(self.thin_support),
            "thin_share": self.thin_share,
            "uncited_long": list(self.uncited_long),
            "max_words_per_citation": self.max_words_per_citation,
        }

    def to_markdown(self) -> str:
        return (
            "## Answer length and support\n\n"
            f"Answers: {self.answers}. Thin support: {len(self.thin_support)}. "
            f"Long and uncited: {len(self.uncited_long)}.\n"
        )


def answer_length_report(
    answers: Iterable[Mapping[str, Any]],
    *,
    max_words_per_citation: float = 120.0,
    long_words: int = 200,
) -> AnswerLengthReport:
    """Fold answer lengths and citations into support measures."""
    if max_words_per_citation <= 0:
        raise ValueError("max_words_per_citation must be positive")
    word_counts: list[int] = []
    thin: list[str] = []
    uncited_long: list[str] = []
    total = 0
    for answer in answers:
        if not isinstance(answer, Mapping):
            raise ValueError("answers must be mappings")
        total += 1
        words = answer.get("words", answer.get("word_count"))
        if words is None and isinstance(answer.get("text"), str):
            words = len(answer["text"].split())
        if isinstance(words, bool) or not isinstance(words, int) or words < 0:
            raise ValueError("answers need a word count or text")
        citations = answer.get("citations", answer.get("citation_count", 0))
        if isinstance(citations, list):
            citations = len(citations)
        if isinstance(citations, bool) or not isinstance(citations, int) or citations < 0:
            raise ValueError("citations must be a non negative count or list")
        identifier = answer.get("id", answer.get("answer_id"))
        label = str(identifier) if identifier is not None else "unknown"
        word_counts.append(words)
        if citations == 0:
            if words >= long_words:
                uncited_long.append(label)
                thin.append(label)
        elif words / citations > max_words_per_citation:
            thin.append(label)
    return AnswerLengthReport(
        answers=total,
        median_words=statistics.median(word_counts) if word_counts else None,
        thin_support=tuple(sorted(thin)),
        uncited_long=tuple(sorted(uncited_long)),
        max_words_per_citation=float(max_words_per_citation),
    )
