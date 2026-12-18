"""Evidence span localization for claim verification.

Claim verification scores a sentence against the full text of every
document it cites. That score says whether support exists somewhere in
the cited set, but not where. This module localizes the support: for
each cited document it finds the single sentence span that covers the
most claim content words and reports exact character offsets into the
document text, so a reader or a user interface can highlight the exact
passage behind a claim.

Ranking is deterministic. Coverage of claim content words decides
first. Ties break toward a span that carries every claim number, then
toward a span whose negation presence matches the claim, then toward
more matched words, then toward the shorter span, then toward the
earlier offset. The same claim and documents always pick the same span.

This stays a lexical floor, like claim verification itself. A span can
share vocabulary with a claim and still not entail it, and a faithful
paraphrase can localize poorly. The span is evidence to inspect, not a
proof of support, and it never changes a verification verdict.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

_WORD = re.compile(r"[a-z][a-z\-']+")
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
_CITATION = re.compile(r"\[\d+\]")

# Kept in step with claim_verification so a span coverage number means
# the same thing as the verification support score.
_STOPWORDS = frozenset(
    """
    the a an and or of to in on for with by from as at is are was were be been
    being it its this that these those there their they them he she we you i
    than then so such into over under between within per via also can could
    may might will would should has have had having do does did done but if
    when while which who whom what where why how all any each other more most
    less very much many few own same only
    """.split()
)

_NEGATIONS = frozenset(
    "no not never none neither nor cannot without fails failed lack lacks "
    "absent unable ineffective can't won't doesn't didn't isn't aren't "
    "wasn't weren't shouldn't couldn't wouldn't hasn't haven't hadn't".split()
)


@dataclass(frozen=True)
class EvidenceSpan:
    """The best supporting sentence span inside one cited document.

    ``start`` and ``end`` are character offsets into the document text
    exactly as passed in, and ``text`` always equals
    ``document_text[start:end]``. ``coverage`` is the share of claim
    content words present in the span, in the range 0.0 to 1.0.
    """

    document_index: int
    sentence_index: int
    start: int
    end: int
    text: str
    coverage: float
    matched_words: tuple[str, ...]
    missing_words: tuple[str, ...]
    claim_numbers: tuple[str, ...]
    span_numbers: tuple[str, ...]
    numbers_present: bool
    claim_has_negation: bool
    negation_present: bool

    @property
    def negation_matches(self) -> bool:
        return self.claim_has_negation == self.negation_present

    def to_dict(self) -> dict[str, Any]:
        return {
            "document_index": self.document_index,
            "sentence_index": self.sentence_index,
            "start": self.start,
            "end": self.end,
            "text": self.text,
            "coverage": self.coverage,
            "matched_words": list(self.matched_words),
            "missing_words": list(self.missing_words),
            "claim_numbers": list(self.claim_numbers),
            "span_numbers": list(self.span_numbers),
            "numbers_present": self.numbers_present,
            "claim_has_negation": self.claim_has_negation,
            "negation_present": self.negation_present,
            "negation_matches": self.negation_matches,
        }


def _stem(word: str) -> str:
    word = word.strip("-'")
    for suffix in ("ingly", "edly", "ing", "ed", "es", "s"):
        if len(word) > len(suffix) + 3 and word.endswith(suffix):
            return word[: -len(suffix)]
    return word


def _content_words(text: str) -> set[str]:
    words = set()
    for raw in _WORD.findall(text.lower()):
        stem = _stem(raw)
        if len(stem) >= 3 and stem not in _STOPWORDS:
            words.add(stem)
    return words


def _canonical_number(raw: str) -> str:
    value = raw.replace(",", "")
    whole, dot, fraction = value.partition(".")
    whole = whole.lstrip("0") or "0"
    fraction = fraction.rstrip("0")
    return f"{whole}.{fraction}" if dot and fraction else whole


def _numbers(text: str) -> set[str]:
    return {_canonical_number(n) for n in _NUMBER.findall(text)}


def _has_negation(text: str) -> bool:
    return bool(set(_WORD.findall(text.lower())) & _NEGATIONS)


def _sentence_spans(text: str) -> list[tuple[int, int]]:
    """Sentence boundaries as trimmed (start, end) character offsets.

    A period between two digits is a decimal point, not a boundary.
    Abbreviations still split early; that only shortens a candidate
    span, it never moves an offset.
    """
    spans: list[tuple[int, int]] = []
    start = 0
    for pos, char in enumerate(text):
        if char == "\n":
            boundary = pos
        elif char in ".!?":
            before = text[pos - 1] if pos > 0 else ""
            after = text[pos + 1] if pos + 1 < len(text) else ""
            if char == "." and before.isdigit() and after.isdigit():
                continue
            if after and not after.isspace() and after not in "\"')]}":
                continue
            boundary = pos + 1
        else:
            continue
        _append_trimmed(spans, text, start, boundary)
        start = boundary
    _append_trimmed(spans, text, start, len(text))
    return spans


def _append_trimmed(spans: list[tuple[int, int]], text: str, start: int, end: int) -> None:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if start < end:
        spans.append((start, end))


def _normalize_documents(
    documents: Mapping[int, str] | Iterable[tuple[int, str]] | Iterable[str],
) -> list[tuple[int, str]]:
    if documents is None or isinstance(documents, str | bytes):
        raise TypeError("documents must be a mapping or an iterable of texts")
    raw_pairs: list[tuple[object, object]] = []
    if isinstance(documents, Mapping):
        raw_pairs = list(documents.items())
    else:
        for position, item in enumerate(documents, start=1):
            if isinstance(item, tuple):
                if len(item) != 2:
                    raise ValueError("document pairs must hold an index and a text")
                raw_pairs.append((item[0], item[1]))
            else:
                raw_pairs.append((position, item))
    items: list[tuple[int, str]] = []
    seen: set[int] = set()
    for index, text in raw_pairs:
        if isinstance(index, bool) or not isinstance(index, int) or index < 1:
            raise ValueError("document index must be a positive integer")
        if not isinstance(text, str):
            raise TypeError("document text must be a string")
        if index in seen:
            raise ValueError(f"duplicate document index: {index}")
        seen.add(index)
        items.append((index, text))
    return items


def _rank_key(span: EvidenceSpan) -> tuple[float, int, int, int, int, int, int]:
    # Higher is better on every element, so max() picks the winner and
    # every tie break stays explicit and deterministic.
    return (
        span.coverage,
        1 if span.numbers_present else 0,
        1 if span.negation_matches else 0,
        len(span.matched_words),
        -(span.end - span.start),
        -span.start,
        -span.document_index,
    )


def locate_evidence_spans(
    claim: str,
    documents: Mapping[int, str] | Iterable[tuple[int, str]] | Iterable[str],
) -> list[EvidenceSpan]:
    """Find the best supporting sentence span in each cited document.

    ``documents`` accepts a mapping of citation index to document text,
    an iterable of (index, text) pairs, or an iterable of texts, which
    are numbered from 1 in order. Spans come back in document order.
    A document with no sentence text contributes no span. An empty
    claim, or a claim with no content words once citation markers are
    stripped, returns an empty list. Invalid input raises TypeError or
    ValueError instead of returning a misleading span.
    """
    if not isinstance(claim, str):
        raise TypeError("claim must be a string")
    pairs = _normalize_documents(documents)
    claim_text = _CITATION.sub("", claim)
    claim_words = _content_words(claim_text)
    if not claim_words or not pairs:
        return []
    claim_numbers = _numbers(claim_text)
    claim_negation = _has_negation(claim_text)

    results: list[EvidenceSpan] = []
    for document_index, text in pairs:
        candidates: list[EvidenceSpan] = []
        for sentence_index, (start, end) in enumerate(_sentence_spans(text)):
            span_text = text[start:end]
            span_words = _content_words(span_text)
            matched = claim_words & span_words
            span_numbers = _numbers(span_text)
            candidates.append(
                EvidenceSpan(
                    document_index=document_index,
                    sentence_index=sentence_index,
                    start=start,
                    end=end,
                    text=span_text,
                    coverage=round(len(matched) / len(claim_words), 4),
                    matched_words=tuple(sorted(matched)),
                    missing_words=tuple(sorted(claim_words - span_words)),
                    claim_numbers=tuple(sorted(claim_numbers)),
                    span_numbers=tuple(sorted(span_numbers)),
                    numbers_present=claim_numbers <= span_numbers,
                    claim_has_negation=claim_negation,
                    negation_present=_has_negation(span_text),
                )
            )
        if candidates:
            results.append(max(candidates, key=_rank_key))
    return results


def best_evidence_span(
    claim: str,
    documents: Mapping[int, str] | Iterable[tuple[int, str]] | Iterable[str],
) -> EvidenceSpan | None:
    """Return the single best span across all cited documents, if any."""
    spans = locate_evidence_spans(claim, documents)
    if not spans:
        return None
    return max(spans, key=_rank_key)


__all__ = ["EvidenceSpan", "best_evidence_span", "locate_evidence_spans"]
