"""Claim support verification: does the cited evidence back the sentence?

Citation validation only proves a cited number exists. A model can cite a
real document for a claim that document never makes, flip a negation, or
change a number. This module checks each answer sentence against the
documents it cites, deterministically and offline:

- content word overlap between the sentence and its cited documents,
- every number in the sentence present in the cited documents,
- a negation in the sentence present in the cited documents.

Sentences that fail, and sentences with no citation at all, are dropped by
the revise step. What survives is the answer. If nothing survives, the
caller refuses instead of shipping an unsupported answer.

This is a lexical floor, not entailment. A faithful paraphrase with little
shared vocabulary can score low and be dropped. The threshold is
configurable and every claim reports its score and reason, so the tradeoff
stays visible instead of silent.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from grounded_rag.llm.base import ContextDoc
from grounded_rag.rag.evidence_spans import EvidenceSpan, locate_evidence_spans
from grounded_rag.rag.guardrails import extract_citations

_WORD = re.compile(r"[a-z][a-z\-']+")
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
_SENTENCE = re.compile(r"[^.!?\n]+[.!?]?")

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
    "absent unable ineffective".split()
)


@dataclass(frozen=True)
class ClaimCheck:
    """One answer sentence and how it fared against its cited evidence."""

    claim: str
    citations: list[int]
    supported: bool
    support_score: float
    reason: str  # supported | uncited | invalid_citation | low_overlap |
    #              number_mismatch | negation_mismatch
    # Best supporting sentence span per cited document, with offsets
    # into that document text. Empty when no citation resolves.
    evidence_spans: tuple[EvidenceSpan, ...] = ()


@dataclass
class Verification:
    answer: str
    checks: list[ClaimCheck] = field(default_factory=list)

    @property
    def dropped(self) -> list[ClaimCheck]:
        return [c for c in self.checks if not c.supported]

    @property
    def revised(self) -> bool:
        return bool(self.dropped)

    @property
    def kept_citations(self) -> list[int]:
        kept: set[int] = set()
        for check in self.checks:
            if check.supported:
                kept.update(check.citations)
        return sorted(kept)


def _stem(word: str) -> str:
    word = word.strip("-'")
    for suffix in ("ingly", "edly", "ing", "edly", "ed", "es", "s"):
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


def _numbers(text: str) -> set[str]:
    return {n.replace(",", "").rstrip(".") for n in _NUMBER.findall(text)}


def _sentences(answer: str) -> list[str]:
    parts = []
    for line in answer.splitlines():
        line = line.strip().lstrip("-*0123456789. ").strip()
        if not line:
            continue
        for match in _SENTENCE.findall(line):
            sentence = match.strip()
            if sentence:
                parts.append(sentence)
    return parts


def _check_sentence(sentence: str, by_index: dict[int, ContextDoc], threshold: float) -> ClaimCheck:
    citations = extract_citations(sentence)
    if not citations:
        return ClaimCheck(sentence, [], False, 0.0, "uncited")
    if any(c not in by_index for c in citations):
        return ClaimCheck(sentence, citations, False, 0.0, "invalid_citation")

    evidence = "\n".join(f"{by_index[c].title}\n{by_index[c].text}" for c in citations)
    spans = tuple(locate_evidence_spans(sentence, {c: by_index[c].text for c in citations}))
    claim_words = _content_words(re.sub(r"\[\d+\]", "", sentence))
    evidence_words = _content_words(evidence)
    if not claim_words:
        return ClaimCheck(sentence, citations, False, 0.0, "low_overlap", spans)
    score = len(claim_words & evidence_words) / len(claim_words)

    claim_numbers = _numbers(re.sub(r"\[\d+\]", "", sentence))
    if claim_numbers and not claim_numbers <= _numbers(evidence):
        return ClaimCheck(sentence, citations, False, round(score, 4), "number_mismatch", spans)

    claim_negations = _content_words(sentence) & _NEGATIONS
    raw_claim = set(_WORD.findall(sentence.lower()))
    if (claim_negations or raw_claim & _NEGATIONS) and not (
        set(_WORD.findall(evidence.lower())) & _NEGATIONS
    ):
        return ClaimCheck(sentence, citations, False, round(score, 4), "negation_mismatch", spans)

    if score < threshold:
        return ClaimCheck(sentence, citations, False, round(score, 4), "low_overlap", spans)
    return ClaimCheck(sentence, citations, True, round(score, 4), "supported", spans)


def verify_answer(
    answer: str, contexts: list[ContextDoc], *, threshold: float = 0.35
) -> Verification:
    """Verify each sentence and return the revised answer plus the checks.

    The revised answer keeps supported sentences in order. An empty revised
    answer means no claim survived and the caller should refuse.
    """
    by_index = {c.index: c for c in contexts}
    checks = [_check_sentence(s, by_index, threshold) for s in _sentences(answer)]
    kept = [c.claim for c in checks if c.supported]
    return Verification(answer=" ".join(kept), checks=checks)
