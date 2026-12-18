"""Paired grounded vs no-context ablation against verified references.

Retrieval metrics prove the right documents rank well. They do not prove the
retrieved context changes the answer for the better. This module closes that
gap the direct way: every eval question is answered twice by the same model,
once through the full grounded pipeline (retrieve, pack, verify, refuse when
weak) and once with no context at all, and both answers are scored against
the same verified reference answer for that question.

Pairing is the point. The per-question delta (grounded minus no-context),
the win/loss/tie counts, and a paired bootstrap over those deltas separate a
real grounding lift from questions that are simply easy or hard for the
model either way. Citation presence is reported per mode too: grounded
answers should cite, and any citation in a no-context answer points at
evidence the model never saw, so it counts as invalid by construction.

The default score is content-word F1 against the reference, with citation
markers stripped before scoring. It is a lexical floor, not entailment: a
correct paraphrase with little shared vocabulary scores low in both modes,
which is why the delta and the win/loss split carry the conclusion rather
than either raw mean. A caller with a stricter verified scorer can pass one
in; it receives (answer, reference) and must return a score in [0, 1].
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from statistics import median
from typing import TYPE_CHECKING

from grounded_rag.eval.comparison import PairedComparison, paired_bootstrap
from grounded_rag.rag.guardrails import extract_citations, validate_citations

if TYPE_CHECKING:
    from grounded_rag.llm.base import LLMClient
    from grounded_rag.rag.pipeline import RAGPipeline

Scorer = Callable[[str, str], float]

_WORD = re.compile(r"[a-z0-9][a-z0-9\-']*")
_CITATION = re.compile(r"\[\d+\]")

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


@dataclass(frozen=True)
class EvalQuestion:
    """One eval question with its verified reference answer."""

    qid: str
    question: str
    reference: str
    # Documents the reference was verified against, when known. Recorded in
    # the report so a grounded win can be traced back to its evidence.
    reference_doc_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class ModeResult:
    """One mode's answer to one question, scored against the reference."""

    mode: str  # "grounded" | "no_context"
    answer: str
    score: float
    # Lexical precision/recall behind the default F1; None with a custom scorer.
    precision: float | None
    recall: float | None
    citations: list[int]
    invalid_citations: list[int]
    context_doc_ids: list[str] = field(default_factory=list)
    # Grounded mode only: whether the pipeline shipped an answer or refused.
    sufficient: bool | None = None

    @property
    def has_citation(self) -> bool:
        return bool(self.citations)


@dataclass(frozen=True)
class QuestionAblation:
    """Both modes on one question, plus the paired comparison."""

    qid: str
    question: str
    reference: str
    reference_doc_ids: list[str]
    grounded: ModeResult
    no_context: ModeResult
    delta: float  # grounded score minus no-context score
    outcome: str  # "win" | "loss" | "tie", from the grounded side


@dataclass(frozen=True)
class AblationReport:
    """Per-question rows and the aggregate grounding lift."""

    questions: list[QuestionAblation]
    mean_grounded: float
    mean_no_context: float
    mean_delta: float
    median_delta: float
    wins: int
    ties: int
    losses: int
    grounded_citation_rate: float
    no_context_citation_rate: float
    no_context_invalid_citation_rate: float
    grounded_refusal_rate: float
    # Paired bootstrap over the per-question deltas; None below two questions,
    # where an interval would be invented rather than measured.
    bootstrap: PairedComparison | None = None

    @property
    def win_rate(self) -> float:
        return self.wins / len(self.questions) if self.questions else 0.0

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["win_rate"] = self.win_rate
        return data

    def render_markdown(self) -> str:
        """A compact table a reader can paste into a report or pull request."""
        lines = [
            "| Question | Grounded | No context | Delta | Outcome | Grounded cites |",
            "|---|---:|---:|---:|---|---|",
        ]
        for row in self.questions:
            cites = ", ".join(f"[{c}]" for c in row.grounded.citations) or "none"
            lines.append(
                f"| {row.qid} | {row.grounded.score:.3f} | {row.no_context.score:.3f} "
                f"| {row.delta:+.3f} | {row.outcome} | {cites} |"
            )
        lines.append(
            f"| **Mean ({len(self.questions)} questions)** | **{self.mean_grounded:.3f}** "
            f"| **{self.mean_no_context:.3f}** | **{self.mean_delta:+.3f}** "
            f"| {self.wins}W/{self.ties}T/{self.losses}L | "
            f"{self.grounded_citation_rate:.0%} cited |"
        )
        return "\n".join(lines)


def _content_tokens(text: str) -> Counter[str]:
    stripped = _CITATION.sub(" ", text.lower())
    return Counter(
        token.strip("-'")
        for token in _WORD.findall(stripped)
        if len(token.strip("-'")) >= 3 and token.strip("-'") not in _STOPWORDS
    )


def reference_score(answer: str, reference: str) -> tuple[float, float, float]:
    """Content-word (F1, precision, recall) of an answer vs its reference.

    Citation markers never earn credit: citing [1] is checked separately as
    citation presence, so the score measures answer content only.
    """
    reference_tokens = _content_tokens(reference)
    if not reference_tokens:
        raise ValueError("Reference answer has no scoreable content words.")
    answer_tokens = _content_tokens(answer)
    if not answer_tokens:
        return 0.0, 0.0, 0.0
    overlap = sum((answer_tokens & reference_tokens).values())
    precision = overlap / sum(answer_tokens.values())
    recall = overlap / sum(reference_tokens.values())
    if precision + recall == 0.0:
        return 0.0, precision, recall
    return 2.0 * precision * recall / (precision + recall), precision, recall


def _score_mode(
    mode: str,
    answer: str,
    reference: str,
    *,
    n_contexts: int,
    context_doc_ids: list[str],
    sufficient: bool | None,
    scorer: Scorer | None,
) -> ModeResult:
    precision: float | None
    recall: float | None
    if scorer is None:
        score, precision, recall = reference_score(answer, reference)
    else:
        score = scorer(answer, reference)
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise ValueError(f"Custom scorer returned {score!r}; expected a score in [0, 1].")
        precision = None
        recall = None
    _valid, invalid = validate_citations(answer, n_contexts)
    return ModeResult(
        mode=mode,
        answer=answer,
        score=score,
        precision=precision,
        recall=recall,
        citations=extract_citations(answer),
        invalid_citations=invalid,
        context_doc_ids=context_doc_ids,
        sufficient=sufficient,
    )


def run_paired_ablation(
    pipeline: RAGPipeline,
    questions: Sequence[EvalQuestion],
    *,
    llm: LLMClient | None = None,
    scorer: Scorer | None = None,
    tie_epsilon: float = 1e-9,
    bootstrap_iterations: int = 10_000,
    bootstrap_seed: int = 42,
    bootstrap_confidence: float = 0.95,
) -> AblationReport:
    """Answer every question grounded and with no context; compare per question.

    The grounded side runs the full pipeline, so refusals and claim drops
    count against it exactly as a user would experience them. The no-context
    side calls the same model with an empty context list: same question,
    same model, only the evidence differs. Pass ``llm`` only to override the
    model both sides share; by default it is the pipeline's own model.
    """
    if not questions:
        raise ValueError("Paired ablation needs at least one eval question.")
    if tie_epsilon < 0.0 or not math.isfinite(tie_epsilon):
        raise ValueError("tie_epsilon must be a finite, non-negative number.")
    seen: set[str] = set()
    for item in questions:
        if not item.qid.strip() or not item.question.strip() or not item.reference.strip():
            raise ValueError("Every eval question needs a qid, a question, and a reference.")
        if item.qid in seen:
            raise ValueError(f"Duplicate eval question id {item.qid!r}.")
        seen.add(item.qid)

    model = llm if llm is not None else pipeline.llm
    rows: list[QuestionAblation] = []
    for item in questions:
        grounded_result = pipeline.answer(item.question)
        grounded = _score_mode(
            "grounded",
            grounded_result.answer,
            item.reference,
            n_contexts=len(grounded_result.contexts),
            context_doc_ids=[doc.doc_id for doc in grounded_result.contexts],
            sufficient=grounded_result.sufficient,
            scorer=scorer,
        )
        no_context = _score_mode(
            "no_context",
            model.answer(item.question, []),
            item.reference,
            n_contexts=0,
            context_doc_ids=[],
            sufficient=None,
            scorer=scorer,
        )
        delta = grounded.score - no_context.score
        outcome = "tie" if abs(delta) <= tie_epsilon else ("win" if delta > 0.0 else "loss")
        rows.append(
            QuestionAblation(
                qid=item.qid,
                question=item.question,
                reference=item.reference,
                reference_doc_ids=list(item.reference_doc_ids),
                grounded=grounded,
                no_context=no_context,
                delta=delta,
                outcome=outcome,
            )
        )

    n = len(rows)
    bootstrap = None
    if n >= 2:
        bootstrap = paired_bootstrap(
            {row.qid: row.no_context.score for row in rows},
            {row.qid: row.grounded.score for row in rows},
            metric="reference F1" if scorer is None else "custom reference score",
            baseline="no_context",
            candidate="grounded",
            iterations=bootstrap_iterations,
            seed=bootstrap_seed,
            confidence=bootstrap_confidence,
        )
    return AblationReport(
        questions=rows,
        mean_grounded=sum(row.grounded.score for row in rows) / n,
        mean_no_context=sum(row.no_context.score for row in rows) / n,
        mean_delta=sum(row.delta for row in rows) / n,
        median_delta=median(row.delta for row in rows),
        wins=sum(1 for row in rows if row.outcome == "win"),
        ties=sum(1 for row in rows if row.outcome == "tie"),
        losses=sum(1 for row in rows if row.outcome == "loss"),
        grounded_citation_rate=sum(1 for row in rows if row.grounded.has_citation) / n,
        no_context_citation_rate=sum(1 for row in rows if row.no_context.has_citation) / n,
        no_context_invalid_citation_rate=(
            sum(1 for row in rows if row.no_context.invalid_citations) / n
        ),
        grounded_refusal_rate=sum(1 for row in rows if row.grounded.sufficient is False) / n,
        bootstrap=bootstrap,
    )
