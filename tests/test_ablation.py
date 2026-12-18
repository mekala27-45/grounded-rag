from __future__ import annotations

import json
from collections.abc import Iterator

import pytest

from grounded_rag.eval.ablation import (
    EvalQuestion,
    reference_score,
    run_paired_ablation,
)
from grounded_rag.llm.base import ContextDoc
from grounded_rag.rag.pipeline import RAGPipeline, RAGResult
from grounded_rag.types import ScoredDoc


class FakeLLM:
    """Canned answers keyed by question; records every call it receives."""

    def __init__(self, answers: dict[str, str]) -> None:
        self.answers = answers
        self.calls: list[tuple[str, list[ContextDoc]]] = []

    def answer(self, question: str, contexts: list[ContextDoc]) -> str:
        self.calls.append((question, contexts))
        return self.answers[question]

    def stream(self, question: str, contexts: list[ContextDoc]) -> Iterator[str]:
        yield self.answer(question, contexts)


class FakePipeline:
    """Duck-typed pipeline returning canned grounded results per question."""

    def __init__(self, results: dict[str, RAGResult], llm: FakeLLM) -> None:
        self.results = results
        self.llm = llm
        self.asked: list[str] = []

    def answer(self, question: str) -> RAGResult:
        self.asked.append(question)
        return self.results[question]


def _result(question: str, answer: str, *, sufficient: bool = True) -> RAGResult:
    contexts = [ScoredDoc("d1", "Title", "Evidence text.", 0.9)] if sufficient else []
    return RAGResult(question, answer, contexts, sufficient)


def _questions() -> list[EvalQuestion]:
    return [
        EvalQuestion("q1", "Does vitamin D help?", "Vitamin D reduces respiratory infections."),
        EvalQuestion("q2", "Do statins help?", "Statins lower LDL cholesterol."),
        EvalQuestion("q3", "Does sleep help?", "Sleep improves memory consolidation."),
    ]


def _fake_pipeline() -> tuple[FakePipeline, FakeLLM]:
    # q1: grounded wins. q2: no-context wins. q3: identical answers tie.
    llm = FakeLLM(
        {
            "Does vitamin D help?": "Exercise improves mood and energy levels [3].",
            "Do statins help?": "Statins lower LDL cholesterol.",
            "Does sleep help?": "Sleep improves memory consolidation.",
        }
    )
    pipeline = FakePipeline(
        {
            "Does vitamin D help?": _result(
                "Does vitamin D help?", "Vitamin D reduces respiratory infections [1]."
            ),
            "Do statins help?": _result(
                "Do statins help?", "I do not have sufficient evidence.", sufficient=False
            ),
            "Does sleep help?": _result(
                "Does sleep help?", "Sleep improves memory consolidation [1]."
            ),
        },
        llm,
    )
    return pipeline, llm


def test_reference_score_hand_computed() -> None:
    # Answer content words: statins, lower, cholesterol (3).
    # Reference content words: statins, lower, ldl, cholesterol (4). Overlap 3.
    f1, precision, recall = reference_score(
        "Statins lower cholesterol [1].", "Statins lower LDL cholesterol."
    )
    assert precision == pytest.approx(1.0)
    assert recall == pytest.approx(0.75)
    assert f1 == pytest.approx(2 * 0.75 / 1.75)


def test_reference_score_strips_citations_and_handles_empty() -> None:
    assert reference_score("[1] [2]", "Statins lower LDL cholesterol.") == (0.0, 0.0, 0.0)
    assert reference_score("", "Statins lower LDL cholesterol.") == (0.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="no scoreable"):
        reference_score("anything", "the and of")


def test_paired_ablation_win_loss_tie_and_aggregate() -> None:
    pipeline, _llm = _fake_pipeline()
    report = run_paired_ablation(pipeline, _questions(), bootstrap_iterations=500)  # type: ignore[arg-type]

    assert [row.outcome for row in report.questions] == ["win", "loss", "tie"]
    assert (report.wins, report.ties, report.losses) == (1, 1, 1)
    assert report.win_rate == pytest.approx(1 / 3)
    q1, q2, q3 = report.questions
    assert q1.grounded.score == pytest.approx(1.0)
    assert q1.delta > 0.0
    assert q2.grounded.sufficient is False
    assert q2.delta < 0.0
    assert q3.delta == pytest.approx(0.0)
    assert report.mean_delta == pytest.approx(report.mean_grounded - report.mean_no_context)
    assert report.grounded_refusal_rate == pytest.approx(1 / 3)


def test_citation_presence_per_mode() -> None:
    pipeline, _llm = _fake_pipeline()
    report = run_paired_ablation(pipeline, _questions(), bootstrap_iterations=500)  # type: ignore[arg-type]

    # Grounded cites on q1 and q3; the q2 refusal cites nothing.
    assert report.grounded_citation_rate == pytest.approx(2 / 3)
    # Only q1 cites with no context, and that citation is invalid by construction.
    assert report.no_context_citation_rate == pytest.approx(1 / 3)
    assert report.no_context_invalid_citation_rate == pytest.approx(1 / 3)
    q1 = report.questions[0]
    assert q1.grounded.citations == [1]
    assert q1.grounded.invalid_citations == []
    assert q1.no_context.citations == [3]
    assert q1.no_context.invalid_citations == [3]
    assert q1.grounded.context_doc_ids == ["d1"]
    assert q1.no_context.context_doc_ids == []


def test_same_question_and_empty_context_for_no_context_mode() -> None:
    pipeline, llm = _fake_pipeline()
    run_paired_ablation(pipeline, _questions(), bootstrap_iterations=500)  # type: ignore[arg-type]

    assert pipeline.asked == [item.question for item in _questions()]
    assert [question for question, _ in llm.calls] == pipeline.asked
    assert all(contexts == [] for _question, contexts in llm.calls)


def test_bootstrap_and_serializable_report() -> None:
    pipeline, _llm = _fake_pipeline()
    report = run_paired_ablation(pipeline, _questions(), bootstrap_iterations=500)  # type: ignore[arg-type]

    assert report.bootstrap is not None
    assert report.bootstrap.baseline == "no_context"
    assert report.bootstrap.candidate == "grounded"
    assert report.bootstrap.mean_difference == pytest.approx(report.mean_delta)
    assert (report.bootstrap.wins, report.bootstrap.ties, report.bootstrap.losses) == (1, 1, 1)
    payload = json.dumps(report.to_dict())
    assert '"win_rate"' in payload
    markdown = report.render_markdown()
    assert "| q1 | 1.000 |" in markdown
    assert "1W/1T/1L" in markdown


def test_single_question_has_no_bootstrap() -> None:
    pipeline, _llm = _fake_pipeline()
    report = run_paired_ablation(pipeline, _questions()[:1])  # type: ignore[arg-type]
    assert report.bootstrap is None
    assert report.median_delta == pytest.approx(report.mean_delta)


def test_validation_rejects_bad_inputs() -> None:
    pipeline, _llm = _fake_pipeline()
    with pytest.raises(ValueError, match="at least one"):
        run_paired_ablation(pipeline, [])  # type: ignore[arg-type]
    duplicate = _questions()[:1] * 2
    with pytest.raises(ValueError, match="Duplicate"):
        run_paired_ablation(pipeline, duplicate)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="needs a qid"):
        run_paired_ablation(pipeline, [EvalQuestion("q9", "Question?", "  ")])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="tie_epsilon"):
        run_paired_ablation(pipeline, _questions(), tie_epsilon=-0.1)  # type: ignore[arg-type]


def test_custom_scorer_and_range_check() -> None:
    pipeline, _llm = _fake_pipeline()
    report = run_paired_ablation(
        pipeline,  # type: ignore[arg-type]
        _questions(),
        scorer=lambda answer, reference: (
            1.0 if answer.split(" [")[0].rstrip(".") in reference else 0.0
        ),
        bootstrap_iterations=500,
    )
    assert report.questions[0].grounded.precision is None
    assert report.bootstrap is not None
    assert report.bootstrap.metric == "custom reference score"
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        run_paired_ablation(pipeline, _questions()[:1], scorer=lambda a, r: 1.5)  # type: ignore[arg-type]


def test_real_pipeline_grounded_beats_no_context(pipeline: RAGPipeline) -> None:
    questions = [
        EvalQuestion(
            "vitd",
            "vitamin D respiratory infection supplementation",
            "Vitamin D supplementation reduces the risk of acute respiratory infections "
            "in deficient adults.",
            reference_doc_ids=("d1",),
        ),
        EvalQuestion(
            "statins",
            "statins cholesterol cardiovascular",
            "Statins lower LDL cholesterol and reduce major cardiovascular events.",
            reference_doc_ids=("d3",),
        ),
    ]
    report = run_paired_ablation(pipeline, questions, bootstrap_iterations=500)

    # The stub model extracts cited evidence when grounded and cannot answer
    # with no context, so grounding must win both questions outright.
    assert report.wins == 2
    assert report.mean_grounded > report.mean_no_context
    assert report.grounded_citation_rate == 1.0
    assert report.no_context_citation_rate == 0.0
    assert report.questions[0].grounded.context_doc_ids[0] == "d1"
    assert report.questions[0].reference_doc_ids == ["d1"]
