from __future__ import annotations

import pytest

from grounded_rag.eval.citation_density import citation_density_report


def answer(answer_id, claims, words=100):
    return {"id": answer_id, "words": words, "claims": [{"citations": cited} for cited in claims]}


def test_density_measures():
    report = citation_density_report([answer("a", [["d1"], ["d2"], []])])
    measured = report.answers[0]
    assert measured.citations_per_claim == pytest.approx(2 / 3)
    assert measured.uncited_claims == 1
    assert measured.citations_per_100_words == pytest.approx(2.0)


def test_below_floor_named():
    report = citation_density_report(
        [
            answer("thin", [["d1"], [], [], []]),
            answer("rich", [["d1"], ["d2"]]),
        ]
    )
    assert report.below_floor == ("thin",)


def test_single_source_concentration_named():
    report = citation_density_report(
        [
            answer("echo", [["d1"], ["d1"], ["d1"], ["d1"]]),
            answer("spread", [["d1"], ["d2"], ["d3"], ["d4"]]),
        ]
    )
    assert report.concentrated == ("echo",)
    assert report.answers[0].top_source_share == 1.0


def test_empty_batch():
    report = citation_density_report([])
    assert report.mean_citations_per_claim is None
    assert report.below_floor == ()


def test_answer_without_claims():
    report = citation_density_report([answer("empty", [])])
    assert report.answers[0].citations_per_claim is None


def test_bad_inputs_rejected():
    with pytest.raises(ValueError, match="claims"):
        citation_density_report([{"id": "a"}])
    with pytest.raises(ValueError, match="ceiling"):
        citation_density_report([], concentration_ceiling=2.0)


def test_markdown_names_counts():
    text = citation_density_report([answer("a", [["d1"]])]).to_markdown()
    assert "Answers: 1" in text
