from __future__ import annotations

import pytest

from grounded_rag.eval.citation_coverage import citation_coverage_report

ANSWERS = [
    {"cited_collections": ["docs", "docs", "blog"]},
    {"cited_collections": ["docs"]},
    {"cited_collections": []},
]


def test_coverage_counts() -> None:
    report = citation_coverage_report(ANSWERS)
    assert report.answers == 3
    assert report.uncited_answers == 1
    assert report.citations == 4
    assert report.by_collection == {"blog": 1, "docs": 3}
    assert report.dominant == "docs"
    assert report.share("docs") == pytest.approx(0.75)


def test_silent_collections_named() -> None:
    report = citation_coverage_report(ANSWERS, known_collections=["docs", "blog", "wiki"])
    assert report.silent_collections == ("wiki",)


def test_single_collection_string() -> None:
    report = citation_coverage_report([{"collections": "docs"}])
    assert report.by_collection == {"docs": 1}


def test_no_answers() -> None:
    report = citation_coverage_report([])
    assert report.answers == 0
    assert report.dominant is None
    assert report.share("docs") is None


def test_bad_answer_rejected() -> None:
    with pytest.raises(ValueError, match="mappings"):
        citation_coverage_report(["nope"])  # type: ignore[list-item]


def test_markdown_names_dominant() -> None:
    assert "Dominant: docs" in citation_coverage_report(ANSWERS).to_markdown()
