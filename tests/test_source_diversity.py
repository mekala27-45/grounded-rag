from __future__ import annotations

import pytest

from grounded_rag.eval.source_diversity import source_diversity_report

ANSWERS = [
    {"id": "broad", "cited_documents": ["a", "b", "c"]},
    {"id": "narrow", "cited_documents": ["a", "a", "a"]},
    {"id": "pair", "cited_documents": ["a", "b"]},
    {"id": "bare", "cited_documents": []},
]


def test_diversity_shape() -> None:
    report = source_diversity_report(ANSWERS)
    assert report.answers == 4
    assert report.cited_answers == 3
    assert report.single_source == ("narrow",)
    assert report.median_sources == pytest.approx(2.0)


def test_single_source_share() -> None:
    assert source_diversity_report(ANSWERS).single_source_share == pytest.approx(1 / 3)


def test_distribution_counts() -> None:
    report = source_diversity_report(ANSWERS)
    assert report.distribution == {1: 1, 2: 1, 3: 1}


def test_no_answers() -> None:
    report = source_diversity_report([])
    assert report.answers == 0
    assert report.single_source_share is None


def test_markdown_counts() -> None:
    assert "Single source: 1" in source_diversity_report(ANSWERS).to_markdown()
