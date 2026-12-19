from __future__ import annotations

import pytest

from grounded_rag.eval.refusal_mix import refusal_mix_report

OUTCOMES = (
    [{"collection": "docs", "refused": False}] * 18
    + [{"collection": "docs", "refused": True}] * 2
    + [{"collection": "wiki", "refused": True}] * 4
    + [{"collection": "wiki", "refused": False}] * 1
)


def test_mix_rates() -> None:
    report = refusal_mix_report(OUTCOMES)
    assert report.questions == 25
    assert report.refusals == 6
    assert report.refusal_rate == pytest.approx(0.24)
    assert report.collections[0].collection == "wiki"


def test_hot_collection_named() -> None:
    assert refusal_mix_report(OUTCOMES).hot_collections == ("wiki",)


def test_no_refusals() -> None:
    report = refusal_mix_report([{"collection": "docs", "refused": False}])
    assert report.refusal_rate == 0.0
    assert report.hot_collections == ()


def test_empty_outcomes() -> None:
    report = refusal_mix_report([])
    assert report.questions == 0
    assert report.refusal_rate is None


def test_bad_outcome_rejected() -> None:
    with pytest.raises(ValueError, match="refused"):
        refusal_mix_report([{"collection": "docs"}])
