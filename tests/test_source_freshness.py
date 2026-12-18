from __future__ import annotations

import pytest

from grounded_rag.eval.source_freshness import source_freshness_report

NOW = 1_800_000_000.0
DAY = 86_400.0


def doc(age_days, collection="docs"):
    return {"published_at": NOW - age_days * DAY, "collection": collection}


def test_stale_share_and_median():
    report = source_freshness_report(
        [doc(10), doc(100), doc(400), doc(800)], now=NOW, window_days=365
    )
    assert report.stale == 2
    assert report.stale_share == 0.5
    assert report.median_age_days == pytest.approx(250.0)
    assert report.oldest_age_days == pytest.approx(800.0)


def test_undated_counted_apart():
    report = source_freshness_report([doc(10), {"collection": "docs"}], now=NOW)
    assert report.undated == 1
    assert report.stale_share == 0.0


def test_iso_dates_accepted():
    report = source_freshness_report([{"published_at": "2026-12-01T00:00:00Z"}], now=NOW)
    assert report.undated == 0


def test_by_collection_median():
    report = source_freshness_report([doc(10, "a"), doc(30, "a"), doc(900, "b")], now=NOW)
    assert report.by_collection["a"]["median_age_days"] == pytest.approx(20.0)
    assert report.by_collection["b"]["stale"] == 1


def test_empty_corpus():
    report = source_freshness_report([], now=NOW)
    assert report.total == 0
    assert report.stale_share is None


def test_bad_window_rejected():
    with pytest.raises(ValueError, match="window"):
        source_freshness_report([], now=NOW, window_days=0)
