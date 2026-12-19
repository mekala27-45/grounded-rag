from __future__ import annotations

import pytest

from grounded_rag.eval.chunk_shape import chunk_shape_report

CHUNKS = [
    {"id": "a", "length": 50},
    {"id": "b", "length": 800},
    {"id": "c", "length": 1200},
    {"id": "d", "length": 9000},
]


def test_band_counts():
    report = chunk_shape_report(CHUNKS)
    assert report.chunks == 4
    assert report.undersized == 1
    assert report.oversized == 1
    assert report.outside_band_share == 0.5


def test_median_and_longest():
    report = chunk_shape_report(CHUNKS)
    assert report.median_length == pytest.approx(1000.0)
    assert report.longest[0] == ("d", 9000)


def test_text_length_accepted():
    report = chunk_shape_report([{"id": "x", "text": "hello world"}])
    assert report.chunks == 1
    assert report.undersized == 1


def test_empty_index():
    report = chunk_shape_report([])
    assert report.chunks == 0
    assert report.outside_band_share is None


def test_bad_band_rejected():
    with pytest.raises(ValueError, match="band"):
        chunk_shape_report([], band=(2000, 200))


def test_missing_length_rejected():
    with pytest.raises(ValueError, match="length"):
        chunk_shape_report([{"id": "x"}])
