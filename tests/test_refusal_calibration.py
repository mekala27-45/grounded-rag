from __future__ import annotations

import pytest

from grounded_rag.eval.refusal_calibration import calibrate_refusal_threshold

CASES = [
    (0.95, True),
    (0.9, True),
    (0.8, True),
    (0.6, True),
    (0.4, True),
    (0.7, False),
    (0.5, False),
    (0.3, False),
    (0.2, False),
    (0.1, False),
]


def test_sweep_counts_at_threshold():
    report = calibrate_refusal_threshold(CASES, thresholds=[0.65])
    point = report.points[0]
    assert point.answered_supported == 3
    assert point.answered_unsupported == 1
    assert point.refused_supported == 2
    assert point.refused_unsupported == 4
    assert point.precision == pytest.approx(0.75)
    assert point.recall == pytest.approx(0.6)


def test_best_f1_threshold_found():
    report = calibrate_refusal_threshold(CASES)
    assert report.best_f1 is not None
    assert report.best_f1.f1 == max(p.f1 for p in report.points if p.f1 is not None)


def test_zero_leak_threshold_costs_recall():
    report = calibrate_refusal_threshold(CASES)
    leak = report.zero_leak
    assert leak is not None
    assert leak.answered_unsupported == 0
    assert leak.threshold == pytest.approx(0.8)
    assert leak.recall == pytest.approx(0.6)


def test_mapping_cases_accepted():
    report = calibrate_refusal_threshold(
        [
            {"score": 0.9, "supported": True},
            {"sufficiency": 0.2, "answerable": False},
        ],
        thresholds=[0.5],
    )
    assert report.cases == 2
    assert report.points[0].answered_supported == 1


def test_empty_cases_have_no_best_threshold():
    report = calibrate_refusal_threshold([])
    assert report.cases == 0
    assert report.best_f1 is None
    assert report.zero_leak is None


def test_single_label_set_has_no_best_threshold():
    report = calibrate_refusal_threshold([(0.9, True), (0.8, True)])
    assert report.best_f1 is None
    assert report.unsupported == 0


def test_refuse_everything_point_included_by_default():
    report = calibrate_refusal_threshold(CASES)
    last = report.points[-1]
    assert last.answered_supported == 0
    assert last.precision is None


def test_out_of_range_scores_rejected():
    with pytest.raises(ValueError, match="within"):
        calibrate_refusal_threshold([(1.5, True)])
    with pytest.raises(ValueError, match="within"):
        calibrate_refusal_threshold(CASES, thresholds=[2.0])


def test_non_boolean_label_rejected():
    with pytest.raises(ValueError, match="boolean"):
        calibrate_refusal_threshold([(0.9, "yes")])


def test_markdown_table_rendered():
    text = calibrate_refusal_threshold(CASES, thresholds=[0.5]).to_markdown()
    assert "Refusal threshold calibration" in text
    assert "0.500" in text


def test_dict_form_names_thresholds():
    payload = calibrate_refusal_threshold(CASES).to_dict()
    assert payload["zero_leak_threshold"] == pytest.approx(0.8)
    assert payload["cases"] == 10
