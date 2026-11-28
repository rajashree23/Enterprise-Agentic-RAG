from datetime import UTC, datetime

import pytest

pytest.importorskip("deepeval")

from ..metrics import METRIC_NAMES, RUBRIC_VERSION
from .dataset import load_judge_calibration_dataset
from .evaluate import evaluate_judge_calibration


class LabelFollowingMetric:
    def __init__(self, name: str, expected_verdicts: dict[str, bool]):
        self.name = name
        self.expected_verdicts = iter(expected_verdicts.values())
        self.threshold = 0.7
        self.score = None
        self.reason = None

    def measure(self, test_case):
        expected_pass = next(self.expected_verdicts)
        self.score = 1.0 if expected_pass else 0.0
        self.reason = "Synthetic calibration result."
        return self.score

    def is_successful(self):
        return self.score >= self.threshold


def test_calibration_dataset_has_positive_and_negative_labels_per_metric():
    dataset = load_judge_calibration_dataset()

    assert dataset.calibration_version == "1.0.0"
    for metric_name in METRIC_NAMES:
        verdicts = {case.expected_verdicts[metric_name] for case in dataset.cases}
        assert verdicts == {False, True}


def test_calibration_report_measures_agreement():
    dataset = load_judge_calibration_dataset()
    metrics = [
        LabelFollowingMetric(
            metric_name,
            {
                case.case_id: case.expected_verdicts[metric_name]
                for case in dataset.cases
            },
        )
        for metric_name in METRIC_NAMES
    ]

    report = evaluate_judge_calibration(
        dataset,
        metrics,
        judge_model="synthetic-judge",
        created_at=datetime(2026, 11, 6, tzinfo=UTC),
    )

    assert report.rubric_version == RUBRIC_VERSION
    assert report.agreement_count == report.total_verdicts == 30
    assert report.agreement_rate == 1.0
    assert not report.release_gate_enabled
