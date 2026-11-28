from collections.abc import Sequence
from datetime import UTC, datetime

from deepeval.test_case import LLMTestCase

from ..evaluate import EvaluationMetric
from ..metrics import RUBRIC_VERSION
from .dataset import JudgeCalibrationDataset
from .report import (
    CalibrationCaseResult,
    CalibrationMetricResult,
    JudgeCalibrationReport,
)


def evaluate_judge_calibration(
    dataset: JudgeCalibrationDataset,
    metrics: Sequence[EvaluationMetric],
    *,
    judge_model: str,
    created_at: datetime | None = None,
) -> JudgeCalibrationReport:
    case_results = []
    agreement_count = 0
    total_verdicts = 0

    for case in dataset.cases:
        test_case = LLMTestCase(
            input=case.query,
            actual_output=case.output.model_dump_json(indent=2),
            context=case.reference_requirements,
        )
        metric_results = []

        for metric in metrics:
            metric.measure(test_case)
            if metric.score is None:
                raise RuntimeError(f"Metric {metric.name!r} did not return a score")

            expected_pass = case.expected_verdicts[metric.name]
            actual_pass = metric.is_successful()
            agrees = actual_pass == expected_pass
            agreement_count += int(agrees)
            total_verdicts += 1
            metric_results.append(
                CalibrationMetricResult(
                    name=metric.name,
                    expected_pass=expected_pass,
                    actual_pass=actual_pass,
                    agrees_with_human=agrees,
                    score=float(metric.score),
                    threshold=metric.threshold,
                    reason=metric.reason,
                )
            )

        case_results.append(
            CalibrationCaseResult(
                case_id=case.case_id,
                description=case.description,
                metrics=metric_results,
            )
        )

    return JudgeCalibrationReport(
        created_at=created_at or datetime.now(UTC),
        calibration_version=dataset.calibration_version,
        rubric_version=RUBRIC_VERSION,
        judge_model=judge_model,
        release_gate_enabled=False,
        agreement_count=agreement_count,
        total_verdicts=total_verdicts,
        agreement_rate=agreement_count / total_verdicts,
        cases=case_results,
    )
