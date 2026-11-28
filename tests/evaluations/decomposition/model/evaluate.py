from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Protocol

from deepeval.test_case import LLMTestCase

from ..dataset.loader import DecompositionEvaluationDataset
from ..deterministic.grader import grade_decomposition
from ..generation.artifact import DecompositionGenerationArtifact
from .cases import build_decomposition_model_test_cases
from .metrics import RUBRIC_VERSION
from .report import (
    DecompositionCaseEvaluation,
    DecompositionEvaluationReport,
    DeterministicCheckRecord,
    RubricScoreRecord,
)


class EvaluationMetric(Protocol):
    name: str
    score: float | None
    threshold: float
    reason: str | None

    def measure(self, test_case: LLMTestCase) -> float: ...

    def is_successful(self) -> bool: ...


def evaluate_decomposition_artifact(
    artifact: DecompositionGenerationArtifact,
    dataset: DecompositionEvaluationDataset,
    metrics: Sequence[EvaluationMetric],
    *,
    judge_model: str,
    created_at: datetime | None = None,
) -> DecompositionEvaluationReport:
    model_test_cases = build_decomposition_model_test_cases(artifact, dataset)
    generated_cases = {case.case_id: case for case in artifact.cases}
    labelled_cases = {case.case_id: case for case in dataset.cases}
    evaluated_cases = []

    for model_case in model_test_cases:
        generated_case = generated_cases[model_case.case_id]
        labelled_case = labelled_cases[model_case.case_id]
        deterministic_grade = grade_decomposition(
            labelled_case,
            generated_case.output,
        )

        rubric_scores = []
        for metric in metrics:
            metric.measure(model_case.test_case)
            if metric.score is None:
                raise RuntimeError(f"Metric {metric.name!r} did not return a score")
            rubric_scores.append(
                RubricScoreRecord(
                    name=metric.name,
                    score=float(metric.score),
                    threshold=metric.threshold,
                    passed=metric.is_successful(),
                    reason=metric.reason,
                )
            )

        evaluated_cases.append(
            DecompositionCaseEvaluation(
                case_id=model_case.case_id,
                deterministic_checks=[
                    DeterministicCheckRecord(
                        name=check.name,
                        passed=check.passed,
                        message=check.message,
                    )
                    for check in deterministic_grade.checks
                ],
                rubric_scores=rubric_scores,
            )
        )

    return DecompositionEvaluationReport(
        created_at=created_at or datetime.now(UTC),
        dataset_version=artifact.dataset_version,
        prompt_id=artifact.prompt_id,
        prompt_version=artifact.prompt_version,
        decomposition_model=artifact.decomposition_model,
        rubric_version=RUBRIC_VERSION,
        judge_model=judge_model,
        model_scores_are_gating=False,
        cases=evaluated_cases,
    )
