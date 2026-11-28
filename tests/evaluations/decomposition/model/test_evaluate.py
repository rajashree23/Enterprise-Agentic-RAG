from datetime import UTC, datetime

import pytest

pytest.importorskip("deepeval")

from agentic_rag.models.decomposition import QueryDecomposition, SubQuery

from ..dataset.loader import DecompositionEvaluationDataset
from ..generation.artifact import (
    DecompositionGenerationArtifact,
    GeneratedDecompositionCase,
)
from .evaluate import evaluate_decomposition_artifact
from .metrics import RUBRIC_VERSION
from .report import DecompositionEvaluationReport


class FakeMetric:
    def __init__(self):
        self.name = "Requirement coverage"
        self.threshold = 0.7
        self.score = None
        self.reason = None

    def measure(self, test_case):
        self.score = 0.8
        self.reason = "The expected requirement is present."
        return self.score

    def is_successful(self):
        return self.score >= self.threshold


def create_dataset():
    return DecompositionEvaluationDataset.model_validate(
        {
            "dataset_version": "test-v1",
            "cases": [
                {
                    "case_id": "status",
                    "case_type": "normal",
                    "query": "Find the status of Project X",
                    "expected_subquery_count": {"minimum": 1, "maximum": 1},
                    "required_literals": ["Project X"],
                    "reference_requirements": ["Find the status of Project X."],
                }
            ],
        }
    )


def create_artifact():
    return DecompositionGenerationArtifact(
        created_at=datetime(2026, 11, 6, 12, 0, tzinfo=UTC),
        dataset_version="test-v1",
        prompt_id="query_decomposition",
        prompt_version="v1",
        decomposition_model="qwen-test",
        cases=[
            GeneratedDecompositionCase(
                case_id="status",
                query="Find the status of Project X",
                output=QueryDecomposition(
                    sub_queries=[
                        SubQuery(
                            sub_query_id="sq-1",
                            sub_query="Find the status of Project X.",
                        )
                    ]
                ),
            )
        ],
    )


def test_evaluates_and_writes_report(tmp_path):
    created_at = datetime(2026, 11, 6, 13, 0, tzinfo=UTC)
    report = evaluate_decomposition_artifact(
        create_artifact(),
        create_dataset(),
        [FakeMetric()],
        judge_model="mistral-test",
        created_at=created_at,
    )
    output_path = tmp_path / "report.json"
    report.write(output_path)
    reloaded = DecompositionEvaluationReport.read(output_path)

    assert reloaded == report
    assert not reloaded.model_scores_are_gating
    assert reloaded.rubric_version == RUBRIC_VERSION
    assert all(check.passed for check in reloaded.cases[0].deterministic_checks)
    assert reloaded.cases[0].rubric_scores[0].score == 0.8
    assert reloaded.cases[0].rubric_scores[0].passed
    assert reloaded.cases[0].rubric_scores[0].reason == (
        "The expected requirement is present."
    )
