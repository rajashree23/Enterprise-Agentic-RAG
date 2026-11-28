from datetime import UTC, datetime

import pytest

pytest.importorskip("deepeval")

from agentic_rag.models.decomposition import QueryDecomposition, SubQuery

from ..dataset.loader import DecompositionEvaluationDataset
from ..generation.artifact import (
    DecompositionGenerationArtifact,
    GeneratedDecompositionCase,
)
from .cases import build_decomposition_model_test_cases


def create_dataset() -> DecompositionEvaluationDataset:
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


def create_artifact() -> DecompositionGenerationArtifact:
    return DecompositionGenerationArtifact(
        created_at=datetime(2026, 11, 6, tzinfo=UTC),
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


def test_builds_model_test_case_from_saved_output():
    model_cases = build_decomposition_model_test_cases(
        create_artifact(),
        create_dataset(),
    )

    assert len(model_cases) == 1
    assert model_cases[0].case_id == "status"
    assert model_cases[0].test_case.input == "Find the status of Project X"
    assert '"sub_query_id": "sq-1"' in model_cases[0].test_case.actual_output
    assert model_cases[0].test_case.context == ["Find the status of Project X."]


def test_rejects_artifact_from_different_dataset_version():
    artifact = create_artifact().model_copy(
        update={"dataset_version": "different-version"}
    )

    with pytest.raises(ValueError, match="dataset version does not match"):
        build_decomposition_model_test_cases(artifact, create_dataset())


def test_rejects_query_mismatch():
    artifact = create_artifact()
    artifact.cases[0].query = "A changed query"

    with pytest.raises(ValueError, match="Query mismatch for case 'status'"):
        build_decomposition_model_test_cases(artifact, create_dataset())
