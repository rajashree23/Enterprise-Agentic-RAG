import pytest
from pydantic import ValidationError

from .loader import (
    DecompositionEvaluationDataset,
    load_decomposition_dataset,
)


def test_load_decomposition_dataset():
    dataset = load_decomposition_dataset()

    assert dataset.dataset_version == "1.0.0"
    assert {case.case_type for case in dataset.cases} == {
        "normal",
        "edge",
        "adversarial",
    }
    assert all(case.reference_requirements for case in dataset.cases)


def test_dataset_rejects_duplicate_case_ids():
    case = {
        "case_id": "duplicate",
        "case_type": "normal",
        "query": "Find Project X",
        "expected_subquery_count": {"minimum": 1, "maximum": 1},
        "required_literals": ["Project X"],
        "reference_requirements": ["Find Project X."],
    }

    with pytest.raises(ValidationError, match="case_id values must be unique"):
        DecompositionEvaluationDataset.model_validate(
            {
                "dataset_version": "test",
                "cases": [case, case],
            }
        )
