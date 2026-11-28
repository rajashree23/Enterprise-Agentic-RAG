import pytest

from ..dataset.loader import DecompositionEvaluationCase
from .grader import grade_decomposition


@pytest.fixture
def evaluation_case() -> DecompositionEvaluationCase:
    return DecompositionEvaluationCase.model_validate(
        {
            "case_id": "project_status",
            "case_type": "normal",
            "query": "Find the status of Project X",
            "expected_subquery_count": {"minimum": 1, "maximum": 1},
            "required_literals": ["Project X"],
            "reference_requirements": ["Find the status of Project X."],
        }
    )


def test_valid_decomposition_passes(evaluation_case):
    grade = grade_decomposition(
        evaluation_case,
        {
            "sub_queries": [
                {
                    "sub_query_id": "sq-1",
                    "sub_query": "Find the status of Project X.",
                }
            ]
        },
    )

    assert grade.passed
    assert grade.failures == ()


@pytest.mark.parametrize(
    ("output", "expected_failure"),
    [
        (
            {
                "sub_queries": [
                    {"sub_query_id": "sq-1", "sub_query": "   "},
                ]
            },
            "nonblank_subqueries",
        ),
        ({"sub_queries": []}, "acceptable_subquery_count"),
        (
            {
                "sub_queries": [
                    {
                        "sub_query_id": "sq-1",
                        "sub_query": "Find the status of Project X.",
                    },
                    {
                        "sub_query_id": "sq-1",
                        "sub_query": "Find the owner of Project X.",
                    },
                ]
            },
            "unique_subquery_ids",
        ),
        (
            {
                "sub_queries": [
                    {
                        "sub_query_id": "sq-1",
                        "sub_query": "Find the project status.",
                    }
                ]
            },
            "required_literals_preserved",
        ),
    ],
)
def test_invalid_decomposition_reports_failed_check(
    evaluation_case,
    output,
    expected_failure,
):
    grade = grade_decomposition(evaluation_case, output)

    assert not grade.passed
    assert expected_failure in {failure.name for failure in grade.failures}


def test_invalid_schema_reports_failure(evaluation_case):
    grade = grade_decomposition(
        evaluation_case,
        {"sub_queries": [{"sub_query_id": "sq-1"}]},
    )

    assert not grade.passed
    assert [failure.name for failure in grade.failures] == ["valid_schema"]
