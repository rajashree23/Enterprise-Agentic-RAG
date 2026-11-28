from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from agentic_rag.models.decomposition import QueryDecomposition

from ..dataset.loader import DecompositionEvaluationCase


@dataclass(frozen=True)
class DeterministicCheckResult:
    name: str
    passed: bool
    message: str | None = None


@dataclass(frozen=True)
class DeterministicGrade:
    checks: tuple[DeterministicCheckResult, ...]

    @property
    def passed(self) -> bool:
        return all(check.passed for check in self.checks)

    @property
    def failures(self) -> tuple[DeterministicCheckResult, ...]:
        return tuple(check for check in self.checks if not check.passed)


def grade_decomposition(
    case: DecompositionEvaluationCase,
    output: Any,
) -> DeterministicGrade:
    try:
        decomposition = QueryDecomposition.model_validate(output)
    except ValidationError as error:
        return DeterministicGrade(
            checks=(
                DeterministicCheckResult(
                    name="valid_schema",
                    passed=False,
                    message=str(error),
                ),
            )
        )

    subqueries = decomposition.sub_queries
    subquery_text = " ".join(item.sub_query for item in subqueries)
    normalized_output = subquery_text.casefold()
    count = len(subqueries)
    expected_count = case.expected_subquery_count

    blank_subqueries = [
        item.sub_query_id for item in subqueries if not item.sub_query.strip()
    ]
    identifiers = [item.sub_query_id for item in subqueries]
    missing_literals = [
        literal
        for literal in case.required_literals
        if literal.casefold() not in normalized_output
    ]

    return DeterministicGrade(
        checks=(
            DeterministicCheckResult(name="valid_schema", passed=True),
            DeterministicCheckResult(
                name="nonblank_subqueries",
                passed=not blank_subqueries,
                message=(
                    f"Blank subqueries: {', '.join(blank_subqueries)}"
                    if blank_subqueries
                    else None
                ),
            ),
            DeterministicCheckResult(
                name="acceptable_subquery_count",
                passed=expected_count.minimum <= count <= expected_count.maximum,
                message=(
                    f"Expected {expected_count.minimum} to "
                    f"{expected_count.maximum} subqueries, received {count}"
                    if not expected_count.minimum <= count <= expected_count.maximum
                    else None
                ),
            ),
            DeterministicCheckResult(
                name="unique_subquery_ids",
                passed=len(identifiers) == len(set(identifiers)),
                message=(
                    "Subquery identifiers must be unique"
                    if len(identifiers) != len(set(identifiers))
                    else None
                ),
            ),
            DeterministicCheckResult(
                name="required_literals_preserved",
                passed=not missing_literals,
                message=(
                    f"Missing required literals: {', '.join(missing_literals)}"
                    if missing_literals
                    else None
                ),
            ),
        )
    )
