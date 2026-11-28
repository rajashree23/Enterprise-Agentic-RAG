import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

DEFAULT_DATASET_PATH = Path(__file__).parent / "v1.json"


class ExpectedSubqueryCount(BaseModel):
    model_config = ConfigDict(extra="forbid")

    minimum: int = Field(ge=1)
    maximum: int = Field(ge=1)

    @model_validator(mode="after")
    def validate_range(self) -> "ExpectedSubqueryCount":
        if self.maximum < self.minimum:
            raise ValueError("maximum must be greater than or equal to minimum")
        return self


class DecompositionEvaluationCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(min_length=1)
    case_type: Literal["normal", "edge", "adversarial"]
    query: str = Field(min_length=1)
    expected_subquery_count: ExpectedSubqueryCount
    required_literals: list[str] = Field(default_factory=list)
    reference_requirements: list[str] = Field(min_length=1)


class DecompositionEvaluationDataset(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_version: str = Field(min_length=1)
    cases: list[DecompositionEvaluationCase] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_unique_case_ids(self) -> "DecompositionEvaluationDataset":
        case_ids = [case.case_id for case in self.cases]
        if len(case_ids) != len(set(case_ids)):
            raise ValueError("case_id values must be unique")
        return self


def load_decomposition_dataset(
    path: Path = DEFAULT_DATASET_PATH,
) -> DecompositionEvaluationDataset:
    return DecompositionEvaluationDataset.model_validate(
        json.loads(path.read_text(encoding="utf-8"))
    )
