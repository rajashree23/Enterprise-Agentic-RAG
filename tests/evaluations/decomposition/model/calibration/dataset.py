import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

from agentic_rag.models.decomposition import QueryDecomposition

from ..metrics import METRIC_NAMES

DEFAULT_CALIBRATION_PATH = Path(__file__).parent / "v1.json"


class JudgeCalibrationCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(min_length=1)
    description: str = Field(min_length=1)
    query: str = Field(min_length=1)
    reference_requirements: list[str] = Field(min_length=1)
    output: QueryDecomposition
    expected_verdicts: dict[str, bool]

    @model_validator(mode="after")
    def validate_metric_verdicts(self) -> "JudgeCalibrationCase":
        expected_names = set(METRIC_NAMES)
        actual_names = set(self.expected_verdicts)
        if actual_names != expected_names:
            missing = sorted(expected_names - actual_names)
            unexpected = sorted(actual_names - expected_names)
            raise ValueError(
                f"Expected verdicts do not match metrics; missing={missing}, "
                f"unexpected={unexpected}"
            )
        return self


class JudgeCalibrationDataset(BaseModel):
    model_config = ConfigDict(extra="forbid")

    calibration_version: str = Field(min_length=1)
    cases: list[JudgeCalibrationCase] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_unique_case_ids(self) -> "JudgeCalibrationDataset":
        case_ids = [case.case_id for case in self.cases]
        if len(case_ids) != len(set(case_ids)):
            raise ValueError("case_id values must be unique")
        return self


def load_judge_calibration_dataset(
    path: Path = DEFAULT_CALIBRATION_PATH,
) -> JudgeCalibrationDataset:
    return JudgeCalibrationDataset.model_validate(
        json.loads(path.read_text(encoding="utf-8"))
    )
