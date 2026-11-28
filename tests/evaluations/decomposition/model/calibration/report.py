from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


class CalibrationMetricResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    expected_pass: bool
    actual_pass: bool
    agrees_with_human: bool
    score: float = Field(ge=0.0, le=1.0)
    threshold: float = Field(ge=0.0, le=1.0)
    reason: str | None = None


class CalibrationCaseResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(min_length=1)
    description: str = Field(min_length=1)
    metrics: list[CalibrationMetricResult] = Field(min_length=1)


class JudgeCalibrationReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    created_at: datetime
    calibration_version: str = Field(min_length=1)
    rubric_version: str = Field(min_length=1)
    judge_model: str = Field(min_length=1)
    release_gate_enabled: bool = False
    agreement_count: int = Field(ge=0)
    total_verdicts: int = Field(gt=0)
    agreement_rate: float = Field(ge=0.0, le=1.0)
    cases: list[CalibrationCaseResult] = Field(min_length=1)

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2) + "\n", encoding="utf-8")
