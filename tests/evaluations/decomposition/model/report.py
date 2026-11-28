from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


class DeterministicCheckRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    passed: bool
    message: str | None = None


class RubricScoreRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    score: float = Field(ge=0.0, le=1.0)
    threshold: float = Field(ge=0.0, le=1.0)
    passed: bool
    reason: str | None = None


class DecompositionCaseEvaluation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(min_length=1)
    deterministic_checks: list[DeterministicCheckRecord]
    rubric_scores: list[RubricScoreRecord]


class DecompositionEvaluationReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    created_at: datetime
    dataset_version: str = Field(min_length=1)
    prompt_id: str = Field(min_length=1)
    prompt_version: str = Field(min_length=1)
    decomposition_model: str = Field(min_length=1)
    rubric_version: str = Field(min_length=1)
    judge_model: str = Field(min_length=1)
    model_scores_are_gating: bool = False
    cases: list[DecompositionCaseEvaluation] = Field(min_length=1)

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2) + "\n", encoding="utf-8")

    @classmethod
    def read(cls, path: Path) -> "DecompositionEvaluationReport":
        return cls.model_validate_json(path.read_text(encoding="utf-8"))
