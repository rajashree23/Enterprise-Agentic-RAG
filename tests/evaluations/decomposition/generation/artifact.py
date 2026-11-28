from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from agentic_rag.models.decomposition import QueryDecomposition


class GeneratedDecompositionCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(min_length=1)
    query: str = Field(min_length=1)
    output: QueryDecomposition


class DecompositionGenerationArtifact(BaseModel):
    model_config = ConfigDict(extra="forbid")

    created_at: datetime
    dataset_version: str = Field(min_length=1)
    prompt_id: str = Field(min_length=1)
    prompt_version: str = Field(min_length=1)
    decomposition_model: str = Field(min_length=1)
    cases: list[GeneratedDecompositionCase] = Field(min_length=1)

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2) + "\n", encoding="utf-8")

    @classmethod
    def read(cls, path: Path) -> "DecompositionGenerationArtifact":
        return cls.model_validate_json(path.read_text(encoding="utf-8"))
