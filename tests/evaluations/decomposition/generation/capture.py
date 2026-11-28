import argparse
import asyncio
from datetime import UTC, datetime
from pathlib import Path

from agentic_rag.decomposer.interface import QueryDecomposer
from agentic_rag.decomposer.llm_decomposer import LLMQueryDecomposer
from agentic_rag.llm.lm_studio import LMStudioLLM
from agentic_rag.models.query import QueryInput
from agentic_rag.prompts.decomposition import PROMPT_ID, PROMPT_VERSION

from ..dataset.loader import (
    DecompositionEvaluationDataset,
    load_decomposition_dataset,
)
from .artifact import (
    DecompositionGenerationArtifact,
    GeneratedDecompositionCase,
)

DEFAULT_MODEL = "qwen/qwen3-8b"


async def capture_decomposition_outputs(
    dataset: DecompositionEvaluationDataset,
    decomposer: QueryDecomposer,
    *,
    model: str,
    created_at: datetime | None = None,
) -> DecompositionGenerationArtifact:
    generated_cases = []
    for case in dataset.cases:
        output = await decomposer.decompose(QueryInput(query=case.query))
        generated_cases.append(
            GeneratedDecompositionCase(
                case_id=case.case_id,
                query=case.query,
                output=output,
            )
        )

    return DecompositionGenerationArtifact(
        created_at=created_at or datetime.now(UTC),
        dataset_version=dataset.dataset_version,
        prompt_id=PROMPT_ID,
        prompt_version=PROMPT_VERSION,
        decomposition_model=model,
        cases=generated_cases,
    )


def default_output_path() -> Path:
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return Path(".artifacts") / "decomposition" / run_id / "outputs.json"


async def run(model: str, output_path: Path) -> None:
    dataset = load_decomposition_dataset()
    decomposer = LLMQueryDecomposer(
        LMStudioLLM(model=model, temperature=0.0),
    )
    artifact = await capture_decomposition_outputs(
        dataset,
        decomposer,
        model=model,
    )
    artifact.write(output_path)
    print(output_path.resolve())


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate and save decomposition outputs for later grading."
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, default=None)
    arguments = parser.parse_args()

    asyncio.run(run(arguments.model, arguments.output or default_output_path()))


if __name__ == "__main__":
    main()
