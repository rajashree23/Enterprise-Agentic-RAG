import argparse
from pathlib import Path

from ..dataset.loader import load_decomposition_dataset
from ..generation.artifact import DecompositionGenerationArtifact
from .evaluate import evaluate_decomposition_artifact
from .judge import LMStudioDeepEvalJudge
from .metrics import RUBRIC_VERSION, build_decomposition_metrics


def default_report_path(artifact_path: Path) -> Path:
    return artifact_path.with_name(f"evaluation_report_{RUBRIC_VERSION}.json")


def run(
    artifact_path: Path,
    *,
    judge_model: str,
    output_path: Path,
    base_url: str,
) -> None:
    artifact = DecompositionGenerationArtifact.read(artifact_path)
    dataset = load_decomposition_dataset()
    judge = LMStudioDeepEvalJudge(
        judge_model,
        base_url=base_url,
        temperature=0.0,
    )
    metrics = build_decomposition_metrics(judge)
    report = evaluate_decomposition_artifact(
        artifact,
        dataset,
        metrics,
        judge_model=judge.get_model_name(),
    )
    report.write(output_path)
    print(output_path.resolve())


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Grade saved decomposition outputs with a local model judge."
    )
    parser.add_argument(
        "artifact",
        type=Path,
        help="Path to the outputs.json file created by the capture command.",
    )
    parser.add_argument(
        "--judge-model",
        required=True,
        help="Model identifier exposed by the LM Studio server.",
    )
    parser.add_argument(
        "--base-url",
        default="http://localhost:1234/v1",
        help="LM Studio OpenAI-compatible API base URL.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Report path; defaults to evaluation_report.json beside the artifact.",
    )
    arguments = parser.parse_args()

    run(
        arguments.artifact,
        judge_model=arguments.judge_model,
        output_path=arguments.output or default_report_path(arguments.artifact),
        base_url=arguments.base_url,
    )


if __name__ == "__main__":
    main()
