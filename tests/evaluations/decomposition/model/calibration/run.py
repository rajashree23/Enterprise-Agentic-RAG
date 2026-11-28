import argparse
from datetime import UTC, datetime
from pathlib import Path

from ..judge import LMStudioDeepEvalJudge
from ..metrics import RUBRIC_VERSION, build_decomposition_metrics
from .dataset import load_judge_calibration_dataset
from .evaluate import evaluate_judge_calibration


def default_report_path() -> Path:
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return (
        Path(".artifacts")
        / "decomposition"
        / "calibration"
        / run_id
        / f"report_{RUBRIC_VERSION}.json"
    )


def run(*, judge_model: str, output_path: Path, base_url: str) -> None:
    dataset = load_judge_calibration_dataset()
    judge = LMStudioDeepEvalJudge(
        judge_model,
        base_url=base_url,
        temperature=0.0,
    )
    report = evaluate_judge_calibration(
        dataset,
        build_decomposition_metrics(judge),
        judge_model=judge.get_model_name(),
    )
    report.write(output_path)
    print(output_path.resolve())
    print(
        f"Agreement: {report.agreement_count}/{report.total_verdicts} "
        f"({report.agreement_rate:.1%})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare the local decomposition judge with human labels."
    )
    parser.add_argument("--judge-model", required=True)
    parser.add_argument(
        "--base-url",
        default="http://localhost:1234/v1",
    )
    parser.add_argument("--output", type=Path, default=None)
    arguments = parser.parse_args()

    run(
        judge_model=arguments.judge_model,
        output_path=arguments.output or default_report_path(),
        base_url=arguments.base_url,
    )


if __name__ == "__main__":
    main()
