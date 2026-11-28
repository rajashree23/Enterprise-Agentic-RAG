from dataclasses import dataclass

from deepeval.test_case import LLMTestCase

from ..dataset.loader import DecompositionEvaluationDataset
from ..generation.artifact import DecompositionGenerationArtifact


@dataclass(frozen=True)
class DecompositionModelTestCase:
    case_id: str
    test_case: LLMTestCase


def build_decomposition_model_test_cases(
    artifact: DecompositionGenerationArtifact,
    dataset: DecompositionEvaluationDataset,
) -> list[DecompositionModelTestCase]:
    if artifact.dataset_version != dataset.dataset_version:
        raise ValueError(
            "Artifact dataset version does not match the loaded dataset: "
            f"{artifact.dataset_version!r} != {dataset.dataset_version!r}"
        )

    labelled_cases = {case.case_id: case for case in dataset.cases}
    generated_case_ids = {case.case_id for case in artifact.cases}
    if generated_case_ids != set(labelled_cases):
        missing = sorted(set(labelled_cases) - generated_case_ids)
        unexpected = sorted(generated_case_ids - set(labelled_cases))
        raise ValueError(
            f"Artifact case IDs do not match the dataset; missing={missing}, "
            f"unexpected={unexpected}"
        )

    test_cases = []
    for generated_case in artifact.cases:
        labelled_case = labelled_cases[generated_case.case_id]
        if generated_case.query != labelled_case.query:
            raise ValueError(f"Query mismatch for case {generated_case.case_id!r}")

        test_cases.append(
            DecompositionModelTestCase(
                case_id=generated_case.case_id,
                test_case=LLMTestCase(
                    input=generated_case.query,
                    actual_output=generated_case.output.model_dump_json(indent=2),
                    context=labelled_case.reference_requirements,
                ),
            )
        )

    return test_cases
