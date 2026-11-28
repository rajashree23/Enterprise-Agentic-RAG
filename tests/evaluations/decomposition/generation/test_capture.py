from datetime import UTC, datetime

from agentic_rag.models.decomposition import QueryDecomposition, SubQuery

from ..dataset.loader import DecompositionEvaluationDataset
from .artifact import DecompositionGenerationArtifact
from .capture import capture_decomposition_outputs


class FakeDecomposer:
    async def decompose(self, query_input):
        return QueryDecomposition(
            sub_queries=[
                SubQuery(
                    sub_query_id="sq-1",
                    sub_query=query_input.query,
                )
            ]
        )


async def test_capture_writes_reloadable_versioned_artifact(tmp_path):
    dataset = DecompositionEvaluationDataset.model_validate(
        {
            "dataset_version": "test-v1",
            "cases": [
                {
                    "case_id": "status",
                    "case_type": "normal",
                    "query": "Find the status of Project X",
                    "expected_subquery_count": {"minimum": 1, "maximum": 1},
                    "required_literals": ["Project X"],
                    "reference_requirements": ["Find the status of Project X."],
                }
            ],
        }
    )
    created_at = datetime(2026, 11, 6, 12, 0, tzinfo=UTC)

    artifact = await capture_decomposition_outputs(
        dataset,
        FakeDecomposer(),
        model="qwen-test",
        created_at=created_at,
    )
    output_path = tmp_path / "outputs.json"
    artifact.write(output_path)
    reloaded = DecompositionGenerationArtifact.read(output_path)

    assert reloaded == artifact
    assert reloaded.dataset_version == "test-v1"
    assert reloaded.prompt_version == "v1"
    assert reloaded.decomposition_model == "qwen-test"
    assert reloaded.cases[0].case_id == "status"
    assert reloaded.cases[0].output.sub_queries[0].sub_query_id == "sq-1"
