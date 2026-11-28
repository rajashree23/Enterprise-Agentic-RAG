import pytest
from pydantic import BaseModel

pytest.importorskip("deepeval")

from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import SingleTurnParams

from .metrics import build_decomposition_metrics


class StubJudge(DeepEvalBaseLLM):
    def load_model(self):
        return self

    def generate(
        self,
        prompt: str,
        schema: type[BaseModel] | None = None,
    ) -> str | BaseModel:
        raise AssertionError("Rubric configuration tests must not call the judge")

    async def a_generate(
        self,
        prompt: str,
        schema: type[BaseModel] | None = None,
    ) -> str | BaseModel:
        raise AssertionError("Rubric configuration tests must not call the judge")

    def get_model_name(self) -> str:
        return "stub-judge"


def test_builds_five_decomposition_metrics_without_calling_judge():
    metrics = build_decomposition_metrics(StubJudge())

    assert [metric.name for metric in metrics] == [
        "Requirement coverage",
        "Atomicity",
        "Non-redundancy",
        "Faithfulness",
        "Executability",
    ]
    assert all(metric.threshold == 0.7 for metric in metrics)
    assert all(metric.evaluation_steps for metric in metrics)
    assert all(
        metric.evaluation_params
        == [
            SingleTurnParams.INPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.CONTEXT,
        ]
        for metric in metrics
    )


def test_missing_threshold_is_rejected():
    with pytest.raises(ValueError, match="Missing thresholds for: Atomicity"):
        build_decomposition_metrics(
            StubJudge(),
            thresholds={
                "Requirement coverage": 0.7,
                "Non-redundancy": 0.7,
                "Faithfulness": 0.7,
                "Executability": 0.7,
            },
        )
