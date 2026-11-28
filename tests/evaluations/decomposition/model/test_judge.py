from types import SimpleNamespace

import pytest
from pydantic import BaseModel

pytest.importorskip("deepeval")

from .judge import LMStudioDeepEvalJudge


class JudgeResponse(BaseModel):
    score: int
    reason: str


class FakeCompletions:
    def __init__(self, content: str):
        self.content = content
        self.request = None

    def create(self, **request):
        self.request = request
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=self.content),
                )
            ]
        )


def create_fake_client(content: str):
    completions = FakeCompletions(content)
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    return client, completions


def test_generate_returns_text_without_schema():
    client, completions = create_fake_client("judge response")
    judge = LMStudioDeepEvalJudge("mistral-test", client=client)

    result = judge.generate("Evaluate this output")

    assert result == "judge response"
    assert completions.request["model"] == "mistral-test"
    assert "response_format" not in completions.request


def test_generate_returns_validated_model_with_schema():
    client, completions = create_fake_client(
        '{"score": 8, "reason": "All requirements are covered."}'
    )
    judge = LMStudioDeepEvalJudge("mistral-test", client=client)

    result = judge.generate("Evaluate this output", schema=JudgeResponse)

    assert result == JudgeResponse(
        score=8,
        reason="All requirements are covered.",
    )
    assert completions.request["response_format"]["type"] == "json_schema"
    assert (
        completions.request["response_format"]["json_schema"]["schema"]
        == JudgeResponse.model_json_schema()
    )


async def test_async_generate_uses_same_adapter():
    client, _ = create_fake_client("async judge response")
    judge = LMStudioDeepEvalJudge("mistral-test", client=client)

    result = await judge.a_generate("Evaluate this output")

    assert result == "async judge response"
