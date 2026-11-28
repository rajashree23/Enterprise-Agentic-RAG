import asyncio
from typing import Any

from deepeval.models import DeepEvalBaseLLM
from openai import OpenAI
from pydantic import BaseModel


class LMStudioDeepEvalJudge(DeepEvalBaseLLM):
    def __init__(
        self,
        model: str,
        *,
        base_url: str = "http://localhost:1234/v1",
        api_key: str = "lm-studio",
        temperature: float = 0.0,
        client: Any | None = None,
    ):
        self.model = model
        self.temperature = temperature
        self.client = client or OpenAI(base_url=base_url, api_key=api_key)

    def load_model(self) -> Any:
        return self.client

    def generate(
        self,
        prompt: str,
        schema: type[BaseModel] | None = None,
    ) -> str | BaseModel:
        request: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
        }
        if schema is not None:
            request["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "evaluation_response",
                    "strict": True,
                    "schema": schema.model_json_schema(),
                },
            }

        response = self.client.chat.completions.create(**request)
        content = response.choices[0].message.content or ""

        if schema is None:
            return content
        return schema.model_validate_json(content)

    async def a_generate(
        self,
        prompt: str,
        schema: type[BaseModel] | None = None,
    ) -> str | BaseModel:
        return await asyncio.to_thread(self.generate, prompt, schema)

    def get_model_name(self) -> str:
        return self.model
