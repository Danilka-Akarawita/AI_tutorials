import os
import json
from typing import Type, TypeVar

from dotenv import load_dotenv
from pydantic import BaseModel
from google.genai import types
from google.adk.runners import Runner
from google.adk.models.lite_llm import LiteLlm
from google.adk.sessions import InMemorySessionService

load_dotenv(override=True)

T = TypeVar("T", bound=BaseModel)


def make_openai_model(temperature: float = 0.2) -> LiteLlm:
    api_key = os.getenv("OPENAI_API_KEY")
    model_name = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY not set.")
    return LiteLlm(model=model_name, api_key=api_key, temperature=temperature)


def make_session_service():
    return InMemorySessionService()


async def call_agent_async(
    query: str,
    runner: Runner,
    session_service,
    user_id: str = "user_1",
    session_id: str = "s1",
) -> str:
    await session_service.create_session(
        app_name=runner.app_name,
        user_id=user_id,
        session_id=session_id,
    )

    content = types.Content(role="user", parts=[types.Part(text=query)])

    final_text = None
    async for event in runner.run_async(
        user_id=user_id,
        session_id=session_id,
        new_message=content,
    ):
        if event.is_final_response():
            parts = getattr(event.content, "parts", []) or []
            texts = [p.text for p in parts if getattr(p, "text", None)]
            final_text = "\n".join(texts) if texts else str(event.content)

    return final_text or ""


def parse_json_response(raw_text: str, schema: Type[T]) -> T:
    raw_text = raw_text.strip()
    data = json.loads(raw_text)
    return schema(**data)