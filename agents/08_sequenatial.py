import asyncio
import os
from dotenv import load_dotenv

from google.genai import types
from google.adk.agents import Agent, LlmAgent, LlmAgent, SequentialAgent
from google.adk.sessions import InMemorySessionService
from google.adk.runners import Runner
from google.adk.models.lite_llm import LiteLlm
from litellm import LiteLLM

load_dotenv(override=True)


async def call_agent_async(query: str, runner: Runner, session_service, user_id="user_1", session_id="s1"):
    # 1) Ensure the session exists (IMPORTANT)
    # In ADK, SessionService is responsible for creating a Session before Runner can use it.
    await session_service.create_session(app_name=runner.app_name, user_id=user_id, session_id=session_id)

    # 2) Send message
    content = types.Content(role="user", parts=[types.Part(text=query)])

    final_text = None
    async for event in runner.run_async(user_id=user_id, session_id=session_id, new_message=content):
        if event.is_final_response():
            parts = getattr(event.content, "parts", []) or []
            texts = [p.text for p in parts if getattr(p, "text", None)]
            final_text = "\n".join(texts) if texts else str(event.content)

    return final_text


async def main():
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY not set.")

    # LiteLLM model wrapper inside ADK
    openai_model = LiteLlm(
        model="gpt-4.1-mini",api_key=os.getenv("OPENAI_API_KEY"), temperature=0.2
    )

    researcher = LlmAgent(
    name="Researcher",
    model=openai_model,
    instruction="Create short bullet notes about the user's topic. Keep it factual and clear.",
    output_key="notes",
)

# Agent 2: Writer (reads {notes})
    writer = LlmAgent(
        name="Writer",
        model=openai_model,
        instruction=(
            "Using ONLY these notes:\n{notes}\n\n"
            "Write a final answer in simple English with headings + bullets."
        ),
    )

# Workflow agent (pipeline)
    team_agent = SequentialAgent(
        name="TwoStepTeam",
        sub_agents=[researcher, writer],
    )

    session_service = InMemorySessionService()
    runner = Runner(agent=team_agent, app_name="lab1_sequential", session_service=session_service)

    response = await call_agent_async(
        "Teach prompt engineering for beginners in 1 page.",
        runner,
        session_service=session_service,
        user_id="user_1",
        session_id="s1"
    )
    print(response)


if __name__ == "__main__":
    asyncio.run(main())