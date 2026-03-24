import asyncio
import os
from dotenv import load_dotenv

from google.genai import types
from google.adk.agents import Agent
from google.adk.sessions import InMemorySessionService
from google.adk.runners import Runner
from google.adk.models.lite_llm import LiteLlm
from litellm import LiteLLM
from google.adk.tools.function_tool import FunctionTool


if not os.getenv("OPENAI_API_KEY"):
    raise RuntimeError("OPENAI_API_KEY not set.")

# LiteLLM model wrapper inside ADK
openai_model = LiteLlm(
    model="gpt-4.1-mini", api_key=os.getenv("OPENAI_API_KEY"), temperature=0.2
)


async def call_agent_async(
    query: str, runner: Runner, session_service, user_id="user_1", session_id="s1"
):
    # 1) Ensure the session exists (IMPORTANT)
    # In ADK, SessionService is responsible for creating a Session before Runner can use it.
    await session_service.create_session(
        app_name=runner.app_name, user_id=user_id, session_id=session_id
    )

    # 2) Send message
    content = types.Content(role="user", parts=[types.Part(text=query)])

    final_text = None
    async for event in runner.run_async(
        user_id=user_id, session_id=session_id, new_message=content
    ):
        if event.is_final_response():
            parts = getattr(event.content, "parts", []) or []
            texts = [p.text for p in parts if getattr(p, "text", None)]
            final_text = "\n".join(texts) if texts else str(event.content)

    return final_text


def calc_emi(principal: float, annual_rate_percent: float, months: int) -> dict:
    if principal <= 0 or annual_rate_percent <= 0 or months <= 0:
        return {"status": "error", "message": "All inputs must be > 0."}
    r = (annual_rate_percent / 100.0) / 12.0
    p = (1 + r) ** months
    emi = principal * r * p / (p - 1)
    print(f"Calculated EMI: {emi} for principal={principal}, rate={annual_rate_percent}, months={months}")
    return {"status": "success", "monthly_emi": round(emi, 2)}


def usd_to_lkr(amount_usd: float, rate_lkr_per_usd: float) -> dict:
    if amount_usd < 0 or rate_lkr_per_usd <= 0:
        return {"status": "error", "message": "Invalid inputs."}
    return {"status": "success", "lkr": round(amount_usd * rate_lkr_per_usd, 2)}


calc_emi_tool = FunctionTool(calc_emi)
usd_to_lkr_tool = FunctionTool(usd_to_lkr)

tool_agent = Agent(
    name="FinanceToolAgent",
    model=openai_model,
    instruction=(
        "You are a finance assistant.\n"
        "If EMI requested, call calc_emi.\n"
        "If USD->LKR requested, call usd_to_lkr.\n"
        "Explain results simply."
    ),
    tools=[calc_emi_tool, usd_to_lkr_tool],
)


async def main():
    session_service = InMemorySessionService()
    runner = Runner(
        agent=tool_agent, app_name="lab3_tools", session_service=session_service
    )

    result = await call_agent_async(
        "Calculate EMI for principal 1000000, annual rate 14, months 60.",
        runner,
        session_service,
        session_id="lab3_dbg_emi",
    )
    print(result)


if __name__ == "__main__":
    asyncio.run(main())
