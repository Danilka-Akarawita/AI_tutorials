import asyncio
import json

from google.adk.sessions import InMemorySessionService
from google.adk.runners import Runner

from shared import make_openai_model, call_agent_async
from agents import (
    build_router_agent,
    build_retriever_agent,
    build_tool_agent,
    build_reasoner_agent,
)


def _safe_json_loads(text: str) -> dict:
    try:
        return json.loads(text)
    except Exception:
        return {}


async def main():
    model = make_openai_model(temperature=0.2)

    router_agent = build_router_agent(model)
    retriever_agent = build_retriever_agent(model)
    tool_agent = build_tool_agent(model)
    reasoner_agent = build_reasoner_agent(model)

    session_service = InMemorySessionService()

    router_runner = Runner(agent=router_agent, app_name="policy_router", session_service=session_service)
    retriever_runner = Runner(agent=retriever_agent, app_name="policy_retriever", session_service=session_service)
    tool_runner = Runner(agent=tool_agent, app_name="policy_tools", session_service=session_service)
    reasoner_runner = Runner(agent=reasoner_agent, app_name="policy_reasoner", session_service=session_service)

    user_question = "I spent 120 EUR on a client dinner. Is it allowed and is it under the $75 limit per person if 2 people attended?"
    # user_question = "I have a business trip planned from 2024-09-01 to 2024-09-10. How many PTO days do I need to take if weekends are off and I work in the US?"
    # user_question="I want to take PTO from 2026-03-10 to 2026-03-18. How many days is that, and will I exceed the 18-day annual limit if I have already used 12 days this year?"
    # user_question="I booked a 5-hour flight in business class for a client meeting. Is that allowed under the travel policy, or do I need approval?"
    router_out = await call_agent_async(
        user_question, router_runner, session_service, session_id="s1"
    )
    route = _safe_json_loads(router_out)

    category = route.get("category", "other")
    needs_tools = bool(route.get("needs_tools", False))
    tool_hints = route.get("tool_hints", [])
    
    print("category:", category)
    print("needs_tools:", needs_tools)
    print("tool_hints:", tool_hints)

    retriever_query = f"{category} policy: {user_question}"
    retriever_out = await call_agent_async(
        retriever_query, retriever_runner, session_service, session_id="s1"
    )
    retrieved = _safe_json_loads(retriever_out).get("results", [])

    computed_values = {"calculations": []}
    if needs_tools:
        tool_prompt = {
            "question": user_question,
            "tool_hints": tool_hints,
            "note": (
                "If currency conversion is needed, assume EUR->USD rate=1.1 unless policy provides a rate. "
                "If per-person calculation needed, compute total_usd/people."
            ),
        }
        tool_out = await call_agent_async(
            json.dumps(tool_prompt), tool_runner, session_service, session_id="s1"
        )
        computed_values = _safe_json_loads(tool_out) or {"calculations": []}

    reasoner_prompt = {
        "user_question": user_question,
        "retrieved_policy_snippets": retrieved,
        "computed_values": computed_values,
    }

    final_answer = await call_agent_async(
        json.dumps(reasoner_prompt, ensure_ascii=False),
        reasoner_runner,
        session_service,
        session_id="s1",
    )

    print("Category:", category)
    print("\nAnswer:\n")
    print(final_answer)


if __name__ == "__main__":
    asyncio.run(main())