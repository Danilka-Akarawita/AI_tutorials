import os
import json
import asyncio
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from google.adk.runners import Runner

from models import (
    PlannerOutput,
    RetrieverOutput,
    AnalystOutput,
    AdvisorOutput,
    ReviewOutput,
    SessionProfile,
)
from agents import (
    build_planner_agent,
    build_retriever_agent,
    build_analyst_agent,
    build_advisor_agent,
    build_reviewer_agent,
)
from shared import make_openai_model, make_session_service, call_agent_async, parse_json_response
from tools import budget_check

_GLOBAL_PROFILES = {}

class SessionMemory:
    def load_profile(self, user_id: str, session_id: str) -> SessionProfile:
        key = f"{user_id}_{session_id}"
        if key not in _GLOBAL_PROFILES:
            _GLOBAL_PROFILES[key] = SessionProfile()
        return _GLOBAL_PROFILES[key]

    def save_profile(self, user_id: str, session_id: str, profile: SessionProfile) -> None:
        key = f"{user_id}_{session_id}"
        _GLOBAL_PROFILES[key] = profile


load_dotenv(override=True)


def ensure_sample_csv_exists() -> None:
    data_dir = Path("data")
    data_dir.mkdir(parents=True, exist_ok=True)
    csv_path = data_dir / "expenses.csv"
    if not csv_path.exists():
        csv_path.write_text(
            "\n".join(
                [
                    "date,category,amount,description",
                    "2026-03-01,Groceries,120.50,Supermarket",
                    "2026-03-02,Transport,40.00,Taxi",
                    "2026-03-03,Entertainment,85.00,Streaming and movie",
                    "2026-03-05,Food Delivery,60.75,Dinner order",
                    "2026-03-07,Shopping,220.00,Clothes",
                    "2026-03-10,Rent,800.00,Monthly rent",
                    "2026-03-12,Utilities,95.00,Electricity bill",
                    "2026-03-15,Groceries,130.25,Weekly groceries",
                ]
            ),
            encoding="utf-8",
        )


async def run_financial_assistant(
    user_question: str,
    user_id: str = "user_1",
    session_id: str = "s1",
) -> str:
    ensure_sample_csv_exists()

    model = make_openai_model()
    session_service = make_session_service()
    memory = SessionMemory()

    profile = memory.load_profile(user_id=user_id, session_id=session_id)

    if not profile.last_csv_path:
        profile.last_csv_path = "data/expenses.csv"
        memory.save_profile(user_id, session_id, profile)

    planner_runner = Runner(
        app_name="financial_planner_app",
        agent=build_planner_agent(model),
        session_service=session_service,
    )
    retriever_runner = Runner(
        app_name="financial_retriever_app",
        agent=build_retriever_agent(model),
        session_service=session_service,
    )
    analyst_runner = Runner(
        app_name="financial_analyst_app",
        agent=build_analyst_agent(model),
        session_service=session_service,
    )
    advisor_runner = Runner(
        app_name="financial_advisor_app",
        agent=build_advisor_agent(model),
        session_service=session_service,
    )
    reviewer_runner = Runner(
        app_name="financial_reviewer_app",
        agent=build_reviewer_agent(model),
        session_service=session_service,
    )

    planner_prompt = f"""
User question:
{user_question}

Session profile:
{profile.model_dump_json(indent=2)}
""".strip()

    planner_raw = await call_agent_async(
        query=planner_prompt,
        runner=planner_runner,
        session_service=session_service,
        user_id=user_id,
        session_id=session_id,
    )
    planner = parse_json_response(planner_raw, PlannerOutput)

    retriever = RetrieverOutput(results=[])
    if planner.needs_rag:
        retrieval_query = " ".join(planner.tool_hints) if planner.tool_hints else user_question
        retriever_raw = await call_agent_async(
            query=retrieval_query,
            runner=retriever_runner,
            session_service=session_service,
            user_id=user_id,
            session_id=session_id,
        )
        retriever = parse_json_response(retriever_raw, RetrieverOutput)

    analyst = None
    if planner.needs_csv_analysis:
        analyst_prompt = f"""
Analyze this expense CSV:
csv_path={profile.last_csv_path}

User question:
{user_question}
""".strip()

        analyst_raw = await call_agent_async(
            query=analyst_prompt,
            runner=analyst_runner,
            session_service=session_service,
            user_id=user_id,
            session_id=session_id,
        )
        analyst = parse_json_response(analyst_raw, AnalystOutput)

    budget_result = None
    lowered = user_question.lower()
    if planner.category == "affordability":
        purchase_amount = None

        import re
        match = re.search(r"(\d+(?:\.\d+)?)", user_question)
        if match:
            purchase_amount = float(match.group(1))

        if profile.monthly_income is None:
            profile.monthly_income = 2500.0
            memory.save_profile(user_id, session_id, profile)

        if profile.savings_goal_pct is None:
            profile.savings_goal_pct = 20.0
            memory.save_profile(user_id, session_id, profile)

        total_spent = analyst.summary.total_spent if analyst else 0.0
        budget_result = budget_check(
            monthly_income=profile.monthly_income,
            total_spent=total_spent,
            savings_target_pct=profile.savings_goal_pct,
            purchase_amount=purchase_amount,
        )

    advisor_payload = {
        "user_question": user_question,
        "session_profile": profile.model_dump(),
        "analyzed_expenses": analyst.model_dump() if analyst else None,
        "top_spend_summary": {
            "top_category": analyst.summary.top_category,
            "category_breakdown": analyst.summary.category_breakdown
        } if analyst else None,
        "retrieved_finance_guidance": retriever.model_dump(),
        "budget_check_result": budget_result,
    }

    advisor_raw = await call_agent_async(
        query=json.dumps(advisor_payload, indent=2),
        runner=advisor_runner,
        session_service=session_service,
        user_id=user_id,
        session_id=session_id,
    )
    advisor = parse_json_response(advisor_raw, AdvisorOutput)

    reviewer_payload = {
        "draft_answer": advisor.model_dump(),
        "analysis": analyst.model_dump() if analyst else None,
        "retrieval": retriever.model_dump(),
        "session_profile": profile.model_dump(),
    }

    reviewer_raw = await call_agent_async(
        query=json.dumps(reviewer_payload, indent=2),
        runner=reviewer_runner,
        session_service=session_service,
        user_id=user_id,
        session_id=session_id,
    )
    review = parse_json_response(reviewer_raw, ReviewOutput)

    final_answer = review.improved_answer if review.improved_answer else advisor.answer

    if analyst:
        profile.notes["last_total_spent"] = analyst.summary.total_spent
        profile.notes["last_top_category"] = analyst.summary.top_category
        memory.save_profile(user_id, session_id, profile)

    return final_answer


def update_session_defaults(user_id: str = "user_1", session_id: str = "s1") -> None:
    memory = SessionMemory()
    profile = memory.load_profile(user_id, session_id)

    if profile.monthly_income is None:
        profile.monthly_income = 2500.0
    if profile.savings_goal_pct is None:
        profile.savings_goal_pct = 20.0
    if not profile.last_csv_path:
        profile.last_csv_path = "data/expenses.csv"

    memory.save_profile(user_id, session_id, profile)


async def main():
    update_session_defaults()

    print("AI Financial Assistant")
    print("Type 'exit' to quit.\n")

    while True:
        user_question = input("You: ").strip()
        if user_question.lower() in {"exit", "quit"}:
            break

        try:
            answer = await run_financial_assistant(user_question=user_question)
            print(f"\nAssistant:\n{answer}\n")
        except Exception as e:
            print(f"\nError: {e}\n")


if __name__ == "__main__":
    asyncio.run(main())