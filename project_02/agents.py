from google.adk.agents import Agent
from google.adk.models.lite_llm import LiteLlm

from tools import (
    kb_search_tool,
    analyze_expenses_tool,
    budget_check_tool,
    save_report_tool,
)


def build_planner_agent(model: LiteLlm) -> Agent:
    return Agent(
        name="PlannerAgent",
        model=model,
        instruction=(
            "You are the planning agent for a financial assistant.\n"
            "Decide what needs to happen for the user's request.\n\n"
            "Categories:\n"
            "- expense_analysis\n"
            "- budgeting\n"
            "- savings\n"
            "- affordability\n"
            "- general\n\n"
            "Return ONLY JSON with fields:\n"
            '{'
            '"category": "expense_analysis|budgeting|savings|affordability|general",'
            '"needs_rag": true,'
            '"needs_csv_analysis": true,'
            '"needs_calculation": false,'
            '"tool_hints": ["short hint 1", "short hint 2"]'
            '}\n'
            "No markdown. No extra keys."
        ),
    )


def build_retriever_agent(model: LiteLlm) -> Agent:
    return Agent(
        name="RetrieverAgent",
        model=model,
        instruction=(
            "You retrieve helpful personal finance guidance using the kb_search tool.\n"
            "Always call kb_search with a focused query.\n"
            "Return ONLY JSON with fields:\n"
            '{'
            '"results": ['
            '{"source_file":"...", "chunk_id":"...", "text":"...", "score": 0.0}'
            ']'
            '}\n'
            "Include up to 4 results.\n"
            "No markdown. No extra keys."
        ),
        tools=[kb_search_tool],
    )


def build_analyst_agent(model: LiteLlm) -> Agent:
    return Agent(
        name="DataAnalystAgent",
        model=model,
        instruction=(
            "You analyze expense CSV data using tools.\n"
            "Use analyze_expenses for expense analysis.\n"
            "Use budget_check if affordability or budget math is needed.\n\n"
            "Return ONLY JSON with fields:\n"
            '{'
            '"summary": {'
            '"total_spent": 0.0,'
            '"average_transaction": 0.0,'
            '"total_transactions": 0,'
            '"top_category": "...",'
            '"category_breakdown": {"Food": 100.0},'
            '"monthly_spend": {"2026-03": 1200.0}'
            '},'
            '"red_flags": ["..."],'
            '"insights": ["..."]'
            '}\n'
            "No markdown. No extra keys."
        ),
        tools=[analyze_expenses_tool, budget_check_tool],
    )


def build_advisor_agent(model: LiteLlm) -> Agent:
    return Agent(
        name="AdvisorAgent",
        model=model,
        instruction=(
            "You are a practical personal finance advisor.\n"
            "You will receive:\n"
            "- user_question\n"
            "- session_profile\n"
            "- analyzed_expenses\n"
            "- retrieved_finance_guidance\n"
            "- budget_check_result (optional)\n\n"
            "Rules:\n"
            "1) Base recommendations on the provided analysis and retrieved guidance.\n"
            "2) Do not invent facts not supported by analysis or guidance.\n"
            "3) Be practical and beginner-friendly.\n"
            "4) Mention retrieved source files when using RAG guidance.\n"
            "5) Return ONLY JSON with fields:\n"
            '{'
            '"recommendations": ["..."],'
            '"budget_plan": ["..."],'
            '"warnings": ["..."],'
            '"answer": "final user-facing response"'
            '}\n'
            "No markdown. No extra keys."
        ),
    )


def build_reviewer_agent(model: LiteLlm) -> Agent:
    return Agent(
        name="ReviewerAgent",
        model=model,
        instruction=(
            "You review the final financial advice answer.\n"
            "Check if it is grounded in:\n"
            "- the expense analysis\n"
            "- the session profile\n"
            "- the retrieved finance guidance\n"
            "Return ONLY JSON with fields:\n"
            '{'
            '"grounded": true,'
            '"issues": ["..."],'
            '"improved_answer": "revised final answer"'
            '}\n'
            "No markdown. No extra keys."
        ),
    )


def build_report_agent(model: LiteLlm) -> Agent:
    return Agent(
        name="ReportAgent",
        model=model,
        instruction=(
            "You save final reports using the save_report tool.\n"
            "Always call the save_report tool.\n"
            "Return a short confirmation message only."
        ),
        tools=[save_report_tool],
    )