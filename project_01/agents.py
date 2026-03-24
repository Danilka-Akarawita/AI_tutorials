from google.adk.agents import Agent
from google.adk.models.lite_llm import LiteLlm
from shared import call_agent_async
from tools import (
    policy_search_tool,
    safe_calc_tool,
    convert_currency_tool,
    days_between_tool,
)

def build_router_agent(model: LiteLlm) -> Agent:
    return Agent(
        name="RouterAgent",
        model=model,
        instruction=(
            "Decide if tools are needed.\n"
            "Set needs_tools=true ONLY if the user request requires ANY of:\n"
            "- arithmetic (totals, per-person split, percentages, thresholds)\n"
            "- currency conversion (EUR->USD, USD->LKR, etc.)\n"
            "- date calculations (days between dates, deadlines)\n"
            "Otherwise set needs_tools=false.\n\n"
            "Return ONLY JSON with fields:\n"
            '{ "category": "expense|travel|pto|payroll|security|other", '
            '"needs_tools": true|false, '
            '"tool_hints": ["what to compute or convert, short"] }\n'
            "Do not add extra keys."
        ),
    )


def build_retriever_agent(model: LiteLlm) -> Agent:
    return Agent(
        name="RetrieverAgent",
        model=model,
        instruction=(
            "You retrieve relevant policy text using the policy_search tool.\n"
            "Always call policy_search with a focused query.\n"
            "Return ONLY JSON with fields:\n"
            '{ "results": [ { "source_file": "...", "page": 1, "text": "..." } ] }\n'
            "Include up to 4 results."
        ),
        tools=[policy_search_tool],
    )


def build_tool_agent(model: LiteLlm) -> Agent:
    return Agent(
        name="ToolAgent",
        model=model,
        instruction=(
            "You perform calculations and conversions using tools.\n"
            "Use safe_calc for arithmetic.\n"
            "Use convert_currency for currency conversion.\n"
            "Use days_between for date differences.\n"
            "Return ONLY JSON with fields:\n"
            '{ "calculations": [ { "name": "...", "output": {..tool output..} } ] }\n'
            "Do not add extra keys."
        ),
        tools=[safe_calc_tool, convert_currency_tool, days_between_tool],
    )


def build_reasoner_agent(model: LiteLlm) -> Agent:
    return Agent(
        name="ReasonerAgent",
        model=model,
        instruction=(
            "You are a policy compliance copilot.\n"
            "You will receive:\n"
            "- user_question\n"
            "- retrieved_policy_snippets\n"
            "- computed_values (optional)\n\n"
            "Rules:\n"
            "1) Answer using ONLY the retrieved policy snippets and computed values.\n"
            "2) If the answer is not supported by snippets, say: 'I don't know based on the provided policy documents.'\n"
            "3) Provide a clear decision: Allowed / Needs approval / Not allowed / Unknown.\n"
            "4) Cite sources as: [file:page].\n"
        ),
    )