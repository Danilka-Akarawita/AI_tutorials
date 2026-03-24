from typing import List, Dict, Any, Optional, Literal
from pydantic import BaseModel, Field


class PlannerOutput(BaseModel):
    category: Literal["expense_analysis", "budgeting", "savings", "affordability", "general"]
    needs_rag: bool
    needs_csv_analysis: bool
    needs_calculation: bool
    tool_hints: List[str] = Field(default_factory=list)


class RetrievedChunk(BaseModel):
    source_file: str
    chunk_id: str
    text: str
    score: float


class RetrieverOutput(BaseModel):
    results: List[RetrievedChunk] = Field(default_factory=list)


class ExpenseSummary(BaseModel):
    total_spent: float
    average_transaction: float
    total_transactions: int
    top_category: str
    category_breakdown: Dict[str, float]
    monthly_spend: Dict[str, float]


class BudgetCheckOutput(BaseModel):
    monthly_income: float
    total_spent: float
    savings_target_pct: float
    target_savings_amount: float
    actual_remaining: float
    can_afford: bool
    reasoning: str


class AnalystOutput(BaseModel):
    summary: ExpenseSummary
    red_flags: List[str] = Field(default_factory=list)
    insights: List[str] = Field(default_factory=list)


class AdvisorOutput(BaseModel):
    recommendations: List[str] = Field(default_factory=list)
    budget_plan: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    answer: str


class ReviewOutput(BaseModel):
    grounded: bool
    issues: List[str] = Field(default_factory=list)
    improved_answer: str


class SessionProfile(BaseModel):
    user_name: Optional[str] = None
    monthly_income: Optional[float] = None
    savings_goal_pct: Optional[float] = None
    currency: str = "USD"
    last_csv_path: Optional[str] = None
    notes: Dict[str, Any] = Field(default_factory=dict)