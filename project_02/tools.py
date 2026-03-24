import json
from pathlib import Path
from typing import Dict, Any, List, Optional

import pandas as pd
from google.adk.tools.function_tool import FunctionTool

from rag import search_kb


def kb_search(query: str, k: int = 4) -> Dict[str, Any]:
    """
    Search finance knowledge base using FAISS + embeddings.
    """
    return search_kb(query=query, k=k)


def load_expense_csv(csv_path: str) -> Dict[str, Any]:
    """
    Reads a CSV file and returns basic info.
    Expected columns:
    - date
    - category
    - amount
    - description (optional)
    """
    try:
        path = Path(csv_path)
        if not path.exists():
            return {"status": "error", "message": f"CSV not found: {csv_path}"}

        df = pd.read_csv(path)
        expected = {"date", "category", "amount"}
        if not expected.issubset(set(df.columns.str.lower())):
            df.columns = [c.lower() for c in df.columns]
        else:
            df.columns = [c.lower() for c in df.columns]

        missing = [c for c in ["date", "category", "amount"] if c not in df.columns]
        if missing:
            return {"status": "error", "message": f"Missing required columns: {missing}"}

        df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df.dropna(subset=["amount", "date", "category"]).copy()

        return {
            "status": "success",
            "rows": len(df),
            "columns": df.columns.tolist(),
            "sample": df.head(5).to_dict(orient="records"),
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}


def analyze_expenses(csv_path: str) -> Dict[str, Any]:
    """
    Analyze user expenses from CSV.
    """
    try:
        path = Path(csv_path)
        if not path.exists():
            return {"status": "error", "message": f"CSV not found: {csv_path}"}

        df = pd.read_csv(path)
        df.columns = [c.lower() for c in df.columns]

        required = ["date", "category", "amount"]
        for col in required:
            if col not in df.columns:
                return {"status": "error", "message": f"Missing column: {col}"}

        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
        df["category"] = df["category"].astype(str).str.strip()

        df = df.dropna(subset=["date", "amount", "category"]).copy()
        if df.empty:
            return {"status": "error", "message": "No valid rows found after cleaning."}

        total_spent = float(df["amount"].sum())
        total_transactions = int(len(df))
        average_transaction = float(df["amount"].mean())

        category_breakdown = (
            df.groupby("category")["amount"]
            .sum()
            .sort_values(ascending=False)
            .round(2)
            .to_dict()
        )

        top_category = next(iter(category_breakdown.keys()), "Unknown")

        df["month"] = df["date"].dt.to_period("M").astype(str)
        monthly_spend = (
            df.groupby("month")["amount"]
            .sum()
            .sort_index()
            .round(2)
            .to_dict()
        )

        red_flags = []
        if top_category.lower() in {"entertainment", "shopping", "food delivery"}:
            red_flags.append(f"High discretionary spending detected in '{top_category}'.")

        if average_transaction > 200:
            red_flags.append("Average transaction size is relatively high.")

        insights = [
            f"Top spending category is {top_category}.",
            f"Total spent is {round(total_spent, 2)} across {total_transactions} transactions.",
            f"Average transaction size is {round(average_transaction, 2)}.",
        ]

        total = df["amount"].sum()
        category_pct = {
            k: round((v / total) * 100, 2)
            for k, v in category_breakdown.items()
        }

        return {
            "status": "success",
            "summary": {
                "total_spent": round(total_spent, 2),
                "average_transaction": round(average_transaction, 2),
                "total_transactions": total_transactions,
                "top_category": top_category,
                "category_breakdown": category_breakdown,
                "monthly_spend": monthly_spend,
            },
            "category_percentages": category_pct,
            "red_flags": red_flags,
            "insights": insights,
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}


def budget_check(
    monthly_income: float,
    total_spent: float,
    savings_target_pct: float,
    purchase_amount: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Check if user can afford a purchase while maintaining savings target.
    """
    try:
        monthly_income = float(monthly_income)
        total_spent = float(total_spent)
        savings_target_pct = float(savings_target_pct)

        if monthly_income <= 0:
            return {"status": "error", "message": "monthly_income must be > 0"}

        if savings_target_pct < 0 or savings_target_pct > 100:
            return {"status": "error", "message": "savings_target_pct must be between 0 and 100"}

        target_savings_amount = monthly_income * (savings_target_pct / 100.0)
        actual_remaining = monthly_income - total_spent

        can_afford = None
        reasoning = "Purchase amount not provided."

        if purchase_amount is not None:
            purchase_amount = float(purchase_amount)
            can_afford = (actual_remaining - purchase_amount) >= target_savings_amount
            if can_afford:
                reasoning = "User can afford the purchase while maintaining the savings target."
            else:
                reasoning = "User cannot afford the purchase without hurting the savings target."

        return {
            "status": "success",
            "monthly_income": round(monthly_income, 2),
            "total_spent": round(total_spent, 2),
            "savings_target_pct": round(savings_target_pct, 2),
            "target_savings_amount": round(target_savings_amount, 2),
            "actual_remaining": round(actual_remaining, 2),
            "can_afford": can_afford,
            "reasoning": reasoning,
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}


def save_report(report_text: str, file_path: str = "data/final_report.txt") -> Dict[str, Any]:
    """
    Save the final report to a local file.
    """
    try:
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(report_text, encoding="utf-8")
        return {"status": "success", "saved_to": str(path.resolve())}
    except Exception as e:
        return {"status": "error", "message": str(e)}


kb_search_tool = FunctionTool(kb_search)
load_expense_csv_tool = FunctionTool(load_expense_csv)
analyze_expenses_tool = FunctionTool(analyze_expenses)
budget_check_tool = FunctionTool(budget_check)
save_report_tool = FunctionTool(save_report)