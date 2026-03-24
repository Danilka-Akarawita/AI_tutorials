import os
import json
import re
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List

import numpy as np
import faiss
from openai import OpenAI
from google.adk.tools.function_tool import FunctionTool

EMBED_MODEL = "text-embedding-3-small"


def _load_index_and_chunks() -> tuple[Any, List[Dict[str, Any]]]:
    base_dir = Path(__file__).parent
    index_path = base_dir / "data" / "index.faiss"
    chunks_path = base_dir / "data" / "chunks.json"

    if not index_path.exists() or not chunks_path.exists():
        raise RuntimeError(
            "Index files not found. Run: python 01_build_policy_index.py"
        )

    index = faiss.read_index(str(index_path))
    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    return index, chunks


def _embed_query(client: OpenAI, query: str) -> np.ndarray:
    resp = client.embeddings.create(model=EMBED_MODEL, input=[query])
    vec = np.array([resp.data[0].embedding], dtype=np.float32)
    return vec


def policy_search(query: str, k: int = 4) -> dict:
    """
    Returns top-k policy chunks with metadata from FAISS.
    """
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return {"status": "error", "message": "OPENAI_API_KEY not set."}

    try:
        index, chunks = _load_index_and_chunks()
        client = OpenAI(api_key=api_key)
        qvec = _embed_query(client, query)
        distances, indices = index.search(qvec, k)

        results = []
        for rank, idx in enumerate(indices[0].tolist()):
            if idx < 0 or idx >= len(chunks):
                continue
            c = chunks[idx]
            results.append(
                {
                    "rank": rank + 1,
                    "distance": float(distances[0][rank]),
                    "source_file": c.get("source_file", ""),
                    "page": c.get("page", ""),
                    "chunk_id": c.get("chunk_id", ""),
                    "text": c.get("text", ""),
                }
            )

        return {"status": "success", "results": results}
    except Exception as e:
        return {"status": "error", "message": str(e)}


def safe_calc(expression: str) -> dict:
    """
    Safe calculator for basic math expressions.
    """
    if not re.fullmatch(r"[0-9+\-*/(). ]+", expression or ""):
        return {"status": "error", "message": "Invalid expression."}
    try:
        value = eval(expression)
        return {"status": "success", "value": float(value)}
    except Exception:
        return {"status": "error", "message": "Calculation error."}


def convert_currency(amount: float, rate: float) -> dict:
    """
    Generic conversion: amount * rate.
    Example: USD->LKR rate.
    """
    try:
        if rate <= 0:
            return {"status": "error", "message": "Rate must be > 0."}
        return {"status": "success", "converted": round(float(amount) * float(rate), 2)}
    except Exception:
        return {"status": "error", "message": "Invalid inputs."}


def days_between(date1: str, date2: str, fmt: str = "%Y-%m-%d") -> dict:
    """
    Calculates day difference between two dates.
    """
    try:
        d1 = datetime.strptime(date1, fmt).date()
        d2 = datetime.strptime(date2, fmt).date()
        return {"status": "success", "days": abs((d2 - d1).days)}
    except Exception:
        return {"status": "error", "message": f"Invalid dates. Use format {fmt}."}


policy_search_tool = FunctionTool(policy_search)
safe_calc_tool = FunctionTool(safe_calc)
convert_currency_tool = FunctionTool(convert_currency)
days_between_tool = FunctionTool(days_between)