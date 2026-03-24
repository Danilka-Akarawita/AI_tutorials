"""
Similarity Search (with Scores) using OpenAI Embeddings
+ sklearn cosine_similarity

Run:
    python 01_similarity_search_sklearn.py
"""

import os
import numpy as np
from typing import List

from openai import OpenAI
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv(override=True)

# Ensure OPENAI_API_KEY is in .env
client = OpenAI()


def embed_texts(texts: List[str], model: str = "text-embedding-3-small") -> np.ndarray:
    """
    Generate embeddings using OpenAI and return as numpy array.
    """
    response = client.embeddings.create(
        model=model,
        input=texts
    )
    embeddings = [item.embedding for item in response.data]
    return np.array(embeddings)


def main():
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY not found in environment.")

    corpus = [
        "Employees accrue 1.5 PTO days per month, totaling 18 days per year.",
        "Payroll runs biweekly on Fridays.",
        "Meals under $75 do not require itemized receipts.",
        "Lost laptops must be reported within 24 hours.",
        "Core working hours are 10:00 to 16:00 local time.",
    ]

    query = "How many paid leave days do employees receive annually?"

    # Generate embeddings
    corpus_embeddings = embed_texts(corpus)
    query_embedding = embed_texts([query])

    # Compute cosine similarity
    similarities = cosine_similarity(query_embedding, corpus_embeddings)[0]

    # Sort results
    ranked_indices = similarities.argsort()[::-1]

    print("Query:", query)
    print("\nTop Matches:\n")

    for idx in ranked_indices[:3]:
        print(f"Score: {similarities[idx]:.4f}")
        print(f"Text: {corpus[idx]}\n")


if __name__ == "__main__":
    main()