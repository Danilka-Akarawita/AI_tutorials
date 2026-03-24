import os
import faiss
import numpy as np
from typing import List

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(override=True)

client = OpenAI()

EMBEDDING_MODEL = "text-embedding-3-small"
LLM_MODEL = "gpt-4.1-mini"


# ---------------------------
# Step 1: Sample Knowledge Base
# ---------------------------

documents = [
    "Employees accrue 1.5 PTO days per month, totaling 18 days per year.",
    "Payroll runs biweekly on Fridays. Timesheets are due Monday 10:00 a.m.",
    "Meals under $75 do not require itemized receipts. Alcohol is not reimbursable.",
    "Lost laptops must be reported within 24 hours to security.",
    "Core working hours are 10:00 to 16:00 local time."
]


# ---------------------------
# Step 2: Create Embeddings
# ---------------------------

def embed_texts(texts: List[str]) -> np.ndarray:
    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=texts
    )
    vectors = [item.embedding for item in response.data]
    return np.array(vectors).astype("float32")


# ---------------------------
# Step 3: Build FAISS Index
# ---------------------------

def build_faiss_index(vectors: np.ndarray):
    dimension = vectors.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(vectors)
    return index


# ---------------------------
# Step 4: Retrieve Top-K
# ---------------------------

def retrieve(query: str, index, k: int = 3):
    query_vector = embed_texts([query])
    distances, indices = index.search(query_vector, k)
    return [documents[i] for i in indices[0]]


# ---------------------------
# Step 5: Generate Answer
# ---------------------------

def generate_answer(question: str, context_docs: List[str]) -> str:
    context = "\n".join(context_docs)

    prompt = f"""
Use the context below to answer the question.
If the answer is not in the context, say you don't know.

Context:
{context}

Question:
{question}
"""

    response = client.responses.create(
        model=LLM_MODEL,
        input=prompt
    )

    return response.output_text.strip()


# ---------------------------
# Main Execution
# ---------------------------

def main():
    print("Script started")
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY not set.")

    print("Building embeddings...")
    doc_vectors = embed_texts(documents)

    print("Building FAISS index...")
    index = build_faiss_index(doc_vectors)

    question = "How many PTO days do employees get per year?"
    print("\nQuestion:", question)

    retrieved_docs = retrieve(question, index, k=3)

    print("\nRetrieved Documents:")
    for doc in retrieved_docs:
        print("-", doc)

    answer = generate_answer(question, retrieved_docs)

    print("\nFinal Answer:")
    print(answer)


if __name__ == "__main__":
    main()