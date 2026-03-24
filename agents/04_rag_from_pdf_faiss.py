"""
Simple PDF-based RAG Application
- Loads PDF files
- Extracts and chunks text
- Stores embeddings in FAISS
- Uses gpt-4.1-mini to answer

Run:
    python 04_rag_from_pdf_faiss.py
"""

import os
import faiss
import numpy as np
from typing import List
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from pypdf import PdfReader

load_dotenv(override=True)

client = OpenAI()

EMBEDDING_MODEL = "text-embedding-3-small"
LLM_MODEL = "gpt-4.1-mini"


# ----------------------------
# Step 1: Load PDF Text
# ----------------------------

def load_pdf_text(pdf_path: str) -> str:
    reader = PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        if page.extract_text():
            text += page.extract_text() + "\n"
    return text


# ----------------------------
# Step 2: Chunk Text
# ----------------------------

def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks


# ----------------------------
# Step 3: Create Embeddings
# ----------------------------

def embed_texts(texts: List[str]) -> np.ndarray:
    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=texts
    )
    vectors = [item.embedding for item in response.data]
    return np.array(vectors).astype("float32")


# ----------------------------
# Step 4: Build FAISS Index
# ----------------------------

def build_index(vectors: np.ndarray):
    dimension = vectors.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(vectors)
    return index


# ----------------------------
# Step 5: Retrieve
# ----------------------------

def retrieve(query: str, index, chunks: List[str], k: int = 3):
    query_vector = embed_texts([query])
    distances, indices = index.search(query_vector, k)
    return [chunks[i] for i in indices[0]]


# ----------------------------
# Step 6: Generate Answer
# ----------------------------

def generate_answer(question: str, context_docs: List[str]) -> str:
    context = "\n\n".join(context_docs)

    prompt = f"""
Use ONLY the context below to answer the question.
If the answer is not found in the context, say you don't know.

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


# ----------------------------
# Main
# ----------------------------

def main():
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY not set.")

    pdf_folder = "pdfs"  # place your PDFs in this folder
    all_text = ""

    for pdf_file in Path(pdf_folder).glob("*.pdf"):
        print(f"Loading {pdf_file}")
        all_text += load_pdf_text(str(pdf_file)) + "\n"

    print("Chunking text...")
    chunks = chunk_text(all_text)

    print("Creating embeddings...")
    vectors = embed_texts(chunks)

    print("Building FAISS index...")
    index = build_index(vectors)

    question = "What does the document say about annual leave?"
    print("\nQuestion:", question)

    retrieved_chunks = retrieve(question, index, chunks, k=3)

    print("\nRetrieved Chunks:")
    for c in retrieved_chunks:
        print("-" * 40)
        print(c[:300])

    answer = generate_answer(question, retrieved_chunks)

    print("\nFinal Answer:")
    print(answer)


if __name__ == "__main__":
    main()