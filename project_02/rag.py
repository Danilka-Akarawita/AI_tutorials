import os
import json
from pathlib import Path
from typing import List, Dict, Any

import numpy as np
import faiss
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(override=True)

EMBED_MODEL = os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")


def chunk_text(text: str, chunk_chars: int = 900, overlap: int = 150) -> List[str]:
    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(n, start + chunk_chars)
        chunks.append(text[start:end].strip())
        if end == n:
            break
        start = max(0, end - overlap)
    return [c for c in chunks if c]


def embed_texts(client: OpenAI, texts: List[str]) -> np.ndarray:
    resp = client.embeddings.create(model=EMBED_MODEL, input=texts)
    vectors = [row.embedding for row in resp.data]
    return np.array(vectors, dtype=np.float32)


def build_kb_index() -> None:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY not set.")

    client = OpenAI(api_key=api_key)

    base_dir = Path(__file__).parent
    kb_dir = base_dir / "kb"
    data_dir = base_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    text_files = sorted(kb_dir.glob("*.txt"))
    if not text_files:
        raise RuntimeError("No .txt files found in ./kb")

    all_chunks: List[Dict[str, Any]] = []
    all_texts: List[str] = []

    for file_path in text_files:
        text = file_path.read_text(encoding="utf-8")
        chunks = chunk_text(text)
        for i, chunk in enumerate(chunks):
            meta = {
                "source_file": file_path.name,
                "chunk_id": f"{file_path.stem}:c{i}",
                "text": chunk,
            }
            all_chunks.append(meta)
            all_texts.append(chunk)

    vectors = embed_texts(client, all_texts)
    dim = vectors.shape[1]

    index = faiss.IndexFlatL2(dim)
    index.add(vectors)

    faiss.write_index(index, str(data_dir / "kb_index.faiss"))
    with open(data_dir / "kb_chunks.json", "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)

    print("Knowledge base index built successfully.")


def search_kb(query: str, k: int = 4) -> Dict[str, Any]:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return {"status": "error", "message": "OPENAI_API_KEY not set."}

    base_dir = Path(__file__).parent
    data_dir = base_dir / "data"
    index_path = data_dir / "kb_index.faiss"
    chunks_path = data_dir / "kb_chunks.json"

    if not index_path.exists() or not chunks_path.exists():
        return {"status": "error", "message": "KB index missing. Run build_kb_index.py first."}

    try:
        with open(chunks_path, "r", encoding="utf-8") as f:
            chunks = json.load(f)

        index = faiss.read_index(str(index_path))
        client = OpenAI(api_key=api_key)
        qvec = embed_texts(client, [query])

        distances, indices = index.search(qvec, k)

        results = []
        for rank, idx in enumerate(indices[0].tolist()):
            if idx < 0 or idx >= len(chunks):
                continue
            row = chunks[idx]
            results.append(
                {
                    "source_file": row["source_file"],
                    "chunk_id": row["chunk_id"],
                    "text": row["text"],
                    "score": float(distances[0][rank]),
                }
            )

        return {"status": "success", "results": results}
    except Exception as e:
        return {"status": "error", "message": str(e)}