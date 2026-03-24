import os
import json
from pathlib import Path
from typing import List, Dict, Any

import numpy as np
import faiss
from pypdf import PdfReader
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(override=True)

EMBED_MODEL = "text-embedding-3-small"


def extract_pdf_pages(pdf_path: str) -> List[Dict[str, Any]]:
    reader = PdfReader(pdf_path)
    pages = []
    for i, page in enumerate(reader.pages):
        txt = page.extract_text() or ""
        txt = " ".join(txt.split())
        if txt.strip():
            pages.append({"page": i + 1, "text": txt})
    return pages


def chunk_text(text: str, chunk_chars: int = 900, overlap: int = 150) -> List[str]:
    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(n, start + chunk_chars)
        chunks.append(text[start:end])
        if end == n:
            break
        start = max(0, end - overlap)
    return [c.strip() for c in chunks if c.strip()]


def embed_texts(client: OpenAI, texts: List[str]) -> np.ndarray:
    resp = client.embeddings.create(model=EMBED_MODEL, input=texts)
    vecs = [item.embedding for item in resp.data]
    return np.array(vecs, dtype=np.float32)


def main() -> None:
    print("Building policy index from PDFs...")
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY not set.")

    client = OpenAI(api_key=api_key)

    base_dir = Path(__file__).parent
    pdf_dir = base_dir / "pdfs"
    out_dir = base_dir / "data"
    out_dir.mkdir(parents=True, exist_ok=True)

    pdf_files = sorted(pdf_dir.glob("*.pdf"))
    if not pdf_files:
        raise RuntimeError("No PDFs found in ./pdfs. Add policy PDFs and rerun.")

    all_chunks: List[Dict[str, Any]] = []
    chunk_texts: List[str] = []

    for pdf in pdf_files:
        pages = extract_pdf_pages(str(pdf))
        for p in pages:
            chunks = chunk_text(p["text"])
            for ci, ch in enumerate(chunks):
                meta = {
                    "source_file": pdf.name,
                    "page": p["page"],
                    "chunk_id": f"{pdf.name}:p{p['page']}:c{ci}",
                    "text": ch,
                }
                all_chunks.append(meta)
                chunk_texts.append(ch)

    print(f"Total chunks: {len(chunk_texts)}")
    print("Embedding chunks...")
    vectors = embed_texts(client, chunk_texts)

    dim = vectors.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(vectors)

    index_path = out_dir / "index.faiss"
    chunks_path = out_dir / "chunks.json"

    faiss.write_index(index, str(index_path))
    with open(chunks_path, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)

    print(f"Saved FAISS index to: {index_path}")
    print(f"Saved chunks metadata to: {chunks_path}")


if __name__ == "__main__":
    main()