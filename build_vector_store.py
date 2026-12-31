"""Build FAISS + chunks.json from files in ./documents."""
from pathlib import Path
import faiss
import json
import os
import tempfile

import faiss
import numpy as np

from src.document_loader import extract_pages
from src.text_splitter import split_text
from src.embedder import generate_embeddings

BASE_DIR = Path(__file__).resolve().parent
DOCUMENTS_DIR = BASE_DIR / "documents"
INDEX_PATH = BASE_DIR / "faiss.index"
CHUNKS_PATH = BASE_DIR / "chunks.json"
SUPPORTED = {".pdf", ".txt", ".png", ".jpg", ".jpeg"}


def main():
    DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(
        p for p in DOCUMENTS_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED
    )
    if not files:
        raise RuntimeError(
            f"No supported documents found in {DOCUMENTS_DIR}. "
            "Add PDF, TXT, PNG, JPG, or JPEG files first."
        )

    all_chunks = []
    all_metadata = []
    print(f"Found {len(files)} document(s).")

    for path in files:
        print(f"Reading: {path.name}")
        pages = extract_pages(path)
        page_chunks = split_text(pages, chunk_size=100, overlap=15)
        if not page_chunks:
            print(f"WARNING: No readable text found in {path.name}; skipped.")
            continue
        for chunk in page_chunks:
            text = str(chunk.get("content", "")).strip()
            if not text:
                continue
            chunk_id = len(all_chunks)
            all_chunks.append({"content": text})
            all_metadata.append({
                "source": path.name,
                "page": chunk.get("page"),
                "chunk_id": chunk_id,
            })
        print(f"  -> {len(page_chunks)} chunk(s)")

    if not all_chunks:
        raise RuntimeError(
            "No readable text was extracted. Check OCR/Tesseract/Poppler and the input files."
        )

    print(f"Generating embeddings for {len(all_chunks)} chunks...")
    embeddings = np.asarray(generate_embeddings(all_chunks), dtype=np.float32)
    if embeddings.ndim != 2 or embeddings.shape[0] != len(all_chunks):
        raise RuntimeError("Embedding output shape does not match chunk count.")
    if not np.isfinite(embeddings).all():
        raise RuntimeError("Embedding output contains NaN or infinite values.")

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    if index.ntotal != len(all_chunks):
        raise RuntimeError("FAISS index count does not match chunk count.")

    payload = {"chunks": all_chunks, "metadata": all_metadata}

    # Write temporary files first, then replace outputs to reduce corruption risk.
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=BASE_DIR,
        delete=False, suffix=".json.tmp"
    ) as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        temp_json = Path(handle.name)
    temp_index = BASE_DIR / "faiss.index.tmp"
    try:
        faiss.write_index(index, str(temp_index))
        os.replace(temp_json, CHUNKS_PATH)
        os.replace(temp_index, INDEX_PATH)
    finally:
        for temp in (temp_json, temp_index):
            try:
                if temp.exists():
                    temp.unlink()
            except OSError:
                pass

    print("\nVECTOR STORE BUILD COMPLETE")
    print(f"Documents processed : {len(files)}")
    print(f"Chunks indexed      : {len(all_chunks)}")
    print(f"Embedding dimension : {embeddings.shape[1]}")
    print(f"FAISS index         : {INDEX_PATH}")
    print(f"Chunk metadata      : {CHUNKS_PATH}")


if __name__ == "__main__":
    main()
