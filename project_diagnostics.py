"""Read-only diagnostics for MY AI RAG chatbot."""
from pathlib import Path
import importlib.util
import json
import shutil
import subprocess
import sys

BASE = Path(__file__).resolve().parent


def check_module(name):
    return importlib.util.find_spec(name) is not None


def main():
    print("MY AI RAG CHATBOT — DIAGNOSTICS")
    print("Python:", sys.version.split()[0])
    print("Project:", BASE)
    print("\nDEPENDENCIES")
    modules = [
        "streamlit", "faiss", "numpy", "sentence_transformers",
        "rank_bm25", "ollama", "pypdf", "PIL", "pdf2image",
        "pytesseract", "cv2"
    ]
    missing = []
    for name in modules:
        ok = check_module(name)
        print(f"{'OK' if ok else 'MISSING':8} {name}")
        if not ok:
            missing.append(name)

    print("\nEXTERNAL TOOLS")
    tess = shutil.which("tesseract")
    poppler = shutil.which("pdftoppm")
    print("Tesseract on PATH:", tess or "not found on PATH (configured Windows path may still work)")
    print("Poppler on PATH:", poppler or "not found on PATH (configured path may still work)")

    print("\nOLLAMA")
    try:
        result = subprocess.run(
            ["ollama", "list"], capture_output=True, text=True,
            timeout=10, check=False
        )
        print(result.stdout.strip() or result.stderr.strip() or f"exit={result.returncode}")
    except Exception as exc:
        print("Ollama check failed:", exc)

    index_path = BASE / "faiss.index"
    chunks_path = BASE / "chunks.json"
    print("\nVECTOR STORE")
    print("faiss.index:", "present" if index_path.exists() else "missing")
    print("chunks.json:", "present" if chunks_path.exists() else "missing")
    if index_path.exists() and chunks_path.exists() and check_module("faiss"):
        try:
            import faiss
            index = faiss.read_index(str(index_path))
            data = json.loads(chunks_path.read_text(encoding="utf-8"))
            chunks = data.get("chunks", [])
            metadata = data.get("metadata", [])
            print("FAISS vectors:", index.ntotal)
            print("FAISS dimension:", index.d)
            print("Chunk records:", len(chunks))
            print("Metadata records:", len(metadata))
            print("Index/chunks aligned:", index.ntotal == len(chunks) == len(metadata))
        except Exception as exc:
            print("Vector-store validation failed:", exc)

    if missing:
        print("\nMissing Python dependencies detected. Install with:")
        print("python -m pip install -r requirements.txt")
    else:
        print("\nAll required Python modules are discoverable.")


if __name__ == "__main__":
    main()
