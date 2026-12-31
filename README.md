# NOVAQ — Document Intelligence

A local-first Retrieval-Augmented Generation (RAG) document assistant built with Streamlit, FAISS, Sentence Transformers, BM25, cross-encoder reranking, Tesseract OCR, and Ollama.

## What is included

- `app.py` — Streamlit chat application, document management, camera capture, file-upload fallback, citations, summaries and evaluation display.
- `build_vector_store.py` — extracts and chunks files in `documents/`, creates normalized embeddings, and writes `faiss.index` + `chunks.json`.
- `src/document_loader.py` — TXT/PDF/image extraction and OCR for scanned PDFs and images.
- `src/embedder.py` — `all-MiniLM-L6-v2` sentence embeddings.
- `src/retriever.py` — FAISS semantic search, BM25 lexical search, reciprocal-rank fusion and cross-encoder reranking.
- `src/generator.py` — Ollama answer generation, follow-up question rewriting and document summaries.
- `src/evaluator.py` — response-quality and hallucination evaluation.
- `src/text_splitter.py` — page-aware text chunking.
- `src/vector_store.py` — vector-store helper functions.
- `project_diagnostics.py` — checks dependencies, Ollama and vector-store alignment.
- `START_NOVAQ.bat` — Windows launcher.
- `requirements.txt` — Python dependencies.

## Requirements

- Windows 10/11 (the instructions below are for PowerShell).
- Python 3.10 or 3.11 recommended.
- Ollama installed and running, with `llama3.2:3b` available.
- Tesseract OCR installed for image/scanned-PDF OCR.
- Poppler installed for scanned-PDF page rendering.
- Internet is needed on first run to download the embedding and reranker model weights. After they are cached, those models can run locally.

## First-time setup

1. Extract this ZIP to a normal writable folder, for example `C:\AI\NOVAQ`.
2. Open that extracted folder in VS Code (**File → Open Folder**).
3. Open the VS Code PowerShell terminal and run:

   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```

   If PowerShell blocks activation, run this once in that terminal and retry activation:

   ```powershell
   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
   .\.venv\Scripts\Activate.ps1
   ```

4. Install/start Ollama and pull the model once:

   ```powershell
   ollama pull llama3.2:3b
   ollama list
   ```

   Keep the Ollama service running while using NOVAQ.

5. Put your own `.pdf`, `.txt`, `.png`, `.jpg`, or `.jpeg` files into `documents/`.
6. Configure OCR paths if Tesseract/Poppler are not on PATH. In the same PowerShell terminal, set the actual paths on your computer, for example:

   ```powershell
   $env:TESSERACT_CMD = 'C:\Program Files\Tesseract-OCR\tesseract.exe'
   $env:POPPLER_PATH = 'C:\path\to\poppler\Library\bin'
   ```

7. Build the index and start the app:

   ```powershell
   python build_vector_store.py
   streamlit run app.py
   ```

8. Open the local address printed by Streamlit (normally `http://localhost:8501`).

## Daily use

- Add/remove documents in `documents/` using the app or file explorer, then use the app's processing control to rebuild the index when the document set changes.
- Use the camera capture control for live page capture. If it is unavailable, allow camera access for `localhost` in the browser and enable camera access in Windows Privacy settings. The file uploader is the fallback.
- Ask focused questions. NOVAQ should answer from retrieved document context and show source information.
- Ask for a document summary or an overview of all indexed documents for broader summaries.

## Important data and safety notes

- `documents/`, `faiss.index`, and `chunks.json` are user data / generated index data. Back them up before deleting or rebuilding.
- Rebuilding the vector store replaces `faiss.index` and `chunks.json` using the current files in `documents/`.
- Do not upload confidential documents to a shared/public machine. The LLM and retrieval pipeline are local, but first-time model downloads use external model hosting.
- Camera access is controlled by Windows and the browser. The app cannot bypass denied permissions.
- OCR quality depends on image sharpness, lighting, page angle, language and installed language packs.
- Answer quality depends on the documents, retrieval, model and evaluation. Always verify high-stakes information against the source document.

## Troubleshooting

**`ollama` is not recognized:** install Ollama, reopen the terminal, then run `ollama list`.

**Model not found:** run `ollama pull llama3.2:3b`.

**Tesseract not found:** set `TESSERACT_CMD` to the full `tesseract.exe` path.

**Scanned PDF OCR fails:** set `POPPLER_PATH` to the Poppler `Library\bin` folder and verify Tesseract.

**Camera unavailable:** allow camera access for `localhost` in Chrome/Edge and in Windows Settings → Privacy & security → Camera; use image upload if needed.

**FAISS/chunks mismatch:** stop the app and run `python build_vector_store.py` after confirming `documents/` contains the intended files.

## Verification

Run:

```powershell
python -m compileall -q app.py build_vector_store.py project_diagnostics.py src
python project_diagnostics.py
```

Then perform an end-to-end check in the app: upload a small TXT file with a known fact, process it, ask a question whose answer is present, and ask an unrelated question to check abstention. Test a scanned PDF and camera capture separately on the target computer.

**Release status:** this package includes the full application source and setup files. Python syntax compilation can be checked before installation, but successful end-to-end operation still depends on the local Windows environment, installed OCR tools, Ollama service/model, model downloads, browser camera permissions and real document tests. Do not label it production-verified until those checks pass on the target computer.
