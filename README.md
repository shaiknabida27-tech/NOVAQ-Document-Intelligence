# NOVAQ — Document Intelligence

An AI-powered, local-first Retrieval-Augmented Generation (RAG) document assistant built with Streamlit, FAISS, Sentence Transformers, BM25, cross-encoder reranking, Tesseract OCR, and Ollama.

NOVAQ allows users to upload documents, extract text from scanned files, ask questions, generate summaries, and view source information through an interactive interface.

## Key Features

- **Document Processing:** Supports PDF, TXT, and image documents.
- **OCR:** Extracts text from scanned PDFs and images using Tesseract.
- **Semantic Search:** Uses Sentence Transformers and FAISS for vector-based retrieval.
- **Hybrid Retrieval:** Combines semantic search and BM25 lexical search.
- **Reranking:** Uses a cross-encoder to improve retrieval relevance.
- **AI Answer Generation:** Uses the local Ollama LLM.
- **Document Summarization:** Generates document summaries.
- **Source Information:** Displays retrieved document sources.
- **Evaluation:** Provides response-quality and hallucination evaluation.
- **Camera Capture:** Supports capturing document pages through the application.

## Technology Stack

| Component | Technology |
|---|---|
| Frontend | Streamlit |
| Programming Language | Python |
| Embeddings | Sentence Transformers |
| Vector Database | FAISS |
| Keyword Search | BM25 |
| Reranking | Cross-Encoder |
| LLM | Ollama – Llama 3.2:3B |
| OCR | Tesseract |
| PDF Processing | PyPDF, pdf2image |
| Image Processing | OpenCV, Pillow |

## Project Structure

```text
NOVAQ-Document-Intelligence/
│
├── app.py
├── build_vector_store.py
├── project_diagnostics.py
├── requirements.txt
├── README.md
├── START_NOVAQ.bat
├── .gitignore
│
├── documents/
│   └── PUT_YOUR_DOCUMENTS_HERE.txt
│
└── src/
    ├── __init__.py
    ├── document_loader.py
    ├── embedder.py
    ├── evaluator.py
    ├── generator.py
    ├── ocr_reader.py
    ├── retriever.py
    ├── text_splitter.py
    └── vector_store.py
```

## Requirements

- Windows 10/11.
- Python 3.10 or 3.11 recommended.
- Ollama installed.
- Tesseract OCR installed.
- Poppler installed for scanned PDF rendering.
- Internet connection for initial model downloads.

## Installation and Setup

### 1. Clone the repository

```powershell
git clone https://github.com/shaiknabida27-tech/NOVAQ-Document-Intelligence.git
cd NOVAQ-Document-Intelligence
```

### 2. Create a virtual environment

```powershell
py -3.11 -m venv .venv
```

### 3. Activate the virtual environment

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate the environment again.

### 4. Install dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 5. Install and configure Ollama

Install Ollama and download the required model:

```powershell
ollama pull llama3.2:3b
```

Verify the installed model:

```powershell
ollama list
```

Keep the Ollama service running while using NOVAQ.

### 6. Configure OCR tools

Install Tesseract OCR and Poppler.

If they are not available through PATH, configure their locations in PowerShell:

```powershell
$env:TESSERACT_CMD = 'C:\Program Files\Tesseract-OCR\tesseract.exe'
$env:POPPLER_PATH = 'C:\path\to\poppler\Library\bin'
```

Replace the Poppler example path with your actual installation directory.

### 7. Add documents

Place your PDF, TXT, PNG, JPG, or JPEG files inside:

```text
documents/
```

### 8. Build the vector store

```powershell
python build_vector_store.py
```

This processes the available documents and generates:

- `faiss.index`
- `chunks.json`

### 9. Launch NOVAQ

```powershell
python -m streamlit run app.py
```

Open the local address displayed in the terminal, normally:

```text
http://localhost:8501
```

## How NOVAQ Works

1. **Document Loading:** Reads PDF, TXT, and image files.
2. **Text Extraction:** Extracts document text and uses OCR when required.
3. **Chunking:** Splits extracted text into manageable sections.
4. **Embedding Generation:** Converts text chunks into numerical vectors.
5. **Hybrid Retrieval:** Combines FAISS semantic search and BM25 keyword search.
6. **Reranking:** Uses a cross-encoder to improve the ranking of retrieved passages.
7. **Answer Generation:** Sends relevant context to the local Ollama model.
8. **Evaluation:** Evaluates generated responses for quality and relevance.

## Daily Usage

- Add or remove documents in the `documents/` folder.
- Rebuild the vector store when the document collection changes.
- Ask questions about your uploaded documents.
- Generate individual document summaries.
- Review retrieved sources and evaluation information.

## Important Data and Safety Notes

- `documents/`, `faiss.index`, and `chunks.json` contain user data or generated data.
- Back up important documents before rebuilding or deleting the vector store.
- Do not upload confidential documents to a public repository.
- The LLM and retrieval pipeline run locally, but initial model downloads require internet access.
- OCR accuracy depends on image quality, lighting, page orientation, and installed language packs.
- Verify important answers against the original documents.

## Troubleshooting

**Ollama is not recognized**

Install Ollama, reopen PowerShell, and run:

```powershell
ollama list
```

**Model not found**

```powershell
ollama pull llama3.2:3b
```

**Tesseract not found**

Configure the `TESSERACT_CMD` environment variable with the full path to `tesseract.exe`.

**Scanned PDF OCR fails**

Check the Poppler installation and configure `POPPLER_PATH`.

**Camera unavailable**

Allow camera access for localhost in your browser and Windows privacy settings. Use the file uploader if camera access is unavailable.

**FAISS and chunks mismatch**

Stop the application and rebuild the vector store:

```powershell
python build_vector_store.py
```

## Verification

Check Python syntax:

```powershell
python -m compileall -q app.py build_vector_store.py project_diagnostics.py src
```

Run project diagnostics:

```powershell
python project_diagnostics.py
```

Perform an end-to-end test:

1. Upload a small TXT file containing a known fact.
2. Process the document.
3. Ask a question whose answer is present in the document.
4. Ask an unrelated question to test whether the system avoids unsupported answers.
5. Test scanned PDF OCR and camera capture separately.

## Release Status

NOVAQ includes the application source code, retrieval pipeline, document-processing modules, and setup instructions.

Successful end-to-end operation depends on the local Windows environment, installed OCR tools, Ollama service and model, model downloads, browser permissions, and document testing.

The project should not be considered production-verified until these checks have been completed on the target environment.
