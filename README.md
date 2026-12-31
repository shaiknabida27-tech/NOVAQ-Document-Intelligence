# NOVAQ – Document Intelligence

### Your Private AI Workspace for Documents

NOVAQ is a local-first AI-powered document intelligence system built using Retrieval-Augmented Generation (RAG). It allows users to upload documents, extract information, ask questions, and generate summaries using a locally running Large Language Model (LLM).

The system combines semantic search, keyword-based retrieval, Reciprocal Rank Fusion (RRF), and CrossEncoder reranking to retrieve relevant information and generate context-grounded answers.

---

## Project Overview

NOVAQ is designed to make interacting with documents easier through AI-powered information retrieval and natural language question answering.

Instead of manually searching through lengthy documents, users can ask questions in natural language and receive answers based on the available document content.

The application uses local AI components to process documents and generate responses.

## Key Features

- **Document Upload:** Upload documents for AI-powered processing.
- **OCR Support:** Extract text from scanned documents and images using Tesseract OCR.
- **Document Question Answering:** Ask questions and receive answers based on uploaded documents.
- **Document Summarization:** Generate summaries and important points from documents.
- **Hybrid Retrieval:** Combines semantic search and BM25 keyword search.
- **Reciprocal Rank Fusion:** Combines retrieval results to improve candidate ranking.
- **CrossEncoder Reranking:** Reranks retrieved document chunks based on relevance.
- **Source References:** Displays relevant document sources and retrieval information.
- **Answer Evaluation:** Evaluates generated responses against retrieved context.
- **Local LLM Integration:** Uses Ollama to run the language model locally.
- **Interactive Interface:** Built using Streamlit.

---

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive web application |
| FAISS | Vector similarity search |
| Sentence Transformers | Text embeddings |
| BM25 | Keyword-based information retrieval |
| CrossEncoder | Document reranking |
| Ollama | Local LLM execution |
| Llama 3.2 3B | Language model |
| Tesseract OCR | Text extraction from scanned documents |
| OpenCV | Image preprocessing |
| PyPDF | PDF text extraction |
| NumPy | Numerical operations |

---

## Project Architecture

NOVAQ follows a Retrieval-Augmented Generation architecture.

### RAG Workflow

1. **Document Upload:** Users provide documents to the application.
2. **Text Extraction:** Text is extracted from supported document formats.
3. **OCR Processing:** Scanned documents and images are processed using OCR when required.
4. **Text Chunking:** Extracted text is divided into smaller chunks.
5. **Embedding Generation:** Sentence Transformers converts text chunks into numerical vector representations.
6. **Vector Storage:** FAISS stores embeddings for similarity search.
7. **Semantic Retrieval:** Retrieves document chunks based on vector similarity.
8. **Keyword Retrieval:** BM25 identifies relevant chunks using keyword matching.
9. **Rank Fusion:** Reciprocal Rank Fusion combines the retrieval results.
10. **Reranking:** CrossEncoder reranks candidate chunks based on relevance.
11. **Answer Generation:** Ollama generates answers using retrieved document context.
12. **Evaluation:** The evaluator checks the generated response against the retrieved context.

---

## Project Structure

```text
NOVAQ-Document-Intelligence/
│
├── app.py
├── build_vector_store.py
├── project_diagnostics.py
├── requirements.txt
├── README.md
├── PROJECT_STRUCTURE.md
├── START_NOVAQ.bat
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

---

## File Descriptions

### Root Directory

| File | Description |
|---|---|
| `app.py` | Main Streamlit application that manages the user interface and application workflow. |
| `build_vector_store.py` | Processes documents and builds the FAISS vector database. |
| `project_diagnostics.py` | Checks dependencies, external tools, Ollama availability, and vector-store consistency. |
| `requirements.txt` | Lists the Python dependencies required to run the application. |
| `README.md` | Main project documentation and setup guide. |
| `PROJECT_STRUCTURE.md` | Explains the project architecture, folders, and file responsibilities. |
| `START_NOVAQ.bat` | Windows batch script for launching the application. |

### Source Code – `src/`

| File | Description |
|---|---|
| `document_loader.py` | Loads documents and extracts their text content. |
| `embedder.py` | Generates vector embeddings using Sentence Transformers. |
| `evaluator.py` | Evaluates AI-generated answers against retrieved document context. |
| `generator.py` | Generates answers and summaries using the local Ollama model. |
| `ocr_reader.py` | Extracts text from scanned documents and images using OCR. |
| `retriever.py` | Performs hybrid retrieval using semantic search, BM25, rank fusion, and reranking. |
| `text_splitter.py` | Splits extracted document text into smaller chunks. |
| `vector_store.py` | Manages FAISS vector storage and similarity search. |
| `__init__.py` | Initializes the `src` directory as a Python package. |

### Documents Directory

The `documents/` directory contains the source documents used by NOVAQ.

Add your documents to this directory before building the vector store.

**Important:** Do not upload private or confidential documents to a public GitHub repository.

### Generated Files

| File | Description |
|---|---|
| `faiss.index` | Stores vector embeddings for similarity search. |
| `chunks.json` | Stores processed document chunks and associated metadata. |

These files are generated during vector-store creation and are excluded from Git tracking when configured in `.gitignore`.

---

## Installation and Setup

### 1. Prerequisites

Install the following:

- Python 3.11 recommended.
- Git.
- Ollama.
- Tesseract OCR.
- Poppler for PDF-to-image processing.

Python 3.12 may also work, depending on package compatibility.

### 2. Clone the Repository

```powershell
git clone https://github.com/shaiknabida27-tech/NOVAQ-Document-Intelligence.git
```

Navigate into the project directory:

```powershell
cd NOVAQ-Document-Intelligence
```

### 3. Create a Virtual Environment

```powershell
py -3.11 -m venv .venv
```

Activate the environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

Upgrade pip:

```powershell
python -m pip install --upgrade pip
```

Install the required libraries:

```powershell
python -m pip install -r requirements.txt
```

### 5. Set Up Ollama

Install Ollama and download the required language model:

```powershell
ollama pull llama3.2:3b
```

Ensure Ollama is running before starting the application.

### 6. Configure OCR Tools

If Tesseract and Poppler are not available through the system PATH, configure their locations.

Example PowerShell configuration:

```powershell
$env:TESSERACT_CMD = 'C:\Program Files\Tesseract-OCR\tesseract.exe'
$env:POPPLER_PATH = 'C:\path\to\poppler\Library\bin'
```

Replace the Poppler example path with your actual installation directory.

### 7. Add Documents

Place your source documents inside the `documents/` directory.

### 8. Build the Vector Store

Run:

```powershell
python build_vector_store.py
```

This processes the available documents and creates the vector database.

### 9. Start NOVAQ

Run:

```powershell
python -m streamlit run app.py
```

The application will open in your web browser.

---

## Running Project Diagnostics

NOVAQ includes a diagnostic script to check the project environment.

Execute:

```powershell
python project_diagnostics.py
```

The diagnostic script checks:

- Required Python dependencies.
- Ollama installation and available models.
- FAISS vector index availability.
- Document chunk records.
- Vector dimensions.
- Index and metadata consistency.

---

## Privacy and Data Handling

NOVAQ is designed as a local-first document intelligence application.

- Document processing is performed locally.
- The language model runs through Ollama.
- Uploaded documents are used as the source of information for retrieval.
- Users should manage their own document storage and avoid sharing confidential files publicly.

Some initial model and package downloads require an internet connection.

---

## Project Objective

The main objective of NOVAQ is to simplify document understanding through AI-powered retrieval and generation.

By integrating OCR, semantic search, keyword retrieval, reranking, vector databases, and local language models, NOVAQ provides an interactive way to explore and understand document content.

---

## Future Improvements

Potential future enhancements include:

- Support for additional document formats.
- Improved retrieval evaluation.
- More advanced document comparison.
- Enhanced OCR preprocessing.
- Better document management.
- Expanded evaluation and performance monitoring.

---

## Author

**Developed as an AI/ML project.**

**Project:** NOVAQ – Document Intelligence

**Repository:** [NOVAQ-Document-Intelligence](https://github.com/shaiknabida27-tech/NOVAQ-Document-Intelligence)

---

## License

This project is available for educational and development purposes. A formal open-source license can be added to the repository separately.
