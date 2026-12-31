# NOVAQ – Document Intelligence

## 1. Project Overview

NOVAQ – Document Intelligence is a local-first AI-powered document question-answering system built using Retrieval-Augmented Generation (RAG).

It allows users to upload documents, extract text from scanned documents using OCR, ask questions, and generate document summaries.

The application retrieves relevant information from uploaded documents and uses a locally running language model to generate answers.

## 2. Project Structure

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

## 3. Root Files

| File | Description |
|---|---|
| `app.py` | Main Streamlit application. Provides the user interface for document uploading, question answering, and summarization. |
| `build_vector_store.py` | Processes documents, generates embeddings, and builds the FAISS vector database. |
| `project_diagnostics.py` | Checks Python dependencies, external tools, Ollama availability, and vector-store consistency. |
| `requirements.txt` | Contains the Python dependencies required to run NOVAQ. |
| `README.md` | Provides the project overview, installation instructions, and usage guide. |
| `PROJECT_STRUCTURE.md` | Explains the project folders, files, and architecture. |
| `START_NOVAQ.bat` | Windows batch file for launching the application. |

## 4. Source Code – `src/`

The `src` directory contains the core components of the RAG pipeline.

| File | Responsibility |
|---|---|
| `document_loader.py` | Loads and extracts text from supported documents. |
| `embedder.py` | Converts text into numerical vector embeddings using Sentence Transformers. |
| `evaluator.py` | Evaluates generated answers using retrieved document context. |
| `generator.py` | Generates answers and summaries using the local Ollama language model. |
| `ocr_reader.py` | Extracts text from scanned documents and images using Tesseract OCR. |
| `retriever.py` | Retrieves relevant document chunks using semantic and keyword-based search, with reranking. |
| `text_splitter.py` | Divides document text into smaller chunks for efficient retrieval. |
| `vector_store.py` | Creates, stores, and searches document embeddings using FAISS. |
| `__init__.py` | Marks `src` as a Python package. |

## 5. Documents Directory

The `documents/` directory is the location for source documents used by the application.

Place your documents in this directory before building the vector store.

Supported document formats depend on the document-loading implementation.

Do not upload private or confidential documents to the public GitHub repository.

## 6. Generated Vector Store Files

The application uses the following generated files:

| File | Purpose |
|---|---|
| `faiss.index` | Stores vector embeddings in a FAISS index for similarity search. |
| `chunks.json` | Stores document chunks and their associated metadata. |

These files are generated during the vector-store building process and may be excluded from GitHub using `.gitignore`.

## 7. RAG Workflow

NOVAQ follows this Retrieval-Augmented Generation workflow:

1. **Document Upload:** The user uploads a document.
2. **Text Extraction:** Text is extracted from the document. OCR is used when required.
3. **Text Chunking:** Extracted text is divided into smaller chunks.
4. **Embedding Generation:** Sentence Transformers converts the chunks into numerical vectors.
5. **Vector Storage:** FAISS stores the embeddings for efficient similarity search.
6. **Hybrid Retrieval:** Semantic search and BM25 keyword search retrieve relevant chunks.
7. **Rank Fusion:** Reciprocal Rank Fusion combines the retrieval results.
8. **Reranking:** A CrossEncoder reranks candidate chunks based on relevance.
9. **Answer Generation:** Ollama generates an answer using the retrieved context.
10. **Evaluation:** The application evaluates the generated response against the retrieved context.

## 8. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Streamlit | Web application interface |
| FAISS | Vector similarity search |
| Sentence Transformers | Text embedding generation |
| BM25 | Keyword-based retrieval |
| CrossEncoder | Retrieval reranking |
| Ollama | Local language model execution |
| Tesseract OCR | Text extraction from images and scanned documents |
| OpenCV | Image preprocessing |
| PyPDF | PDF text extraction |

## 9. Rebuilding the Vector Store

Whenever you add or modify source documents, rebuild the vector store.

Run:

```powershell
python build_vector_store.py
```

This processes the available documents and updates the vector database.

## 10. Running the Application

After installing the dependencies and preparing the local model, start NOVAQ using:

```powershell
python -m streamlit run app.py
```

The application will open in your browser.

## 11. Running Project Diagnostics

To check whether the required dependencies and project components are available, execute:

```powershell
python project_diagnostics.py
```

## 12. Project Objective

The objective of NOVAQ is to make document interaction easier by combining document processing, OCR, hybrid information retrieval, reranking, and local language model generation.

The system aims to provide relevant, context-grounded answers while keeping document processing and language model execution local.
