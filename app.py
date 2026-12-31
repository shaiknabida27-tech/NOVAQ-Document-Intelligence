import streamlit as st
import subprocess
import sys
import json
from datetime import datetime
from pathlib import Path

from src.retriever import (
    retrieve_documents,
    get_available_documents
)

from src.generator import (
    generate_answer,
    rewrite_followup_question,
    summarize_document
)

from src.evaluator import evaluate_response


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DOCUMENTS_DIR = BASE_DIR / "documents"

VECTOR_INDEX = BASE_DIR / "faiss.index"

CHUNKS_FILE = BASE_DIR / "chunks.json"


# ==========================================
# 2. STREAMLIT CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="NOVAQ | Document Intelligence",
    page_icon="🤖",
    layout="wide"
)


# ==========================================
# 3. APPLICATION TITLE
# ==========================================

st.title("NOVAQ — Document Intelligence")

st.write(
    "Your private AI workspace for documents. Upload files, capture pages live, "
    "ask questions, and generate document summaries using AI."
)


# ==========================================
# 4. SESSION STATE
# ==========================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "database_ready" not in st.session_state:
    st.session_state.database_ready = (
        VECTOR_INDEX.exists()
        and CHUNKS_FILE.exists()
    )


# ==========================================
# 5. LOAD ALL DOCUMENT CHUNKS
# ==========================================

def get_all_document_chunks(source_filter):

    if not CHUNKS_FILE.exists():
        return []

    with open(
        CHUNKS_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        data = json.load(file)

    chunks = data.get("chunks", [])
    metadata = data.get("metadata", [])

    documents = []

    for chunk, meta in zip(chunks, metadata):

        if meta.get("source") != source_filter:
            continue

        if isinstance(chunk, str):
            text = chunk

        elif isinstance(chunk, dict):
            text = chunk.get(
                "text",
                chunk.get("content", "")
            )

        else:
            continue

        if not text.strip():
            continue

        documents.append({
            "text": text,
            "source": meta.get("source", source_filter),
            "chunk_id": meta.get("chunk_id", "N/A"),
            "page": meta.get(
                "page",
                meta.get("page_number")
            ),
            "score": None
        })

    return documents


# ==========================================
# 6. SOURCE CITATIONS
# ==========================================

def display_sources(sources):

    if not sources:
        return

    with st.expander(
        f"Source Citations ({len(sources)} chunks)"
    ):

        for i, doc in enumerate(sources, start=1):

            st.markdown(f"**Source {i}**")

            st.write(
                "Document:",
                doc.get("source", "Unknown")
            )

            page = doc.get(
                "page",
                doc.get("page_number")
            )

            if page is not None:
                st.write("Page Number:", page)
            else:
                st.write("Page Number: Not applicable")

            st.write(
                "Chunk ID:",
                doc.get("chunk_id", "N/A")
            )

            score = doc.get("score")

            if score is not None:
                st.write(
                    "Similarity Score:",
                    round(score, 4)
                )
            else:
                st.write(
                    "Retrieval Method: Complete document inclusion"
                )

            st.divider()


# ==========================================
# 7. EVALUATION DISPLAY
# ==========================================

def display_evaluation(evaluation):

    if not evaluation:
        return

    status = evaluation.get("status")

    if status == "evaluated":

        with st.expander("Answer Quality Evaluation"):

            for key, label in [
                ("faithfulness", "Faithfulness"),
                ("answer_relevancy", "Answer Relevancy"),
                ("context_relevance", "Context Relevance")
            ]:

                score = evaluation.get(key, 0)

                st.write(label)

                st.progress(
                    max(0, min(100, score)) / 100
                )

                st.write(f"{score}/100")

            if evaluation.get("hallucination_detected"):
                st.warning("Potential hallucination detected!")
            else:
                st.success(
                    "No hallucination detected by evaluator."
                )

            st.markdown("**Evaluation Explanation:**")

            st.write(
                evaluation.get(
                    "explanation",
                    "No explanation available."
                )
            )

    elif status == "not_evaluated":

        st.info(
            "Evaluation not performed: "
            + evaluation.get(
                "reason",
                "Not available."
            )
        )

    elif status == "error":

        st.warning(
            "Evaluation failed: "
            + evaluation.get(
                "reason",
                "Unknown error"
            )
        )


# ==========================================
# 8. PROCESS DOCUMENT DATABASE
# ==========================================

def process_document_database():

    result = subprocess.run(
        [
            sys.executable,
            str(BASE_DIR / "build_vector_store.py")
        ],
        cwd=str(BASE_DIR),
        capture_output=True,
        text=True
    )

    if result.returncode != 0:

        raise RuntimeError(
            result.stderr or result.stdout
            or "Vector database creation failed."
        )

    return result.stdout


# ==========================================
# 9. SIDEBAR - DOCUMENT MANAGEMENT
# ==========================================

with st.sidebar:

    st.header("Document Management")

    # --------------------------------------
    # DOCUMENT UPLOAD
    # --------------------------------------

    uploaded_files = st.file_uploader(
        "Upload your documents",
        type=["pdf", "txt", "png", "jpg", "jpeg"],
        accept_multiple_files=True
    )

    if st.button(
        "Process Documents",
        width="stretch"
    ):

        if uploaded_files:

            try:

                DOCUMENTS_DIR.mkdir(
                    parents=True,
                    exist_ok=True
                )

                with st.spinner("Saving documents..."):

                    for uploaded_file in uploaded_files:

                        safe_name = Path(uploaded_file.name).name
                        file_path = DOCUMENTS_DIR / safe_name

                        with open(file_path, "wb") as f:
                            f.write(uploaded_file.getbuffer())

                with st.spinner("Processing documents..."):

                    output = process_document_database()

                st.session_state.database_ready = True
                st.session_state.messages = []

                st.success(
                    "Your document database is ready!"
                )

                st.rerun()

            except Exception as e:

                st.error("Document processing failed.")
                st.exception(e)

        else:

            st.warning(
                "Please upload at least one document."
            )

    st.divider()

    # ======================================
    # LIVE CAMERA CAPTURE
    # ======================================

    st.subheader("Capture a Document")

    st.write(
        "Use your device camera to capture a document."
    )

    captured_image = st.camera_input(
        "Take a picture of a document"
    )

    st.caption(
        "If the camera preview does not open, use the photo-upload fallback below. "
        "The browser and Windows privacy settings control camera permission."
    )

    with st.expander("Camera not opening? Check these settings"):
        st.markdown(
            "1. Open this app at **http://localhost:8501** in Chrome or Edge.\n"
            "2. Select the site icon beside the address and set **Camera → Allow**.\n"
            "3. In Windows, open **Settings → Privacy & security → Camera**.\n"
            "4. Enable **Camera access**, **Let apps access your camera**, and "
            "**Let desktop apps access your camera**.\n"
            "5. Close apps that may already be using the camera, then refresh the page."
        )

    fallback_photo = st.file_uploader(
        "Or choose a photo from your computer",
        type=["png", "jpg", "jpeg"],
        key="camera_photo_fallback"
    )

    if fallback_photo is not None and st.button(
        "Process Uploaded Photo", width="stretch"
    ):
        try:
            DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            safe_name = Path(fallback_photo.name).name
            image_name = f"photo_{timestamp}_{safe_name}"
            image_path = DOCUMENTS_DIR / image_name
            image_path.write_bytes(fallback_photo.getbuffer())
            with st.spinner("Extracting text and processing the photo..."):
                process_document_database()
            st.session_state.database_ready = True
            st.session_state.messages = []
            st.success(f"Photo processed successfully: {image_name}")
            st.rerun()
        except Exception as e:
            st.error("Photo processing failed.")
            st.exception(e)

    if captured_image is not None:

        st.image(
            captured_image,
            caption="Captured document preview",
            width="stretch"
        )

        if st.button(
            "Process Captured Photo",
            width="stretch"
        ):

            try:

                DOCUMENTS_DIR.mkdir(
                    parents=True,
                    exist_ok=True
                )

                timestamp = datetime.now().strftime(
                    "%Y%m%d_%H%M%S_%f"
                )

                image_name = (
                    f"camera_capture_{timestamp}.png"
                )

                image_path = DOCUMENTS_DIR / image_name

                with open(image_path, "wb") as image_file:

                    image_file.write(
                        captured_image.getbuffer()
                    )

                with st.spinner(
                    "Extracting text and processing the photo..."
                ):

                    process_document_database()

                st.session_state.database_ready = True
                st.session_state.messages = []

                st.success(
                    f"Camera photo processed successfully: {image_name}"
                )

                st.rerun()

            except Exception as e:

                st.error(
                    "Camera photo processing failed."
                )

                st.exception(e)

    st.divider()

    # ======================================
    # DOCUMENT SELECTION
    # ======================================

    st.subheader("Document Selection")

    available_documents = []

    if (
        st.session_state.database_ready
        and VECTOR_INDEX.exists()
        and CHUNKS_FILE.exists()
    ):

        try:
            available_documents = get_available_documents()

        except Exception as e:

            st.error(
                "Unable to load available documents."
            )

            st.exception(e)

    document_options = (
        ["All Documents"] + available_documents
    )

    selected_document = st.selectbox(
        "Choose a document",
        document_options,
        key="selected_document"
    )

    if selected_document == "All Documents":

        source_filter = None

        st.caption(
            "Searching across all uploaded documents."
        )

    else:

        source_filter = selected_document

        st.caption(
            f"Selected document: {selected_document}"
        )

    st.divider()

    # ======================================
    # DOCUMENT SUMMARIZATION
    # ======================================

    st.subheader("Document Summarization")

    if selected_document == "All Documents":

        st.info(
            "Select an individual document "
            "to generate its complete summary."
        )

    if st.button(
        "Summarize Selected Document",
        width="stretch",
        disabled=(
            selected_document == "All Documents"
            or not st.session_state.database_ready
        )
    ):

        try:

            with st.spinner("Loading document chunks..."):

                all_chunks = get_all_document_chunks(
                    selected_document
                )

            if not all_chunks:

                st.error(
                    "No chunks found for the selected document."
                )

            else:

                st.info(
                    f"Loaded {len(all_chunks)} chunks "
                    f"from {selected_document}."
                )

                with st.spinner(
                    "AI is generating your document summary. "
                    "Please wait..."
                ):

                    summary = summarize_document(all_chunks)

                if summary.startswith(
                    "Sorry, an error occurred"
                ):

                    st.error(summary)

                else:

                    evaluation = {
                        "status": "not_evaluated",
                        "reason": (
                            "Summary evaluation is temporarily "
                            "skipped to avoid an additional "
                            "slow Ollama request."
                        )
                    }

                    st.session_state.messages.append({
                        "role": "user",
                        "content": (
                            f"Summarize {selected_document} "
                            "and give its important points."
                        )
                    })

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": summary,
                        "sources": all_chunks,
                        "evaluation": evaluation
                    })

                    st.success(
                        "Document summary generated successfully!"
                    )

                    st.rerun()

        except Exception as e:

            st.error(
                "Document summarization failed."
            )

            st.exception(e)

    st.divider()

    # ======================================
    # CLEAR CHAT HISTORY
    # ======================================

    if st.button(
        "Clear Chat History",
        width="stretch"
    ):

        st.session_state.messages = []

        st.rerun()

    st.divider()

    st.caption(
        "Supported formats: PDF, TXT, PNG and JPG"
    )


# ==========================================
# 10. DATABASE STATUS
# ==========================================

if (
    st.session_state.database_ready
    and VECTOR_INDEX.exists()
    and CHUNKS_FILE.exists()
):

    st.success(
        "Your document database is ready!"
    )

else:

    st.info(
        "Please upload and process documents first."
    )


# ==========================================
# 11. DISPLAY CHAT HISTORY
# ==========================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant":

            display_sources(
                message.get("sources", [])
            )

            display_evaluation(
                message.get("evaluation")
            )


# ==========================================
# 12. CHAT INPUT
# ==========================================

question = st.chat_input(
    "Ask a question about your documents..."
)


# ==========================================
# 13. CONVERSATION HANDLING
# ==========================================

def handle_conversation(question):
    text = question.lower().strip()

    greetings = [
        "hi", "hello", "hey",
        "good morning", "good afternoon", "good evening"
    ]

    thanks = [
        "thank you", "thanks", "thank u", "thx",
        "thank you so much", "thanks a lot"
    ]

    if text in greetings:
        return "Hello! Welcome to NOVAQ. How can I help you with your documents today?"

    elif text in thanks:
        return "You're welcome! Feel free to ask me anything about your documents."

    elif text in ["how are you", "how are you doing", "how r u"]:
        return "I'm doing well! I'm ready to help you understand your documents."

    elif text in ["sure", "okay", "ok", "got it", "understood", "alright", "fine"]:
        return "Great! Let me know whenever you need help with your documents."

    elif text in ["great", "perfect", "awesome"]:
        return "Glad to hear that! What would you like to explore next?"

    elif text in ["bye", "goodbye", "see you"]:
        return "Goodbye! Thank you for using NOVAQ."

    elif text in ["no problem", "you're welcome", "welcome"]:
        return "How else can I help you with your documents?"

    return None



# ==========================================
# 14. CHAT INPUT
# ==========================================




# ==========================================
# 15. NORMAL QUESTION PROCESSING
# ==========================================

if question:

    # Save previous conversation before adding the new question
    previous_history = list(
        st.session_state.messages
    )

    # Add user message
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):

        st.markdown(question)

    with st.chat_message("assistant"):

        try:

            # ----------------------------------
            # STEP 1: CHECK GENERAL CONVERSATION
            # ----------------------------------

            conversational_answer = handle_conversation(
                question
            )

            if conversational_answer is not None:

                answer = conversational_answer

                evaluation = {
                    "status": "not_evaluated",
                    "reason": "General conversation does not require document evaluation."
                }

                documents = []

            # ----------------------------------
            # STEP 2: CHECK DATABASE
            # ----------------------------------

            elif not st.session_state.database_ready:

                answer = (
                    "Please upload and process your documents "
                    "before asking document-related questions."
                )

                evaluation = {
                    "status": "not_evaluated",
                    "reason": "Document database is not ready."
                }

                documents = []

            # ----------------------------------
            # STEP 3: DOCUMENT QUESTION
            # ----------------------------------

            else:

                with st.spinner(
                    "Understanding your question..."
                ):

                    retrieval_query = rewrite_followup_question(
                        question,
                        previous_history
                    )

                with st.spinner(
                    "Searching documents..."
                ):

                    documents = retrieve_documents(
                        retrieval_query,
                        k=3,
                        source_filter=source_filter
                    )

                # ----------------------------------
                # STEP 4: CHECK RETRIEVAL RESULTS
                # ----------------------------------

                if not documents:

                    answer = (
                        "I could not find relevant information "
                        "in the selected document(s). "
                        "Please try rephrasing your question."
                    )

                    evaluation = {
                        "status": "not_evaluated",
                        "reason": "No relevant documents found."
                    }

                # ----------------------------------
                # STEP 5: GENERATE ANSWER
                # ----------------------------------

                else:

                    with st.spinner(
                        "Generating answer..."
                    ):

                        answer = generate_answer(
                            question,
                            documents,
                            previous_history
                        )

                    # ----------------------------------
                    # STEP 6: EVALUATE ANSWER
                    # ----------------------------------

                    with st.spinner(
                        "Evaluating answer quality..."
                    ):

                        evaluation = evaluate_response(
                            question,
                            answer,
                            documents
                        )

            # ----------------------------------
            # STEP 7: DISPLAY ANSWER
            # ----------------------------------

            st.markdown(answer)

            # Display citations only when documents were retrieved
            if documents:

                display_sources(documents)

            # Display evaluation
            display_evaluation(evaluation)

            # ----------------------------------
            # STEP 8: SAVE ASSISTANT RESPONSE
            # ----------------------------------

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "sources": documents,
                "evaluation": evaluation
            })

        except Exception as e:

            error_message = (
                "Something went wrong while processing "
                "your question."
            )

            st.error(error_message)

            st.exception(e)

            st.session_state.messages.append({
                "role": "assistant",
                "content": error_message,
                "sources": [],
                "evaluation": None
            })