import ollama
import re


MODEL_NAME = "llama3.2:3b"


# ==========================================
# 1. FORMAT CHAT HISTORY
# ==========================================

def get_chat_history(chat_history):

    """Format recent conversation history."""

    if not chat_history:
        return "No previous conversation."

    recent_messages = chat_history[-6:]

    history = []

    for message in recent_messages:

        role = message.get("role", "unknown")
        content = message.get("content", "")

        history.append(f"{role}: {content}")

    return "\n".join(history)


# ==========================================
# 2. IDENTIFY DOCUMENT OVERVIEW QUESTIONS
# ==========================================

def is_document_overview_question(question):

    question = question.lower().strip()

    overview_phrases = [

        "what is written in this document",
        "what is written in the document",
        "what does this document contain",
        "what does the document contain",
        "what is in this document",
        "what is in the document",
        "summarize this document",
        "summarize the document",
        "summary of this document",
        "summary of the document",
        "give me a summary",
        "give an overview",
        "overview of this document",
        "overview of the document",
        "explain this document",
        "explain the document",
        "describe this document",
        "describe the document",
        "tell me about this document",
        "tell me what this document contains",
        "overview of all documents",
        "overview of all uploaded documents",
        "summarize all documents",
        "summarize all uploaded documents",
        "summary of all documents",
        "summary of all uploaded documents",
        "what is written in all documents",
        "what do these documents contain",
        "give me an overview of all documents",
        "give me an overview of all uploaded documents"

    ]

    return any(
        phrase in question
        for phrase in overview_phrases
    )


# ==========================================
# 3. REWRITE FOLLOW-UP QUESTIONS
# ==========================================

def rewrite_followup_question(question, chat_history=None):

    """
    Convert follow-up questions into standalone questions.
    """

    if not chat_history:
        return question

    # Avoid an extra local-LLM call for ordinary standalone questions.
    # Rewrite only when the wording strongly suggests a conversational
    # reference that needs prior-turn resolution.
    follow_up_markers = {
        "it", "its", "they", "them", "their", "this", "that",
        "these", "those", "he", "she", "his", "her", "there",
        "above", "previous", "earlier", "same"
    }
    question_words = set(re.findall(r"\b[a-zA-Z]+\b", question.lower()))
    follow_up_phrases = (
        "what about", "and what", "also explain", "tell me more",
        "continue", "why is that", "how about"
    )
    looks_like_follow_up = (
        bool(question_words.intersection(follow_up_markers))
        or any(phrase in question.lower() for phrase in follow_up_phrases)
    )
    if not looks_like_follow_up:
        return question

    history = get_chat_history(chat_history)

    prompt = f"""
You are a question-rewriting assistant.

Previous conversation:
{history}

Current question:
{question}

Rewrite the current question as a complete, standalone question.

Rules:

1. Resolve words like it, they, this, and that.
2. Do not answer the question.
3. Do not add information that was not discussed.
4. If the question is already clear, keep it unchanged.
5. Return only the rewritten question.

Rewritten question:
"""

    try:

        response = ollama.generate(
            model=MODEL_NAME,
            prompt=prompt,
            options={
                "temperature": 0,
                "num_predict": 100
            }
        )

        rewritten_question = response["response"].strip()

        return rewritten_question if rewritten_question else question

    except Exception as e:

        print("Question rewriting error:", e)

        return question


# ==========================================
# 4. GET DOCUMENT TEXT
# ==========================================

def get_document_text(document):

    return document.get(
        "text",
        document.get("content", "")
    )


# ==========================================
# 5. GET SOURCE CITATIONS
# ==========================================

def get_document_citations(documents):

    """
    Build citations using actual retrieved metadata.
    """

    citations = []
    seen = set()

    for document in documents:

        source = document.get(
            "source",
            document.get("filename", "Unknown source")
        )

        chunk_id = document.get(
            "chunk_id",
            document.get("id", None)
        )

        page = document.get(
            "page",
            document.get(
                "page_number",
                document.get("page_num", None)
            )
        )

        if not source:
            source = "Unknown source"

        citation_parts = [str(source)]

        if page is not None:
            citation_parts.append(f"Page {page}")

        if chunk_id is not None:
            citation_parts.append(f"Chunk ID: {chunk_id}")

        citation = " | ".join(citation_parts)

        if citation not in seen:

            citations.append(citation)
            seen.add(citation)

    return citations


# ==========================================
# 6. CHECK WHETHER ANSWER IS AN ABSTENTION
# ==========================================

def is_abstention(answer):

    if not answer:
        return True

    normalized_answer = answer.lower().strip()

    abstention_phrases = [

        "i could not find this information",
        "i could not find the information",
        "i couldn't find this information",
        "i couldn't find the information",
        "i could not find relevant information",
        "the information is not available",
        "the documents do not contain",
        "not mentioned in the documents",
        "not specified in the documents",
        "the uploaded documents do not mention",
        "there is no information about"

    ]

    return any(
        phrase in normalized_answer
        for phrase in abstention_phrases
    )


# ==========================================
# 7. TOKENIZE TEXT FOR CITATION RELEVANCE
# ==========================================

def tokenize_for_citation(text):

    """
    Extract meaningful terms for preliminary
    citation relevance filtering.
    """

    stopwords = {

        "the", "is", "are", "was", "were",
        "a", "an", "and", "or", "of", "in",
        "on", "at", "to", "for", "with",
        "by", "from", "as", "this", "that",
        "these", "those", "has", "have",
        "had", "does", "do", "did",
        "according", "retrieved", "document",
        "context", "information", "company",
        "answer", "based", "following",
        "founded", "headquartered"

    }

    words = re.findall(
        r"\b[a-zA-Z0-9]+\b",
        text.lower()
    )

    return {
        word
        for word in words
        if word not in stopwords and len(word) > 1
    }


# ==========================================
# 8. FILTER RELEVANT CITATIONS
# ==========================================

def get_relevant_documents(
    answer,
    documents,
    question=None
):

    """
    Select retrieved chunks that contain
    answer-specific terms.

    This is a lexical relevance filter,
    not a semantic entailment validator.
    """

    answer_terms = tokenize_for_citation(answer)

    question_terms = tokenize_for_citation(
        question or ""
    )

    # Remove terms already present in the question.
    evidence_terms = answer_terms - question_terms

    if not evidence_terms:
        return []

    relevant_documents = []

    for document in documents:

        text = get_document_text(document)

        if not text:
            continue

        document_terms = tokenize_for_citation(text)

        matching_terms = evidence_terms.intersection(
            document_terms
        )

        if matching_terms:
            relevant_documents.append(document)

    return relevant_documents


# ==========================================
# 9. APPEND CITATIONS TO ANSWER
# ==========================================

def append_citations(
    answer,
    documents,
    question=None
):

    """
    Attach relevant source citations programmatically.

    Abstentions receive no citations.
    """

    if not answer or not answer.strip():
        return answer

    # Do not attach citations to missing-information answers.
    if is_abstention(answer):
        return answer

    # Avoid duplicate citation sections.
    if "\nSources:" in answer:
        return answer

    relevant_documents = get_relevant_documents(
        answer,
        documents,
        question
    )

    if not relevant_documents:
        return answer

    citations = get_document_citations(
        relevant_documents
    )

    if not citations:
        return answer

    source_section = "\n\nSources:\n"

    for citation in citations:

        source_section += f"- {citation}\n"

    return answer.rstrip() + source_section.rstrip()


# ==========================================
# 10. PREPARE RETRIEVED CONTEXT
# ==========================================

def prepare_context(retrieved_documents):

    context_parts = []

    for document in retrieved_documents:

        text = get_document_text(document)

        if not text or not text.strip():
            continue

        source = document.get(
            "source",
            document.get("filename", "Unknown")
        )

        chunk_id = document.get(
            "chunk_id",
            "Unknown"
        )

        page = document.get(
            "page",
            document.get(
                "page_number",
                document.get("page_num", None)
            )
        )

        metadata = f"""
DOCUMENT: {source}
CHUNK ID: {chunk_id}
"""

        if page is not None:
            metadata += f"PAGE: {page}\n"

        context_parts.append(
            f"""
{metadata}
CONTENT:
{text}
"""
        )

    return "\n\n".join(context_parts)


# ==========================================
# 11. NORMAL QUESTION ANSWERING
# ==========================================

def generate_answer(
    question,
    retrieved_documents,
    chat_history=None
):

    """
    Generate grounded answers using retrieved documents.
    """

    if not retrieved_documents:

        return (
            "I could not find relevant information "
            "in the uploaded documents."
        )

    context = prepare_context(
        retrieved_documents
    )

    if not context.strip():

        return (
            "The retrieved documents do not contain "
            "readable text."
        )

    history = get_chat_history(chat_history)

    overview_mode = is_document_overview_question(
        question
    )

    # ======================================
    # DOCUMENT OVERVIEW MODE
    # ======================================

    if overview_mode:
        # Overview must cover the entire selected corpus. Use the existing
        # hierarchical summarizer rather than sending a potentially huge
        # all-document context into one 8k-context generation request.
        return summarize_document(retrieved_documents)

        prompt = f"""
You are MY AI, a precise document reading assistant.

The user wants an overview of the supplied document content.

PREVIOUS CONVERSATION:
{history}

DOCUMENT CONTENT:
{context}

USER QUESTION:
{question}

STRICT INSTRUCTIONS:

1. Read all supplied document chunks.
2. Explain what the document discusses.
3. Include important sections and topics.
4. Preserve important names, dates and numbers.
5. Include products, policies and future plans if present.
6. Organize information using headings and bullet points.
7. Combine related information without repetition.
8. Do not introduce outside knowledge.
9. Never invent information.
10. Explicitly mention unclear or unreadable information.
11. Do not claim that missing information is present.
12. Do not generate source filenames or chunk IDs yourself.
13. Conversation history is only for understanding context.

OUTPUT FORMAT:

# Document Overview

Briefly explain the document.

# Main Information

Explain the important sections and topics.

# Key Takeaways

List the important points.

Provide an accurate overview based only on the supplied content.

ANSWER:
"""

    # ======================================
    # NORMAL QUESTION MODE
    # ======================================

    else:

        prompt = f"""
You are MY AI, a precise document-based
question-answering assistant.

Answer the user's question using ONLY
the retrieved document context.

PREVIOUS CONVERSATION:
{history}

RETRIEVED DOCUMENT CONTEXT:
{context}

CURRENT QUESTION:
{question}

STRICT RULES:

1. Use only information explicitly supported
   by the retrieved document context.

2. Never invent facts, names, numbers,
   dates or explanations.

3. Every factual statement must be supported
   by the supplied document content.

4. Do not confuse different roles.
   A founder is not necessarily the CEO.

5. If the requested information is not present,
   clearly say:

   "I could not find this information
   in the uploaded documents."

6. Do not use outside knowledge to fill gaps.

7. Preserve the original meaning of the text.

8. For list questions, include all relevant
   available items.

9. Preserve numbered lists and their order.

10. Pay attention to OCR-extracted text.

11. If text is unclear, do not guess.

12. Answer directly without unnecessary
    introductory statements.

13. Do not generate source filenames,
    page numbers or chunk IDs yourself.
    Python will attach source citations.

14. Conversation history is only for
    understanding follow-up questions.
    It is not evidence for factual answers.

Before answering, verify that the answer
is supported by the retrieved context.

ANSWER:
"""

    # ======================================
    # GENERATE ANSWER USING OLLAMA
    # ======================================

    try:

        response = ollama.generate(
            model=MODEL_NAME,
            prompt=prompt,
            options={
                "temperature": 0,
                "num_predict": 700,
                "num_ctx": 8192
            }
        )

        answer = response["response"].strip()

        if not answer:

            return (
                "I could not generate an answer "
                "from the uploaded documents."
            )

        return append_citations(
            answer,
            retrieved_documents,
            question
        )

    except Exception as e:

        print("Answer generation error:", e)

        return (
            "Sorry, I encountered an error "
            "while generating the answer."
        )


# ==========================================
# 12. COMPLETE DOCUMENT SUMMARIZATION
# ==========================================

def summarize_document(document_chunks):

    """
    Generate document-grounded summaries.

    Small and medium documents use one-pass
    summarization.

    Large documents use hierarchical summarization.
    """

    if not document_chunks:

        return (
            "No document content is available "
            "for summarization."
        )

    valid_chunks = []

    for document in document_chunks:

        text = get_document_text(document)

        if not text or not text.strip():
            continue

        chunk_id = document.get(
            "chunk_id",
            "Unknown"
        )

        source = document.get(
            "source",
            document.get("filename", "Unknown")
        )

        page = document.get(
            "page",
            document.get(
                "page_number",
                document.get("page_num", None)
            )
        )

        metadata = (
            f"[Source: {source}] "
            f"[Chunk: {chunk_id}]"
        )

        if page is not None:
            metadata += f" [Page: {page}]"

        valid_chunks.append(
            f"{metadata}\n{text.strip()}"
        )

    if not valid_chunks:

        return (
            "The selected document contains "
            "no readable text."
        )

    combined_text = "\n\n".join(valid_chunks)

    # ======================================
    # SUMMARY GENERATION FUNCTION
    # ======================================

    def generate_summary(context, final=False):

        output_limit = 750 if final else 500

        prompt = f"""
You are MY AI, a precise document summarization assistant.

Summarize ONLY the supplied document content.

STRICT RULES:

1. Use only information explicitly present.
2. Never add outside knowledge.
3. Never invent definitions or examples.
4. Preserve technical terms and factual details.
5. Avoid repeating the same information.
6. Cover all major topics proportionately.
7. Do not claim unsupported conclusions.
8. Do not invent source references.
9. If information is missing, do not guess.

DOCUMENT CONTENT:
{context}

OUTPUT FORMAT:

# Document Summary

Give a concise overview.

# Main Topics

List the major topics covered.

# Important Points

Explain the important information.

# Important Definitions

Include only definitions supported by the document.

# Key Takeaways

List the main conclusions.

Accuracy is more important than adding extra information.

SUMMARY:
"""

        response = ollama.generate(
            model=MODEL_NAME,
            prompt=prompt,
            options={
                "temperature": 0,
                "num_predict": output_limit,
                "num_ctx": 8192
            }
        )

        return response["response"].strip()

    try:

        # ==================================
        # SMALL AND MEDIUM DOCUMENTS
        # ==================================

        if len(combined_text) <= 9000:

            summary = generate_summary(
                combined_text,
                final=True
            )

            if not summary:
                return "Unable to generate a document summary."

            return append_citations(
                summary,
                document_chunks
            )

        # ==================================
        # LARGE DOCUMENTS
        # ==================================

        # Group by approximate character budget to keep prompts bounded.
        # This is more predictable than a fixed number of chunks because
        # chunk lengths can vary substantially across PDFs and OCR pages.
        batches = []
        current_batch = []
        current_chars = 0
        batch_char_limit = 9000

        for chunk_text in valid_chunks:
            extra = len(chunk_text) + 2
            if current_batch and current_chars + extra > batch_char_limit:
                batches.append(current_batch)
                current_batch = []
                current_chars = 0
            current_batch.append(chunk_text)
            current_chars += extra

        if current_batch:
            batches.append(current_batch)

        partial_summaries = []

        for batch in batches:
            batch_context = "\n\n".join(batch)
            partial = generate_summary(batch_context)
            if partial:
                partial_summaries.append(partial)

        if not partial_summaries:

            return "Unable to generate a document summary."

        if len(partial_summaries) == 1:

            final_summary = partial_summaries[0]

        else:

            final_context = "\n\n".join(
                partial_summaries
            )

            final_summary = generate_summary(
                final_context,
                final=True
            )

        if not final_summary:

            return "Unable to generate a document summary."

        return append_citations(
            final_summary,
            document_chunks
        )

    except Exception as e:

        print("Document summarization error:", e)

        return (
            "Sorry, an error occurred while summarizing "
            "the selected document: " + str(e)
        )
