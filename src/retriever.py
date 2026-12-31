import faiss
import json
import re
import numpy as np
from pathlib import Path

from difflib import SequenceMatcher
from functools import lru_cache
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from src.embedder import generate_embeddings


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
INDEX_PATH = BASE_DIR / "faiss.index"
CHUNKS_PATH = BASE_DIR / "chunks.json"

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

RRF_K = 60

CANDIDATE_MULTIPLIER = 5

DEFAULT_CANDIDATE_COUNT = 20

RERANKER_SCORE_THRESHOLD = -3.0

# Initial duplicate threshold.
# We will validate this using the benchmark.
DUPLICATE_SIMILARITY_THRESHOLD = 0.985

MIN_DUPLICATE_TEXT_LENGTH = 80


# ==========================================
# LOAD RERANKING MODEL LAZILY
# ==========================================

@lru_cache(maxsize=1)
def load_reranker():

    print("Loading cross-encoder reranking model...")

    model = CrossEncoder(
        RERANKER_MODEL,
        device="cpu"
    )

    print("Reranking model loaded successfully.")

    return model


# ==========================================
# TEXT TOKENIZATION FOR BM25
# ==========================================

def tokenize_text(text):

    return re.findall(
        r"\b\w+\b",
        str(text).lower()
    )


# ==========================================
# NORMALIZE TEXT FOR DUPLICATE CHECKING
# ==========================================

def normalize_duplicate_text(text):

    text = str(text).lower()

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    text = re.sub(
        r"[^\w\s]",
        "",
        text
    )

    return text.strip()


# ==========================================
# CHECK WHETHER TWO CHUNKS ARE DUPLICATES
# ==========================================

def are_near_duplicates(text1, text2):

    normalized1 = normalize_duplicate_text(text1)
    normalized2 = normalize_duplicate_text(text2)

    if normalized1 == normalized2:
        return True

    if (
        len(normalized1) < MIN_DUPLICATE_TEXT_LENGTH
        or len(normalized2) < MIN_DUPLICATE_TEXT_LENGTH
    ):
        return False

    similarity = SequenceMatcher(
        None,
        normalized1,
        normalized2,
        autojunk=False
    ).ratio()

    return (
        similarity >= DUPLICATE_SIMILARITY_THRESHOLD
    )


# ==========================================
# LOAD VECTOR STORE
# ==========================================

def load_vector_store():

    index = faiss.read_index(str(INDEX_PATH))

    with open(
        CHUNKS_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        data = json.load(file)

    chunks = data["chunks"]
    metadata = data["metadata"]

    if index.ntotal != len(chunks):

        raise ValueError(
            "FAISS index and chunks.json are inconsistent!"
        )

    if len(chunks) != len(metadata):

        raise ValueError(
            "Chunk and metadata count mismatch!"
        )

    return index, data


# ==========================================
# GET AVAILABLE DOCUMENTS
# ==========================================

def get_available_documents():

    _, data = load_vector_store()

    documents = sorted({

        meta.get("source")

        for meta in data["metadata"]

        if meta.get("source")

    })

    return documents


# ==========================================
# IDENTIFY DOCUMENT OVERVIEW QUESTIONS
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
# GET CHUNK TEXT
# ==========================================

def get_chunk_text(chunk):

    if isinstance(chunk, dict):

        return chunk.get(
            "content",
            chunk.get("text", "")
        )

    return str(chunk)


# ==========================================
# RECIPROCAL RANK FUSION
# ==========================================

def reciprocal_rank_fusion(
    semantic_results,
    bm25_results,
    rrf_k=RRF_K
):

    fused_scores = {}

    # Semantic ranking

    for rank, idx in enumerate(
        semantic_results,
        start=1
    ):

        fused_scores[idx] = (
            fused_scores.get(idx, 0)
            + 1 / (rrf_k + rank)
        )

    # BM25 ranking

    for rank, idx in enumerate(
        bm25_results,
        start=1
    ):

        fused_scores[idx] = (
            fused_scores.get(idx, 0)
            + 1 / (rrf_k + rank)
        )

    ranked_results = sorted(
        fused_scores.items(),
        key=lambda item: item[1],
        reverse=True
    )

    return ranked_results


# ==========================================
# DUPLICATE-AWARE RESULT FILTERING
# ==========================================

def suppress_duplicate_results(
    candidate_indices,
    chunks,
    metadata
):

    selected_indices = []

    selected_texts = []

    duplicate_sources = {}

    for idx in candidate_indices:

        current_text = get_chunk_text(
            chunks[idx]
        )

        current_source = metadata[idx].get(
            "source"
        )

        duplicate_found = False

        for selected_position, selected_idx in enumerate(
            selected_indices
        ):

            selected_source = metadata[selected_idx].get(
                "source"
            )

            # Preserve separate chunks from the same document.
            if current_source == selected_source:
                continue

            selected_text = selected_texts[
                selected_position
            ]

            if are_near_duplicates(
                current_text,
                selected_text
            ):

                duplicate_found = True

                duplicate_sources.setdefault(
                    selected_idx,
                    []
                ).append({

                    "source": current_source,

                    "page": metadata[idx].get("page"),

                    "chunk_id": metadata[idx].get(
                        "chunk_id",
                        idx
                    )

                })

                break

        if not duplicate_found:

            selected_indices.append(idx)

            selected_texts.append(current_text)

    return selected_indices, duplicate_sources


# ==========================================
# HYBRID SEARCH + RERANKING
# ==========================================

def retrieve_documents(
    question,
    k=5,
    threshold=0.35,
    source_filter=None,
    enable_reranking=True
):

    if not question or not question.strip():
        return []

    if k <= 0:
        return []

    index, data = load_vector_store()

    chunks = data["chunks"]
    metadata = data["metadata"]

    if index.ntotal == 0:
        return []

    # ======================================
    # DOCUMENT FILTERING
    # ======================================

    allowed_indices = [

        idx

        for idx, meta in enumerate(metadata)

        if (
            not source_filter
            or meta.get("source") == source_filter
        )

    ]

    if not allowed_indices:
        return []

    allowed_index_set = set(allowed_indices)

    # ======================================
    # DOCUMENT OVERVIEW MODE
    # ======================================

    if is_document_overview_question(question):

        # An overview is a corpus-coverage task, not a top-k similarity
        # task. Include every chunk in the selected scope so small documents
        # and less semantically similar sections are not silently omitted.
        def _stable_chunk_order(idx):
            meta = metadata[idx]
            chunk_id = meta.get("chunk_id", idx)
            try:
                chunk_order = int(chunk_id)
            except (TypeError, ValueError):
                chunk_order = idx
            return (str(meta.get("source", "" )).casefold(), chunk_order, idx)

        selected_indices = sorted(allowed_indices, key=_stable_chunk_order)

        results = []

        for idx in selected_indices:

            meta = metadata[idx]

            chunk_text = get_chunk_text(
                chunks[idx]
            )

            results.append({

                "text": chunk_text,

                "content": chunk_text,

                "source": meta.get("source"),

                "page": meta.get("page"),

                "chunk_id": meta.get("chunk_id", idx),

                "score": 0.0,

                "semantic_score": 0.0,

                "bm25_score": 0.0,

                "rrf_score": 0.0,

                "rerank_score": None,

                "duplicate_sources": [],

                "retrieval_method": "Complete document inclusion"

            })

        return results

    # ======================================
    # STEP 1: SEMANTIC SEARCH USING FAISS
    # ======================================

    query_embedding = np.asarray(
        generate_embeddings([question]),
        dtype=np.float32
    )

    if query_embedding.ndim != 2:

        raise ValueError(
            "Invalid query embedding dimensions!"
        )

    if query_embedding.shape[1] != index.d:

        raise ValueError(
            "Query embedding dimension does not match FAISS index!"
        )

    if not np.isfinite(query_embedding).all():

        raise ValueError(
            "Invalid query embedding values!"
        )

    candidate_count = min(
        len(allowed_indices),
        max(
            DEFAULT_CANDIDATE_COUNT,
            k * CANDIDATE_MULTIPLIER
        )
    )

    semantic_scores, semantic_indices = index.search(
        query_embedding,
        index.ntotal
    )

    semantic_ranked = []

    semantic_score_lookup = {}

    for score, idx in zip(
        semantic_scores[0],
        semantic_indices[0]
    ):

        if idx == -1:
            continue

        idx = int(idx)

        score = float(score)

        if idx not in allowed_index_set:
            continue

        semantic_score_lookup[idx] = score

        if score >= threshold:

            semantic_ranked.append(idx)

        if len(semantic_ranked) >= candidate_count:
            break

    # ======================================
    # STEP 2: BM25 KEYWORD SEARCH
    # ======================================

    corpus = [

        tokenize_text(
            get_chunk_text(chunks[idx])
        )

        for idx in allowed_indices

    ]

    query_tokens = tokenize_text(question)

    if not query_tokens or not any(corpus):

        bm25_ranked = []

        bm25_score_lookup = {}

    else:

        bm25 = BM25Okapi(corpus)

        bm25_scores = bm25.get_scores(
            query_tokens
        )

        ranked_positions = np.argsort(
            bm25_scores
        )[::-1]

        bm25_ranked = []

        bm25_score_lookup = {}

        for position in ranked_positions:

            idx = allowed_indices[int(position)]

            score = float(
                bm25_scores[position]
            )

            if score <= 0:
                continue

            bm25_ranked.append(idx)

            bm25_score_lookup[idx] = score

            if len(bm25_ranked) >= candidate_count:
                break

    # ======================================
    # STEP 3: RECIPROCAL RANK FUSION
    # ======================================

    fused_results = reciprocal_rank_fusion(
        semantic_ranked,
        bm25_ranked
    )

    if not fused_results:
        return []

    candidate_indices = [
        idx
        for idx, score in fused_results
    ]

    rrf_score_lookup = dict(
        fused_results
    )

    # ======================================
    # STEP 4: CROSS-ENCODER RERANKING
    # ======================================

    rerank_score_lookup = {}

    if enable_reranking:

        try:

            reranker = load_reranker()

            pairs = [

                (
                    question,
                    get_chunk_text(chunks[idx])
                )

                for idx in candidate_indices

            ]

            rerank_scores = reranker.predict(
                pairs,
                show_progress_bar=False
            )

            reranked = sorted(

                zip(
                    candidate_indices,
                    rerank_scores
                ),

                key=lambda item: float(item[1]),

                reverse=True

            )

            candidate_indices = [
                idx
                for idx, score in reranked
            ]

            rerank_score_lookup = {
                idx: float(score)
                for idx, score in reranked
            }

        except Exception as error:

            print(
                "WARNING: Reranking unavailable. "
                f"Using hybrid ranking instead. Error: {error}"
            )

    # ======================================
    # STEP 4.5: RERANKER RELEVANCE FILTER
    # ======================================

    if enable_reranking and rerank_score_lookup:

        candidate_indices = [

            idx

            for idx in candidate_indices

            if rerank_score_lookup.get(
                idx,
                float("-inf")
            ) >= RERANKER_SCORE_THRESHOLD

        ]

    # ======================================
    # STEP 4.6: DUPLICATE SUPPRESSION
    # ======================================

    duplicate_sources = {}

    # Do not suppress duplicates when a specific
    # document has been selected by the user.

    if not source_filter:

        candidate_indices, duplicate_sources = (
            suppress_duplicate_results(
                candidate_indices,
                chunks,
                metadata
            )
        )

    # ======================================
    # STEP 5: BUILD FINAL RESULTS
    # ======================================

    results = []

    for idx in candidate_indices[:k]:

        meta = metadata[idx]

        chunk_text = get_chunk_text(
            chunks[idx]
        )

        results.append({

            "text": chunk_text,

            "content": chunk_text,

            "source": meta.get("source"),

            "page": meta.get("page"),

            "chunk_id": meta.get("chunk_id", idx),

            "score": semantic_score_lookup.get(
                idx,
                0.0
            ),

            "semantic_score": semantic_score_lookup.get(
                idx,
                0.0
            ),

            "bm25_score": bm25_score_lookup.get(
                idx,
                0.0
            ),

            "rrf_score": rrf_score_lookup.get(
                idx,
                0.0
            ),

            "rerank_score": rerank_score_lookup.get(
                idx
            ),

            "duplicate_sources": duplicate_sources.get(
                idx,
                []
            ),

            "retrieval_method": (
                "Hybrid Search + Reranking"
                if enable_reranking and rerank_score_lookup
                else "Hybrid Search"
            )

        })

    return results
