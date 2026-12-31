import faiss
import numpy as np


def create_vector_store(embeddings):

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    embeddings = np.array(embeddings, dtype="float32")

    index.add(embeddings)

    return index


def search_vectors(index, query_embedding, chunks, k=2):

    query_embedding = np.array(
        [query_embedding],
        dtype="float32"
    )

    k = min(k, index.ntotal)

    scores, indices = index.search(query_embedding, k)

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx == -1:
            continue

        result = {
            "content": chunks[idx]["content"],
            "source": chunks[idx]["source"],
            "page": chunks[idx]["page"],
            "similarity_score": float(score)
        }

        results.append(result)

    return results
