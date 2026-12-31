from functools import lru_cache
from sentence_transformers import SentenceTransformer

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

@lru_cache(maxsize=1)
def get_embedding_model():
    return SentenceTransformer(EMBEDDING_MODEL)

def generate_embeddings(chunks):
    texts = []
    for chunk in chunks:
        if isinstance(chunk, dict):
            text = chunk.get("content") or chunk.get("text") or ""
        elif isinstance(chunk, str):
            text = chunk
        else:
            raise TypeError("Input must contain strings or dictionaries.")
        texts.append(str(text))
    if not texts:
        return __import__("numpy").empty((0, 384), dtype="float32")
    embeddings = get_embedding_model().encode(
        texts, convert_to_numpy=True, normalize_embeddings=True,
        show_progress_bar=(len(texts) > 32)
    )
    return embeddings.astype("float32", copy=False)
