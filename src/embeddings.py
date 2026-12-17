"""Thin wrapper around Hugging Face sentence-transformers.

Both ingest (documents) and retrieve (queries) go through here, so the two
sides are always embedded the same way: same model, same normalization.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

# BGE models were trained with an instruction prefix on the *query* side only.
# Leaving it off still works, but measurably hurts retrieval.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


@lru_cache(maxsize=4)
def load_model(model_name: str):
    """Load (and cache) a sentence-transformers model. Runs fine on CPU."""
    from sentence_transformers import SentenceTransformer  # heavy import, keep lazy

    return SentenceTransformer(model_name, device="cpu")


def embed_documents(model_name: str, texts: list[str], batch_size: int = 64) -> np.ndarray:
    model = load_model(model_name)
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,  # unit vectors -> inner product == cosine similarity
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    return vectors.astype("float32")


def embed_query(model_name: str, query: str) -> np.ndarray:
    if "bge" in model_name.lower():
        query = BGE_QUERY_PREFIX + query
    model = load_model(model_name)
    vector = model.encode([query], normalize_embeddings=True, convert_to_numpy=True)
    return vector.astype("float32")
