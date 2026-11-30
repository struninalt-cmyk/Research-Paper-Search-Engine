"""
semantic_search.py
AI-powered search that matches by MEANING instead of exact words.

How it works:
1. An embedding model turns any text into a list of 384 numbers (a "vector").
   Texts with similar meanings get vectors that point in similar directions,
   so "neural nets" and "deep learning models" end up close together.
2. We embed every chunk once (slow) and save the result to disk.
3. For a search, we embed only the query (fast) and find the chunks whose
   vectors are closest to it, using cosine similarity.
"""

import hashlib
from pathlib import Path

import numpy as np

from pdf_processing import Chunk

# A small, fast, free model that runs on a laptop CPU. Downloaded once (~90 MB)
# the first time you run the program, then cached on your computer.
MODEL_NAME = "all-MiniLM-L6-v2"
CACHE_DIR = Path("cache")


def _fingerprint(chunks: list[Chunk]) -> str:
    """A short ID that changes whenever the set of chunks changes.
    Used to know when the saved embeddings are out of date."""
    h = hashlib.sha256(MODEL_NAME.encode())
    for c in chunks:
        h.update(f"{c.paper}|{c.page}|{c.text}".encode())
    return h.hexdigest()[:16]


class SemanticSearcher:
    def __init__(self, chunks: list[Chunk], model=None):
        self.chunks = chunks
        if model is None:
            # Imported here because it takes a few seconds to load.
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer(MODEL_NAME)
        self.model = model
        self.embeddings = self._load_or_build_embeddings()

    def _embed(self, texts: list[str]) -> np.ndarray:
        # normalize_embeddings=True scales every vector to length 1.
        # Then cosine similarity is just a dot product, which is very fast.
        return self.model.encode(
            texts, normalize_embeddings=True, show_progress_bar=len(texts) > 50
        )

    def _load_or_build_embeddings(self) -> np.ndarray:
        CACHE_DIR.mkdir(exist_ok=True)
        cache_file = CACHE_DIR / f"embeddings_{_fingerprint(self.chunks)}.npy"
        if cache_file.exists():
            print("Loaded saved embeddings.")
            return np.load(cache_file)
        print(f"Embedding {len(self.chunks)} chunks (first run only, may take a minute)...")
        embeddings = self._embed([c.text for c in self.chunks])
        np.save(cache_file, embeddings)
        return embeddings

    def search(self, query: str, top_k: int = 5) -> list[tuple[Chunk, float]]:
        """Return the top_k (chunk, similarity) pairs, best first.
        Similarity is between -1 and 1; higher means closer in meaning."""
        query_vec = self._embed([query])[0]
        # One matrix-vector multiply scores every chunk at once:
        # (num_chunks x 384) @ (384,) -> (num_chunks,)
        # In Java/C++ this would be a loop of dot products. NumPy runs it in optimized C.
        scores = self.embeddings @ query_vec
        best = np.argsort(-scores)[:top_k]   # indices of the highest scores
        return [(self.chunks[i], float(scores[i])) for i in best]
