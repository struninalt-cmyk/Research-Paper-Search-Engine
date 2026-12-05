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
    """A short ID that changes whenever these chunks change.
    Used to know when saved embeddings are out of date."""
    h = hashlib.sha256(MODEL_NAME.encode())
    for c in chunks:
        h.update(f"{c.paper}|{c.page}|{c.text}".encode())
    return h.hexdigest()[:16]


def _group_by_paper(chunks: list[Chunk]) -> dict[str, list[int]]:
    """Map each paper name to the positions of its chunks in the list."""
    groups: dict[str, list[int]] = {}
    for i, c in enumerate(chunks):
        # setdefault: get the list for this key, creating an empty one first if needed.
        groups.setdefault(c.paper, []).append(i)
    return groups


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
        """Embed every chunk, reusing saved results.
        Embeddings are cached PER PAPER, so adding one new paper only embeds
        that paper instead of re-embedding the whole collection."""
        CACHE_DIR.mkdir(exist_ok=True)
        if not self.chunks:
            return np.zeros((0, 384), dtype=np.float32)

        rows: list = [None] * len(self.chunks)
        for paper, positions in _group_by_paper(self.chunks).items():
            paper_chunks = [self.chunks[i] for i in positions]
            cache_file = CACHE_DIR / f"{_fingerprint(paper_chunks)}.npy"
            if cache_file.exists():
                vectors = np.load(cache_file)
            else:
                print(f"Embedding {paper} ({len(paper_chunks)} chunks)...")
                vectors = self._embed([c.text for c in paper_chunks])
                np.save(cache_file, vectors)
            for i, vec in zip(positions, vectors):   # zip pairs up two lists element by element
                rows[i] = vec
        return np.vstack(rows)   # stack the rows into one (num_chunks x 384) matrix

    def search(self, query: str, top_k: int = 5) -> list[tuple[Chunk, float]]:
        """Return the top_k (chunk, similarity) pairs, best first.
        Similarity is between -1 and 1; higher means closer in meaning."""
        if len(self.chunks) == 0:
            return []
        query_vec = self._embed([query])[0]
        # One matrix-vector multiply scores every chunk at once:
        # (num_chunks x 384) @ (384,) -> (num_chunks,)
        # In Java/C++ this would be a loop of dot products. NumPy runs it in optimized C.
        scores = self.embeddings @ query_vec
        best = np.argsort(-scores)[:top_k]   # indices of the highest scores
        return [(self.chunks[i], float(scores[i])) for i in best]