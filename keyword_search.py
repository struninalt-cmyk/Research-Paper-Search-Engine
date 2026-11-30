"""
keyword_search.py
Keyword search using BM25
"""

import re

from rank_bm25 import BM25Okapi

from pdf_processing import Chunk

# Common words that carry no meaning for search. Removing them improves ranking.
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "is",
    "it", "of", "on", "or", "that", "the", "this", "to", "was", "were", "with",
}


def tokenize(text: str) -> list[str]:
    """Lowercase, keep only words/numbers, drop stopwords."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    # List comprehension: builds a new list in one line.
    return [w for w in words if w not in STOPWORDS]


class KeywordSearcher:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        tokenized = [tokenize(c.text) for c in chunks]
        self.bm25 = BM25Okapi(tokenized)

    def search(self, query: str, top_k: int = 5) -> list[tuple[Chunk, float]]:
        """Return the top_k (chunk, score) pairs for the query, best first."""
        scores = self.bm25.get_scores(tokenize(query))
        # Sort chunk indices by score, highest first, and keep the top_k.
        best = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        # Drop zero-score results (chunks that share no words with the query).
        return [(self.chunks[i], float(scores[i])) for i in best if scores[i] > 0]
