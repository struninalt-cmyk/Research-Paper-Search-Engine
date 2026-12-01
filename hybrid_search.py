"""
hybrid_search.py
Combines keyword search (BM25) and semantic search into one ranking.

Reciprocal Rank Fusion (RRF).
    rrf_score(chunk) = 1 / (k + rank_in_keyword_list) + 1 / (k + rank_in_semantic_list)
"""

from keyword_search import KeywordSearcher
from pdf_processing import Chunk
from semantic_search import SemanticSearcher

RRF_K = 60

# How much to trust keyword search vs. semantic search, from 0.0 to 1.0.
# From sweep, 0.3 is found to be most effective value
DEFAULT_KEYWORD_WEIGHT = 0.3


class HybridSearcher:
    def __init__(self, keyword: KeywordSearcher, semantic: SemanticSearcher,
                 keyword_weight: float = DEFAULT_KEYWORD_WEIGHT):
        self.keyword = keyword
        self.semantic = semantic
        self.keyword_weight = keyword_weight

    def search(self, query: str, top_k: int = 5, candidates: int = 50) -> list[tuple[Chunk, float]]:
        # Get a longer list from each searcher, then fuse them.
        keyword_results = self.keyword.search(query, top_k=candidates)
        semantic_results = self.semantic.search(query, top_k=candidates)

        # Key: id(chunk) is a unique ID for each Chunk object in memory.
        fused: dict[int, float] = {}
        chunk_by_id: dict[int, Chunk] = {}

        # Each list gets a weight; the two weights add up to 1.
        weighted_lists = [
            (keyword_results, self.keyword_weight),
            (semantic_results, 1.0 - self.keyword_weight),
        ]
        for results, weight in weighted_lists:
            for rank, (chunk, _score) in enumerate(results, start=1):
                key = id(chunk)
                chunk_by_id[key] = chunk
                # .get(key, 0.0) returns 0.0 if the key isn't there yet,
                fused[key] = fused.get(key, 0.0) + weight / (RRF_K + rank)

        best = sorted(fused, key=fused.get, reverse=True)[:top_k]
        return [(chunk_by_id[key], fused[key]) for key in best]