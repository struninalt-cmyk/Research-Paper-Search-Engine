"""
hybrid_search.py
Combines keyword search (BM25) and semantic search into one ranking.

Why combine them?
- Keyword search is great at exact terms: names, acronyms, "ResNet-50", "BLEU".
- Semantic search is great at meaning: "how to make training faster" can find
  a passage about "reducing computational cost".
Each one misses things the other catches, so together they usually beat either alone.
(On Day 3 you'll measure whether that's actually true for your papers.)

How we combine them: Reciprocal Rank Fusion (RRF).
The two searches produce scores on completely different scales (BM25 might
give 12.4, cosine similarity gives 0.63), so we can't just add the scores.
RRF ignores the raw scores and only uses each chunk's RANK in each list:

    rrf_score(chunk) = 1 / (k + rank_in_keyword_list) + 1 / (k + rank_in_semantic_list)

A chunk ranked near the top of both lists wins. k = 60 is the standard value
from the original paper (Cormack et al., 2009); it keeps one list's #1 result
from completely dominating.
"""

from keyword_search import KeywordSearcher
from pdf_processing import Chunk
from semantic_search import SemanticSearcher

RRF_K = 60


class HybridSearcher:
    def __init__(self, keyword: KeywordSearcher, semantic: SemanticSearcher):
        self.keyword = keyword
        self.semantic = semantic

    def search(self, query: str, top_k: int = 5, candidates: int = 50) -> list[tuple[Chunk, float]]:
        # Get a longer list from each searcher, then fuse them.
        keyword_results = self.keyword.search(query, top_k=candidates)
        semantic_results = self.semantic.search(query, top_k=candidates)

        # dict = HashMap in Java / unordered_map in C++.
        # Key: id(chunk) is a unique ID for each Chunk object in memory.
        fused: dict[int, float] = {}
        chunk_by_id: dict[int, Chunk] = {}

        for results in (keyword_results, semantic_results):
            for rank, (chunk, _score) in enumerate(results, start=1):
                key = id(chunk)
                chunk_by_id[key] = chunk
                # .get(key, 0.0) returns 0.0 if the key isn't there yet,
                # like getOrDefault() in Java.
                fused[key] = fused.get(key, 0.0) + 1.0 / (RRF_K + rank)

        best = sorted(fused, key=fused.get, reverse=True)[:top_k]
        return [(chunk_by_id[key], fused[key]) for key in best]
