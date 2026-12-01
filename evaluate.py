"""
evaluate.py
Measures how well each search method finds the right answer, using a fixed
set of test queries whose correct paper and pages are known in advance.

Run with:
    python evaluate.py                        (compare all three methods)
    python evaluate.py --keyword-weight 0.3   (use a different hybrid weight)
    python evaluate.py --sweep                (also test hybrid weights 0.0 to 1.0)
Results are printed and also saved to results.md (ready to paste into the README).

Metrics (all between 0 and 1, higher is better):
- Hit@1:   fraction of queries where the #1 result is from a correct page.
- Hit@5:   fraction of queries where a correct page appears anywhere in the top 5.
- MRR:     Mean Reciprocal Rank. For each query, score 1/rank of the first correct
           result (1st -> 1.0, 2nd -> 0.5, 3rd -> 0.33 ...), 0 if not in the top 10.
           Then average. It rewards putting the right answer near the top.
- Paper@5: looser check: is the right PAPER anywhere in the top 5, any page?

A result counts as correct when it comes from the expected paper AND from one
of the pages listed for that query in test_queries.json.
"""

import argparse
import json
from pathlib import Path

from hybrid_search import DEFAULT_KEYWORD_WEIGHT, HybridSearcher
from keyword_search import KeywordSearcher
from pdf_processing import load_papers
from semantic_search import SemanticSearcher

PAPERS_DIR = Path("papers")
QUERIES_FILE = Path("test_queries.json")
RESULTS_FILE = Path("results.md")
DEPTH = 10   # how many results to look at per query


def is_correct(chunk, q) -> bool:
    return chunk.paper == q["paper"] and chunk.page in q["pages"]


def first_correct_rank(results, q):
    """Rank (1-based) of the first correct result, or None if there isn't one."""
    for rank, (chunk, _score) in enumerate(results, start=1):
        if is_correct(chunk, q):
            return rank
    return None


def score_method(search_fn, queries):
    """Run every query through one search method and record what happened."""
    rows = []
    for q in queries:
        results = search_fn(q["query"], top_k=DEPTH)
        rank = first_correct_rank(results, q)
        papers_top5 = [chunk.paper for chunk, _ in results[:5]]
        rows.append({
            "query": q,
            "rank": rank,
            "paper_hit": q["paper"] in papers_top5,
            "top": results[0][0] if results else None,
        })
    return rows


def summarize(rows):
    """Turn per-query rows into the four metrics."""
    n = len(rows)
    if n == 0:
        return {"Hit@1": 0, "Hit@5": 0, "MRR": 0, "Paper@5": 0}
    return {
        "Hit@1": sum(r["rank"] == 1 for r in rows) / n,
        "Hit@5": sum(r["rank"] is not None and r["rank"] <= 5 for r in rows) / n,
        "MRR": sum(1 / r["rank"] for r in rows if r["rank"]) / n,
        "Paper@5": sum(r["paper_hit"] for r in rows) / n,
    }


def markdown_table(title, results_by_method, query_filter=lambda q: True):
    lines = [f"### {title}", "", "| Method | Hit@1 | Hit@5 | MRR | Paper@5 |", "|---|---|---|---|---|"]
    for method, rows in results_by_method.items():
        subset = [r for r in rows if query_filter(r["query"])]
        m = summarize(subset)
        lines.append(f"| {method} | {m['Hit@1']:.2f} | {m['Hit@5']:.2f} | {m['MRR']:.2f} | {m['Paper@5']:.2f} |")
    return "\n".join(lines)


def weight_sweep(keyword, semantic, queries):
    """Try hybrid search with keyword weights from 0.0 (AI only) to 1.0 (keyword only)."""
    lines = [
        "### Hybrid weight sweep (MRR)",
        "",
        "Keyword weight 0.0 = AI search only, 1.0 = keyword search only, 0.5 = equal (standard RRF).",
        "",
        "| Keyword weight | All | Exact-term | Paraphrased | Hit@5 (all) |",
        "|---|---|---|---|---|",
    ]
    for i in range(11):
        w = i / 10
        rows = score_method(HybridSearcher(keyword, semantic, keyword_weight=w).search, queries)
        all_m = summarize(rows)
        exact = summarize([r for r in rows if r["query"]["type"] == "exact"])
        para = summarize([r for r in rows if r["query"]["type"] == "paraphrase"])
        lines.append(f"| {w:.1f} | {all_m['MRR']:.2f} | {exact['MRR']:.2f} | {para['MRR']:.2f} | {all_m['Hit@5']:.2f} |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Evaluate the search methods.")
    parser.add_argument("--keyword-weight", type=float, default=DEFAULT_KEYWORD_WEIGHT,
                        help="hybrid weight for keyword search, 0.0 to 1.0")
    parser.add_argument("--sweep", action="store_true",
                        help="also test hybrid keyword weights from 0.0 to 1.0")
    args = parser.parse_args()

    queries = json.loads(QUERIES_FILE.read_text(encoding="utf-8"))
    chunks = load_papers(PAPERS_DIR)
    print(f"\nIndexed {len(chunks)} chunks. Running {len(queries)} test queries...\n")

    keyword = KeywordSearcher(chunks)
    semantic = SemanticSearcher(chunks)
    hybrid = HybridSearcher(keyword, semantic, keyword_weight=args.keyword_weight)

    # A dict that maps a method's name to its search function.
    # Passing functions around like values is normal in Python
    # (like method references in Java: keyword::search).
    methods = {
        "Keyword (BM25)": keyword.search,
        "Semantic (AI)": semantic.search,
        f"Hybrid (RRF, keyword weight {args.keyword_weight:.1f})": hybrid.search,
    }
    results = {name: score_method(fn, queries) for name, fn in methods.items()}

    n_exact = sum(q["type"] == "exact" for q in queries)
    n_para = len(queries) - n_exact
    report = [
        "## Retrieval evaluation",
        "",
        f"{len(queries)} test queries over {len(chunks)} chunks from {len({c.paper for c in chunks})} papers.",
        "",
        markdown_table(f"All queries ({len(queries)})", results),
        "",
        markdown_table(f"Exact-term queries ({n_exact}): use the paper's own wording", results,
                       lambda q: q["type"] == "exact"),
        "",
        markdown_table(f"Paraphrased queries ({n_para}): same meaning, different words", results,
                       lambda q: q["type"] == "paraphrase"),
    ]

    # List the queries each method missed, which is where to look for improvements.
    misses = ["", "### Misses (correct page not in top 5)", ""]
    for method, rows in results.items():
        missed = [r for r in rows if not (r["rank"] and r["rank"] <= 5)]
        misses.append(f"**{method}**: {len(missed)} missed")
        for r in missed:
            q = r["query"]
            got = f"{r['top'].paper} p.{r['top'].page}" if r["top"] else "no results"
            misses.append(f"- #{q['id']} \"{q['query']}\" (expected {q['paper']}; top result: {got})")
        misses.append("")

    if args.sweep:
        print("Running weight sweep...")
        misses += [weight_sweep(keyword, semantic, queries), ""]

    text = "\n".join(report + misses)
    print(text)
    RESULTS_FILE.write_text(text, encoding="utf-8")
    print(f"Saved to {RESULTS_FILE}")


if __name__ == "__main__":
    main()