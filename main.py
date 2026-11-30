"""
main.py
Command-line search over the PDFs in the papers/ folder.

Run with:
    python main.py                  (hybrid search, the default)
    python main.py --mode keyword   (BM25 only)
    python main.py --mode semantic  (AI embeddings only)
    python main.py --mode compare   (top 3 from all three, side by side)
"""

import argparse
from pathlib import Path

from hybrid_search import HybridSearcher
from keyword_search import KeywordSearcher
from pdf_processing import load_papers
from semantic_search import SemanticSearcher

PAPERS_DIR = Path("papers")


def print_results(title: str, results, preview_len: int = 200):
    print(f"\n=== {title} ===")
    if not results:
        print("No matches.")
        return
    for rank, (chunk, score) in enumerate(results, start=1):
        preview = chunk.text[:preview_len].replace("\n", " ")
        print(f"{rank}. {chunk.paper}  (page {chunk.page}, score {score:.3f})")
        print(f"   {preview}...")


def main():
    # argparse reads command-line flags, like parsing String[] args in Java by hand,
    # but it also generates --help text for free.
    parser = argparse.ArgumentParser(description="Search your research papers.")
    parser.add_argument(
        "--mode",
        choices=["keyword", "semantic", "hybrid", "compare"],
        default="hybrid",
        help="which search method to use (default: hybrid)",
    )
    args = parser.parse_args()

    if not PAPERS_DIR.exists() or not any(PAPERS_DIR.glob("*.pdf")):
        print(f"No PDFs found. Create a '{PAPERS_DIR}' folder and put some papers in it.")
        return

    chunks = load_papers(PAPERS_DIR)
    print(f"\nIndexed {len(chunks)} chunks.")

    keyword = KeywordSearcher(chunks)
    semantic = None
    hybrid = None
    if args.mode != "keyword":   # skip loading the AI model if it isn't needed
        semantic = SemanticSearcher(chunks)
        hybrid = HybridSearcher(keyword, semantic)

    print(f"Mode: {args.mode}")
    while True:
        query = input("\nSearch (or 'q' to quit): ").strip()
        if query.lower() in ("q", "quit", "exit"):
            break
        if not query:
            continue

        if args.mode == "keyword":
            print_results("Keyword (BM25)", keyword.search(query))
        elif args.mode == "semantic":
            print_results("Semantic (AI)", semantic.search(query))
        elif args.mode == "hybrid":
            print_results("Hybrid", hybrid.search(query))
        else:  # compare
            print_results("Keyword (BM25)", keyword.search(query, top_k=3), 120)
            print_results("Semantic (AI)", semantic.search(query, top_k=3), 120)
            print_results("Hybrid", hybrid.search(query, top_k=3), 120)


if __name__ == "__main__":
    main()