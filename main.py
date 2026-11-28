"""
main.py
Command-line search over the PDFs in the papers/ folder.

Run with:  python main.py
"""

from pathlib import Path

from keyword_search import KeywordSearcher
from pdf_processing import load_papers

PAPERS_DIR = Path("papers")


def main():
    if not PAPERS_DIR.exists() or not any(PAPERS_DIR.glob("*.pdf")):
        print(f"No PDFs found. Create a '{PAPERS_DIR}' folder and put some papers in it.")
        return

    chunks = load_papers(PAPERS_DIR)
    print(f"\nIndexed {len(chunks)} chunks.")
    searcher = KeywordSearcher(chunks)

    while True:
        query = input("\nSearch (or 'q' to quit): ").strip()
        if query.lower() in ("q", "quit", "exit"):
            break
        if not query:
            continue

        results = searcher.search(query)
        if not results:
            print("No matches.")
            continue

        for rank, (chunk, score) in enumerate(results, start=1):
            preview = chunk.text[:200].replace("\n", " ")
            print(f"\n{rank}. {chunk.paper}  (page {chunk.page}, score {score:.2f})")
            print(f"   {preview}...")


# This line means "only run main() when this file is run directly,
# not when another file imports it". It's Python's version of
# public static void main(String[] args).
if __name__ == "__main__":
    main()
 