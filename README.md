# Research Paper Search

Upload research papers as PDFs and search them by **keyword** or by **meaning**. Every result links to the exact page it came from.

The project compares classic keyword search (BM25) with AI semantic search (sentence embeddings) and a weighted hybrid of the two, and measures them on a labeled test set instead of assuming the AI version is better.

![Search results in the web interface](docs/screenshot.png)

## Results

Evaluated on **31 labeled queries** over **10 arXiv papers** (743 passages). Each query has a known correct paper and page. There are two kinds of query:

- **Exact-term** (17): use the paper's own wording, e.g. *"DAgger-style closed-loop post-training procedure"*
- **Paraphrased** (14): same meaning, different words, e.g. *"groups without lots of cars on the road to gather mistakes from"* for a paper about teams without a deployed vehicle fleet

| Method | Top-5 accuracy (all) | MRR (all) | MRR (exact-term) | MRR (paraphrased) |
|---|---|---|---|---|
| Keyword (BM25) | 0.77 | 0.70 | **0.93** | 0.42 |
| Semantic (embeddings) | **0.90** | 0.75 | 0.81 | **0.67** |
| **Hybrid (weighted RRF, keyword weight 0.3)** | **0.90** | **0.76** | 0.87 | 0.62 |

**Top-5 accuracy:** how often a correct page appears in the top 5 results. **MRR** (Mean Reciprocal Rank) scores 1 when the correct page is ranked first, ½ when second, and so on.

**Findings:**
- On paraphrased queries, semantic search found the right page in the top 5 **86%** of the time, compared with **50%** for keyword search.
- Keyword search is still best when the query uses the paper's exact terms, such as model names, acronyms and datasets.
- Standard (equally weighted) hybrid search did *worse* than semantic search alone on paraphrased queries (MRR 0.51), because wrong keyword matches pushed good semantic matches down. Weighting the fusion fixed this. A sweep over keyword weights 0.0–1.0 showed that 0.3 tied for the best overall MRR and top-5 accuracy while staying strong on both query types.

> **Caveat:** the fusion weight was chosen using the same 31 queries reported above, so these scores are somewhat optimistic. A larger, held-out test set is the main next step.

Reproduce with `python evaluate.py --sweep` (full output in [`results.md`](results.md)).

## How it works

```mermaid
flowchart LR
    A[PDF upload] --> B[Extract text per page<br/>PyMuPDF]
    B --> C[Clean: drop references<br/>and repeated headers]
    C --> D[Split into ~200-word<br/>overlapping chunks]
    D --> E[BM25 keyword index]
    D --> F[Embeddings<br/>all-MiniLM-L6-v2]
    Q[Search query] --> E & F
    E --> G[Weighted Reciprocal<br/>Rank Fusion]
    F --> G
    G --> R[Ranked passages<br/>with paper + page]
```

1. **Text extraction.** PyMuPDF reads each page. Paper titles come from the PDF metadata, falling back to the largest text on page 1.
2. **Cleaning.** Early testing showed that most top results came from **bibliographies**: a query like "machine learning" matched every *Journal of Machine Learning Research* citation. The pipeline now skips the References section (keeping any appendices after it) and removes running headers that repeat on every page.
3. **Chunking.** Text is split into ~200-word chunks with a 50-word overlap, so a sentence on a boundary still appears whole in at least one chunk.
4. **Keyword search.** BM25 ranks chunks by query-term frequency, favoring rare, specific terms.
5. **Semantic search.** Each chunk is embedded as a 384-dimensional vector, and results are ranked by cosine similarity to the query's vector. Embeddings are cached **per paper**, so uploading a paper only embeds that paper.
6. **Hybrid search.** Reciprocal Rank Fusion combines the two rankings using ranks instead of raw scores, since BM25 scores and cosine similarities are on different scales. A weight controls how much each method counts.

## Features

- Web interface: drag-and-drop PDF upload, three search modes, highlighted snippets, and links that open the PDF at the matching page
- REST API with automatic interactive docs at `/docs` (FastAPI)
- Upload validation: PDF type and size checks, file names that can't write outside the papers folder, and broken uploads that never overwrite an existing paper
- Evaluation script with Hit@1, Hit@5, MRR and paper-level accuracy, broken down by query type, plus a fusion-weight sweep
- Docker image with the embedding model built in, running as a non-root user

## Running it

### With Docker (recommended)

```bash
git clone https://github.com/YOUR-USERNAME/YOUR-REPO.git
cd YOUR-REPO
mkdir papers            # put your PDFs here (or upload them in the browser)
docker compose up --build
```

Open http://localhost:8000. Your PDFs and cached embeddings are stored in `papers/` and `cache/` on your machine, so they persist across container rebuilds.

### Without Docker

Requires Python 3.12+.

```bash
python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --reload
```

The first run downloads the embedding model (~90 MB) and embeds your papers. Later runs reuse the cache.

### Command line and evaluation

```bash
python main.py --mode compare     # search in the terminal: keyword vs. semantic vs. hybrid side by side
python evaluate.py                # score all three methods on test_queries.json
python evaluate.py --sweep        # also test hybrid keyword weights from 0.0 to 1.0
```

The evaluation expects the 10 arXiv papers listed in `test_queries.json` to be in `papers/`. PDFs aren't included in this repository.

## Project structure

```
app.py               FastAPI server: search, upload and PDF endpoints
static/index.html    Web interface (HTML, CSS and plain JavaScript)
pdf_processing.py    PDF text extraction, cleaning, chunking, title detection
keyword_search.py    BM25 keyword search
semantic_search.py   Embedding search with per-paper caching
hybrid_search.py     Weighted Reciprocal Rank Fusion
evaluate.py          Retrieval evaluation and weight sweep
test_queries.json    31 labeled test queries
main.py              Command-line search
Dockerfile, docker-compose.yml
```

## Limitations and next steps

- **Small, self-labeled test set.** A larger held-out set, ideally labeled by others, would give more reliable numbers and a fairer basis for choosing the fusion weight.
- **No relevance cutoff.** Semantic search always returns results, even for queries unrelated to any paper. A minimum similarity threshold would fix this.
- **Scale.** Semantic search compares the query against every chunk, which is fine for hundreds of papers. For much larger collections, an approximate nearest-neighbor index (e.g. FAISS) or a vector database would be needed.
- **Scanned PDFs** have no extractable text. Supporting them would require OCR.

## Tech stack

Python · FastAPI · PyMuPDF · rank-bm25 · sentence-transformers · NumPy · Docker
