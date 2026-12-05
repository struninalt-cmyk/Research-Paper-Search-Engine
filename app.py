"""
app.py
Web server for the paper search engine, built with FastAPI.

Run with:   uvicorn app:app --reload
Then open:  http://127.0.0.1:8000

Endpoints (FastAPI also generates interactive docs at /docs):
    GET  /                 the search web page (static/index.html)
    GET  /api/papers       list indexed papers
    GET  /api/search       search, e.g. /api/search?q=attention&mode=hybrid&k=10
    POST /api/upload       upload one or more PDFs
    GET  /papers/<file>    open a paper (add #page=N to jump to a page)
"""

import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from hybrid_search import HybridSearcher
from keyword_search import KeywordSearcher
from pdf_processing import Chunk, chunk_paper, extract_title
from semantic_search import SemanticSearcher

PAPERS_DIR = Path("papers")
STATIC_DIR = Path(__file__).parent / "static"
MAX_UPLOAD_MB = 50


class SearchIndex:
    """Holds every chunk plus the three searchers, and rebuilds them when papers are added."""

    def __init__(self, model=None):
        self.model = model          # the embedding model, loaded once and reused
        self.chunks: list[Chunk] = []
        self.titles: dict[str, str] = {}   # file name -> paper title
        self.searchers: dict = {}
        # A lock makes sure two uploads can't rebuild the index at the same time
        # (like a synchronized block in Java, or std::mutex in C++).
        self.lock = threading.Lock()

    def load_folder(self, folder: Path):
        folder.mkdir(exist_ok=True)
        chunks = []
        for pdf_path in sorted(folder.glob("*.pdf")):
            if pdf_path.name.startswith("."):    # skip leftover temporary uploads
                continue
            chunks.extend(chunk_paper(pdf_path))
            self.titles[pdf_path.name] = extract_title(pdf_path)
            print(f"Loaded {pdf_path.name}")
        self._rebuild(chunks)

    def add_paper(self, name: str, title: str, new_chunks: list[Chunk]):
        """Index one new (or replaced) paper's chunks."""
        with self.lock:
            self.titles[name] = title
            # Drop old chunks from a paper with the same name, then add the new ones.
            kept = [c for c in self.chunks if c.paper != name]
            self._rebuild(kept + new_chunks)

    def _rebuild(self, chunks: list[Chunk]):
        semantic = SemanticSearcher(chunks, model=self.model)
        self.model = semantic.model      # keep the loaded model for next time
        self.chunks = chunks
        if not chunks:                    # BM25 can't be built from zero documents
            self.searchers = {}
            return
        keyword = KeywordSearcher(chunks)
        self.searchers = {
            "keyword": keyword,
            "semantic": semantic,
            "hybrid": HybridSearcher(keyword, semantic),
        }

    def papers(self) -> list[dict]:
        counts: dict[str, int] = {}
        for c in self.chunks:
            counts[c.paper] = counts.get(c.paper, 0) + 1
        return [
            {"name": name, "title": self.titles.get(name, name), "chunks": n}
            for name, n in sorted(counts.items(), key=lambda item: self.titles.get(item[0], item[0]).lower())
        ]


index = SearchIndex()


# "lifespan" runs setup code once when the server starts.
@asynccontextmanager
async def lifespan(app: FastAPI):
    index.load_folder(PAPERS_DIR)
    print(f"Ready: {len(index.chunks)} chunks from {len(index.papers())} papers.")
    yield


app = FastAPI(title="Research Paper Search", lifespan=lifespan)


@app.get("/")
def home():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/papers")
def list_papers():
    return {"papers": index.papers(), "total_chunks": len(index.chunks)}


# Query(...) declares URL parameters with validation, so FastAPI rejects bad input
# (e.g. k=500 or mode=banana) with a clear error before our code runs.
@app.get("/api/search")
def search(
    q: str = Query(..., min_length=1, max_length=500),
    mode: str = Query("hybrid", pattern="^(keyword|semantic|hybrid)$"),
    k: int = Query(10, ge=1, le=50),
):
    if not index.searchers:
        return {"query": q, "mode": mode, "results": []}
    results = index.searchers[mode].search(q, top_k=k)
    return {
        "query": q,
        "mode": mode,
        "results": [
            {"paper": c.paper, "title": index.titles.get(c.paper, c.paper),
             "page": c.page, "score": round(score, 4), "text": c.text}
            for c, score in results
        ],
    }


@app.post("/api/upload")
async def upload(files: list[UploadFile]):
    PAPERS_DIR.mkdir(exist_ok=True)
    added = []
    for file in files:
        # Path(...).name strips any folders from the name, so a malicious name
        # like "../../app.py" can't write outside the papers folder.
        name = Path(file.filename or "").name
        if not name.lower().endswith(".pdf"):
            raise HTTPException(400, f"{name or 'File'} is not a PDF.")
        data = await file.read()
        if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
            raise HTTPException(400, f"{name} is larger than {MAX_UPLOAD_MB} MB.")
        if not data.startswith(b"%PDF"):          # every real PDF starts with these bytes
            raise HTTPException(400, f"{name} doesn't look like a valid PDF.")

        # Read the upload from a temporary file first, so a bad file can never
        # overwrite a good paper that already has the same name.
        tmp_path = PAPERS_DIR / f".uploading-{name}"
        tmp_path.write_bytes(data)
        try:
            chunks = chunk_paper(tmp_path)
            title = extract_title(tmp_path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise HTTPException(400, f"Couldn't read {name}. The file may be damaged.")
        if not chunks:
            tmp_path.unlink(missing_ok=True)
            raise HTTPException(400, f"No text found in {name}. Is it a scanned image?")

        for c in chunks:
            c.paper = name                         # use the real name, not the temp name
        tmp_path.replace(PAPERS_DIR / name)        # move into place (overwrites an old copy)
        if title == tmp_path.stem:                 # fell back to the file name
            title = Path(name).stem
        index.add_paper(name, title, chunks)
        added.append({"name": name, "title": title, "chunks": len(chunks)})
    return {"added": added, "papers": index.papers()}


# Serve the PDFs themselves so search results can link to them.
PAPERS_DIR.mkdir(exist_ok=True)
app.mount("/papers", StaticFiles(directory=PAPERS_DIR), name="papers")