"""
pdf_processing.py
Reads PDFs and splits their text into small, searchable "chunks".

Why chunks? A whole paper is too big to rank as one unit. If someone searches
"attention mechanism", we want to return the exact page/passage that talks about
it, not just "somewhere in this 20-page paper".
"""

from dataclasses import dataclass
from pathlib import Path

import pymupdf  # the library that reads PDFs


# A dataclass is Python's quick way to make a simple data-holding class.
# Java equivalent: a class with private fields, a constructor, getters, and toString().
# C++ equivalent: a plain struct. Python generates __init__ and __repr__ for you.
@dataclass
class Chunk:
    paper: str      # file name of the paper, e.g. "attention.pdf"
    page: int       # page number (1-based, like a human would read it)
    text: str       # the actual text of this chunk


def extract_pages(pdf_path: Path) -> list[tuple[int, str]]:
    """Return a list of (page_number, page_text) for one PDF."""
    pages = []
    # "with" automatically closes the file when the block ends,
    # like try-with-resources in Java or RAII in C++.
    with pymupdf.open(pdf_path) as doc:
        # enumerate() gives (index, item) pairs, so no manual counter needed.
        for i, page in enumerate(doc, start=1):
            text = page.get_text()
            if text.strip():            # skip blank pages
                pages.append((i, text))
    return pages


def split_into_chunks(text: str, chunk_size: int = 200, overlap: int = 50) -> list[str]:
    """
    Split text into chunks of ~chunk_size words.
    Each chunk overlaps the previous one by `overlap` words, so a sentence
    that falls on a boundary still appears whole in at least one chunk.
    """
    words = text.split()   # splits on any whitespace, including newlines
    chunks = []
    step = chunk_size - overlap
    # range(start, stop, step) is the same as: for (int i = 0; i < n; i += step)
    for start in range(0, len(words), step):
        piece = words[start:start + chunk_size]   # slicing: a sub-list, no index errors past the end
        chunks.append(" ".join(piece))
        if start + chunk_size >= len(words):      # last chunk reached the end
            break
    return chunks


def load_papers(folder: Path) -> list[Chunk]:
    """Read every PDF in `folder` and return all chunks from all papers."""
    all_chunks = []
    pdf_files = sorted(folder.glob("*.pdf"))
    for pdf_path in pdf_files:
        for page_num, page_text in extract_pages(pdf_path):
            for piece in split_into_chunks(page_text):
                all_chunks.append(Chunk(paper=pdf_path.name, page=page_num, text=piece))
        print(f"Loaded {pdf_path.name}")   # f-strings: like String.format, but inline
    return all_chunks
