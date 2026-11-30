"""
pdf_processing.py
Reads PDFs and splits their text into small, searchable "chunks".

Why chunks? A whole paper is too big to rank as one unit. If someone searches
"attention mechanism", we want to return the exact page/passage that talks about
it, not just "somewhere in this 20-page paper".

Cleaning steps (added after testing on real papers):
1. Skip the References/Bibliography section. Citation lists are packed with
   titles like "Proceedings of the Conference on Artificial Intelligence", so
   they matched almost every broad query without being relevant. Appendices
   that come AFTER the references are kept, since they contain real content.
2. Remove running headers/footers: lines like the paper title that repeat at
   the top of every page and would make every page match the title's words.
"""

import re
from collections import Counter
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


# Regular expressions ("regex") describe text patterns. re.IGNORECASE makes them case-insensitive.
# Matches a heading line like "References", "REFERENCES", "7 References", "Bibliography".
REFERENCES_HEADING = re.compile(r"(\d+\.?\s*)?(references|bibliography)", re.IGNORECASE)
# Matches the start of an appendix: "Appendix", "Appendices", "Supplementary Material",
# a line that is just a section letter like "A" or "B.", or a numbered one like "A.1 Proof of ...".
APPENDIX_HEADING = re.compile(
    r"(appendix|appendices|supplementary material).*"
    r"|[A-H]\.?"
    r"|[A-H]\.\d+\.?\s+[A-Z].*",
    re.IGNORECASE,
)


def extract_pages(pdf_path: Path) -> list[tuple[int, str]]:
    """Return a list of (page_number, cleaned_page_text) for one PDF."""
    # "with" automatically closes the file when the block ends,
    # like try-with-resources in Java or RAII in C++.
    with pymupdf.open(pdf_path) as doc:
        raw_pages = [page.get_text() for page in doc]

    repeated = find_repeated_lines(raw_pages)

    pages = []
    in_references = False
    # enumerate() gives (index, item) pairs, so no manual counter needed.
    for page_num, raw_text in enumerate(raw_pages, start=1):
        kept_lines = []
        for line in raw_text.splitlines():
            stripped = line.strip()
            if stripped in repeated:
                continue
            # fullmatch = the WHOLE line must match, not just part of it.
            if not in_references and REFERENCES_HEADING.fullmatch(stripped):
                in_references = True
                continue
            if in_references and APPENDIX_HEADING.fullmatch(stripped):
                in_references = False      # appendix starts: keep text again
            if not in_references:
                kept_lines.append(line)
        text = "\n".join(kept_lines)
        if text.strip():                    # skip pages with nothing left
            pages.append((page_num, text))
    return pages


def find_repeated_lines(raw_pages: list[str]) -> set[str]:
    """Find header/footer lines: the same line appearing on at least half the pages."""
    if len(raw_pages) < 4:
        return set()
    counts = Counter()   # Counter is a dict that counts things, like HashMap<String, Integer>
    for text in raw_pages:
        # set() so a line repeated within one page only counts once for that page
        unique_lines = {line.strip() for line in text.splitlines()}
        # Ignore very short lines (page numbers, single letters) so we don't
        # accidentally remove something like an appendix heading "A".
        counts.update(line for line in unique_lines if len(line) > 15)
    threshold = len(raw_pages) / 2
    return {line for line, n in counts.items() if n >= threshold}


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