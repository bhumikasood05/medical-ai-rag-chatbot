"""Document ingestion and page-aware chunking for PDF and TXT sources."""

from __future__ import annotations

import hashlib
import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Tuple


@dataclass
class DocumentChunk:
    """A single indexed text chunk with provenance metadata."""

    chunk_id: str
    text: str
    source: str
    page: int
    chunk_index: int
    char_count: int = 0
    doc_type: str = "txt"
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.char_count:
            self.char_count = len(self.text)


@dataclass
class SourceDocument:
    """Summary metadata for an ingested document."""

    name: str
    doc_type: str
    pages: int
    chars: int
    chunks: int
    signature: str


def normalize_whitespace(text: str) -> str:
    """Collapse noisy PDF whitespace while preserving paragraph breaks."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_text_with_overlap(
    text: str,
    chunk_size: int = 650,
    chunk_overlap: int = 120,
) -> List[str]:
    """Split text into overlapping chunks respecting paragraph/sentence bounds."""
    cleaned = normalize_whitespace(text)
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    step = max(1, chunk_size - min(chunk_overlap, chunk_size // 2))
    chunks: List[str] = []
    start = 0

    while start < len(cleaned):
        end = min(len(cleaned), start + chunk_size)
        if end < len(cleaned):
            # Prefer breaking on paragraph, newline, sentence, or space boundary.
            window = cleaned[start:end]
            for sep in ("\n\n", "\n", ". ", "; ", " "):
                pos = window.rfind(sep)
                if pos > int(chunk_size * 0.45):
                    end = start + pos + len(sep)
                    break

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= len(cleaned):
            break
        raw_next = max(start + 1, end - min(chunk_overlap, chunk_size // 2))
        # Advance to the next clean word/line boundary so snippets never start mid-word.
        if raw_next > 0 and not cleaned[raw_next - 1].isspace():
            next_nl = cleaned.find("\n", raw_next)
            next_sp = cleaned.find(" ", raw_next)
            candidates = [p for p in (next_nl, next_sp) if p != -1 and p < end]
            if candidates:
                raw_next = min(candidates) + 1
        start = raw_next

    return chunks


def extract_pdf_pages(file_bytes: bytes) -> List[Tuple[int, str]]:
    """Extract (page_number, text) pairs from PDF bytes using pypdf."""
    try:
        from pypdf import PdfReader  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "PDF parsing requires `pypdf`. Run `pip install pypdf` to enable PDF uploads."
        ) from exc

    reader = PdfReader(io.BytesIO(file_bytes))
    pages: List[Tuple[int, str]] = []
    for idx, page in enumerate(reader.pages, start=1):
        raw = page.extract_text() or ""
        cleaned = normalize_whitespace(raw)
        if cleaned:
            pages.append((idx, cleaned))
    return pages


def ingest_pdf_bytes(
    filename: str,
    file_bytes: bytes,
    chunk_size: int = 650,
    chunk_overlap: int = 120,
) -> Tuple[SourceDocument, List[DocumentChunk]]:
    """Ingest a PDF from raw bytes into page-attributed DocumentChunks."""
    sig = hashlib.sha256(file_bytes).hexdigest()[:16]
    pages = extract_pdf_pages(file_bytes)
    if not pages:
        raise ValueError(
            f"No readable text was found in '{filename}'. Please upload a text-based PDF."
        )

    chunks: List[DocumentChunk] = []
    total_chars = 0
    chunk_counter = 0

    for page_num, page_text in pages:
        total_chars += len(page_text)
        for piece in split_text_with_overlap(page_text, chunk_size, chunk_overlap):
            chunk_counter += 1
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{sig}-p{page_num}-c{chunk_counter}",
                    text=piece,
                    source=filename,
                    page=page_num,
                    chunk_index=chunk_counter,
                    doc_type="pdf",
                )
            )

    summary = SourceDocument(
        name=filename,
        doc_type="pdf",
        pages=len(pages),
        chars=total_chars,
        chunks=len(chunks),
        signature=f"{filename}:{sig}",
    )
    return summary, chunks


def ingest_text_file(
    path: Path,
    chunk_size: int = 650,
    chunk_overlap: int = 120,
) -> Tuple[SourceDocument, List[DocumentChunk]]:
    """Ingest a local .txt reference file into DocumentChunks."""
    raw_bytes = path.read_bytes()
    sig = hashlib.sha256(raw_bytes).hexdigest()[:16]
    text = normalize_whitespace(raw_bytes.decode("utf-8", errors="replace"))
    pieces = split_text_with_overlap(text, chunk_size, chunk_overlap)

    chunks = [
        DocumentChunk(
            chunk_id=f"{sig}-p1-c{idx}",
            text=piece,
            source=path.name,
            page=1,
            chunk_index=idx,
            doc_type="txt",
            metadata={"topic": path.stem.replace("_", " ").title()},
        )
        for idx, piece in enumerate(pieces, start=1)
    ]

    summary = SourceDocument(
        name=path.name,
        doc_type="txt",
        pages=1,
        chars=len(text),
        chunks=len(chunks),
        signature=f"{path.name}:{sig}",
    )
    return summary, chunks


def load_sample_knowledge_base(
    data_dir: Path,
    selected_names: Iterable[str] | None = None,
    chunk_size: int = 650,
    chunk_overlap: int = 120,
) -> Tuple[List[SourceDocument], List[DocumentChunk]]:
    """Load educational medical .txt documents from the repository's data/ folder."""
    if not data_dir.exists():
        return [], []

    selected = set(selected_names) if selected_names is not None else None
    summaries: List[SourceDocument] = []
    all_chunks: List[DocumentChunk] = []

    for path in sorted(data_dir.glob("*.txt")):
        if selected is not None and path.name not in selected:
            continue
        summary, chunks = ingest_text_file(path, chunk_size, chunk_overlap)
        summaries.append(summary)
        all_chunks.extend(chunks)

    return summaries, all_chunks


def list_sample_topics(data_dir: Path) -> List[Tuple[str, str]]:
    """Return (filename, human_title) tuples for sample medical topic files."""
    if not data_dir.exists():
        return []
    return [
        (p.name, p.stem.replace("_", " ").title())
        for p in sorted(data_dir.glob("*.txt"))
    ]
