"""GeM PDF & Corrigendum document parser with page-level citation markers."""

from __future__ import annotations

import io
from dataclasses import dataclass

import pdfplumber
from pypdf import PdfReader


@dataclass(frozen=True)
class ParsedDocument:
    filename: str
    page_count: int
    annotated_text: str


def extract_pdf_text(pdf_bytes: bytes, filename: str = "tender.pdf") -> ParsedDocument:
    """Extract page-annotated text from a GeM PDF using pdfplumber with pypdf fallback.

    Each page is delimited by explicit `--- PAGE N ---` headers so downstream agents
    can produce grounded page/section citations.
    """
    pages_text: list[str] = []

    try:
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            for idx, page in enumerate(pdf.pages, start=1):
                text = (page.extract_text() or "").strip()
                tables = page.extract_tables() or []
                table_lines: list[str] = []
                for tbl in tables:
                    for row in tbl:
                        cleaned = [str(cell).strip().replace("\n", " ") for cell in row if cell is not None]
                        if cleaned:
                            table_lines.append(" | ".join(cleaned))
                block = text
                if table_lines and len(text) < 200:
                    block = (block + "\n" + "\n".join(table_lines)).strip()
                pages_text.append(f"--- PAGE {idx} ---\n{block}")
    except Exception:
        pages_text = []

    if not pages_text or all(len(p.strip()) < 25 for p in pages_text):
        reader = PdfReader(io.BytesIO(pdf_bytes))
        pages_text = []
        for idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            pages_text.append(f"--- PAGE {idx} ---\n{text}")

    annotated = "\n\n".join(pages_text)
    if not annotated.strip():
        raise ValueError(f"Could not extract readable text from PDF '{filename}'.")

    return ParsedDocument(
        filename=filename,
        page_count=len(pages_text),
        annotated_text=annotated,
    )


def extract_corrigendum_text(file_bytes: bytes, filename: str) -> ParsedDocument:
    """Extract text from an optional Corrigendum file (.txt, .md, or .pdf)."""
    lower = filename.lower()
    if lower.endswith(".pdf"):
        return extract_pdf_text(file_bytes, filename=filename)

    text = file_bytes.decode("utf-8", errors="replace").strip()
    if not text:
        raise ValueError(f"Corrigendum file '{filename}' is empty.")

    annotated = f"--- CORRIGENDUM ({filename}) ---\n{text}"
    return ParsedDocument(
        filename=filename,
        page_count=1,
        annotated_text=annotated,
    )
