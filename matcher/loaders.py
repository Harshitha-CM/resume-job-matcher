"""Read resumes / job descriptions from txt, md or pdf."""
from __future__ import annotations
import io
from pathlib import Path


def read_pdf_bytes(data: bytes) -> str:
    from pypdf import PdfReader
    return "\n".join((p.extract_text() or "") for p in PdfReader(io.BytesIO(data)).pages)


def read_document(path: str | Path) -> str:
    p = Path(path)
    if p.suffix.lower() == ".pdf":
        return read_pdf_bytes(p.read_bytes())
    return p.read_text(encoding="utf-8", errors="ignore")
