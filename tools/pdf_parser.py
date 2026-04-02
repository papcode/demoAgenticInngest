"""
tools/pdf_parser.py — Tool 2: PDF Parser

Responsibility:
    Read a stored PDF file and extract its textual content as clean Markdown,
    using pymupdf4llm.  Returns structured output including per-page text and
    combined full text.

Independently testable:
    result = parse_pdf("/path/to/doc.pdf", file_id="abc123")
"""

import logging
from pathlib import Path

import pymupdf4llm

logger = logging.getLogger(__name__)


# ── Public API ────────────────────────────────────────────────────────────────

def parse_pdf(file_path: str, *, file_id: str = "") -> dict:
    """
    Extract text from a PDF using pymupdf4llm.

    Args:
        file_path: Absolute or relative path to the PDF file.
        file_id:   Opaque identifier propagated for logging / correlation.

    Returns:
        {
            "file_id":    str,
            "file_path":  str,
            "full_text":  str  — entire document as Markdown,
            "page_count": int,
            "char_count": int,
        }
    """
    path = Path(file_path)
    logger.info("[PDFParser] Starting | file_id=%s | path=%s", file_id, path)

    if not path.exists():
        raise FileNotFoundError(f"PDFParser: file not found at '{path}'")
    if path.stat().st_size == 0:
        raise ValueError(f"PDFParser: file is empty — '{path}'")

    # pymupdf4llm.to_markdown returns the full document as a single Markdown string.
    # page_chunks=True returns a list[dict] with per-page metadata; we use that
    # to get page_count and then join for full_text.
    page_chunks: list[dict] = pymupdf4llm.to_markdown(str(path), page_chunks=True)

    if not page_chunks:
        raise RuntimeError(f"PDFParser: no content extracted from '{path}'")

    full_text = "\n\n".join(chunk.get("text", "") for chunk in page_chunks)
    page_count = len(page_chunks)
    char_count = len(full_text)

    logger.info(
        "[PDFParser] Done | file_id=%s | pages=%d | chars=%d",
        file_id,
        page_count,
        char_count,
    )

    return {
        "file_id": file_id,
        "file_path": str(path),
        "full_text": full_text,
        "page_count": page_count,
        "char_count": char_count,
    }
