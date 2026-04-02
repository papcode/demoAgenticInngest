"""
tools/file_handler.py — Tool 1: File Handler

Responsibility:
    Accept a raw PDF (bytes) that the FastAPI endpoint decoded from the upload,
    persist it to UPLOAD_DIR, and return structured metadata about the stored
    file for downstream tools.

Independently testable:
    result = handle_file(b"<pdf bytes>", "my_doc.pdf", namespace="acme")
"""

import hashlib
import logging
import time
from pathlib import Path

import config

logger = logging.getLogger(__name__)


# ── Public API ────────────────────────────────────────────────────────────────

def handle_file(
    pdf_bytes: bytes,
    original_filename: str,
    *,
    namespace: str = "default",
) -> dict:
    """
    Persist a PDF upload and return file metadata.

    Args:
        pdf_bytes:         Raw PDF content.
        original_filename: Original filename supplied by the client.
        namespace:         Logical namespace / collection name for the vector store.

    Returns:
        {
            "file_id":   str  — content-addressable SHA-256 hex digest (first 16 chars),
            "file_path": str  — absolute path where the PDF is stored,
            "filename":  str  — sanitised filename,
            "namespace": str,
            "size_bytes": int,
            "stored_at": float — unix timestamp,
        }
    """
    logger.info(
        "[FileHandler] Received upload | filename=%s | namespace=%s | size=%d bytes",
        original_filename,
        namespace,
        len(pdf_bytes),
    )

    # ── Validate ──────────────────────────────────────────────────────────────
    if not pdf_bytes:
        raise ValueError("FileHandler: received empty file content")
    if not original_filename.lower().endswith(".pdf"):
        raise ValueError(
            f"FileHandler: only PDF files are supported, got '{original_filename}'"
        )

    # ── Content-addressable ID ────────────────────────────────────────────────
    digest = hashlib.sha256(pdf_bytes).hexdigest()
    file_id = digest[:16]

    # ── Persist ───────────────────────────────────────────────────────────────
    safe_name = _sanitise_filename(original_filename)
    dest: Path = config.UPLOAD_DIR / namespace / f"{file_id}_{safe_name}"
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists():
        logger.info("[FileHandler] File already exists at %s — skipping write", dest)
    else:
        dest.write_bytes(pdf_bytes)
        logger.info("[FileHandler] Saved PDF → %s", dest)

    result = {
        "file_id": file_id,
        "file_path": str(dest),
        "filename": safe_name,
        "namespace": namespace,
        "size_bytes": len(pdf_bytes),
        "stored_at": time.time(),
    }

    logger.info("[FileHandler] Done | file_id=%s | path=%s", file_id, dest)
    return result


# ── Helpers ───────────────────────────────────────────────────────────────────

def _sanitise_filename(name: str) -> str:
    """Replace characters that are unsafe in filenames."""
    safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in name)
    return safe or "document.pdf"
