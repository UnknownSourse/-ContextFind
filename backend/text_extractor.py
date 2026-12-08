"""Safe text extraction and cleaning for PDF, DOCX, and TXT documents."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pymupdf
from docx import Document as DocxDocument

import config


class DocumentExtractionError(Exception):
    """Raised when a document cannot be safely read or contains no extractable text."""


@dataclass
class ExtractedSegment:
    """A cleaned unit of extracted text with optional 1-based page number."""

    text: str
    page_number: Optional[int] = None


@dataclass
class ExtractionResult:
    """All extracted segments and optional page count from a document."""

    segments: list[ExtractedSegment]
    page_count: Optional[int] = None


_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MULTI_SPACE_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


def clean_text(raw_text: str) -> str:
    """Normalize unicode, strip control characters, and collapse excess whitespace."""
    if not raw_text:
        return ""
    text = unicodedata.normalize("NFKC", raw_text)
    text = _CONTROL_CHAR_RE.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Clean horizontal whitespace per line while preserving paragraph structure
    lines = [_MULTI_SPACE_RE.sub(" ", line).strip() for line in text.split("\n")]
    cleaned = "\n".join(lines)
    cleaned = _MULTI_NEWLINE_RE.sub("\n\n", cleaned)
    return cleaned.strip()


def _validate_safe_path(file_path: Path) -> Path:
    """Ensure the target file path resolves strictly inside the uploads directory."""
    resolved_file = Path(file_path).resolve()
    resolved_root = config.UPLOAD_FOLDER.resolve()
    try:
        resolved_file.relative_to(resolved_root)
    except ValueError as exc:
        raise DocumentExtractionError("Invalid file path outside upload directory.") from exc
    if not resolved_file.is_file():
        raise DocumentExtractionError("Document file does not exist on disk.")
    return resolved_file


def _extract_pdf(file_path: Path) -> ExtractionResult:
    """Extract text page by page from a PDF using PyMuPDF."""
    segments: list[ExtractedSegment] = []
    try:
        with pymupdf.open(str(file_path)) as doc:
            if doc.is_encrypted and not doc.authenticate(""):
                raise DocumentExtractionError(
                    "PDF is password-protected and cannot be indexed."
                )
            page_count = len(doc)
            if page_count == 0:
                raise DocumentExtractionError("PDF contains zero pages.")
            for idx in range(page_count):
                page = doc.load_page(idx)
                cleaned = clean_text(page.get_text("text"))
                if cleaned:
                    segments.append(
                        ExtractedSegment(text=cleaned, page_number=idx + 1)
                    )
    except DocumentExtractionError:
        raise
    except Exception as exc:
        raise DocumentExtractionError(
            f"Failed to read PDF file (it may be corrupted): {exc}"
        ) from exc

    if not segments:
        raise DocumentExtractionError(
            "No extractable text found in PDF (scanned image-only PDFs are unsupported)."
        )
    return ExtractionResult(segments=segments, page_count=page_count)


def _extract_docx(file_path: Path) -> ExtractionResult:
    """Extract paragraphs and tables from a Word (.docx) document."""
    try:
        doc = DocxDocument(str(file_path))
        parts: list[str] = []
        for para in doc.paragraphs:
            text = para.text.strip()
            if text:
                parts.append(text)
        for table in doc.tables:
            for row in table.rows:
                row_cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if row_cells:
                    # Deduplicate merged cells appearing consecutively
                    deduped: list[str] = []
                    for cell_text in row_cells:
                        if not deduped or deduped[-1] != cell_text:
                            deduped.append(cell_text)
                    parts.append(" | ".join(deduped))
    except Exception as exc:
        raise DocumentExtractionError(
            f"Failed to read DOCX file (it may be corrupted): {exc}"
        ) from exc

    cleaned = clean_text("\n\n".join(parts))
    if not cleaned:
        raise DocumentExtractionError("No extractable text found in DOCX file.")
    return ExtractionResult(
        segments=[ExtractedSegment(text=cleaned, page_number=None)],
        page_count=None,
    )


def _extract_txt(file_path: Path) -> ExtractionResult:
    """Extract text from a plain text (.txt) file using UTF-8 with safe fallbacks."""
    try:
        raw_bytes = file_path.read_bytes()
    except Exception as exc:
        raise DocumentExtractionError(f"Failed to read TXT file: {exc}") from exc

    if not raw_bytes.strip():
        raise DocumentExtractionError("TXT file is empty.")

    text: Optional[str] = None
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            text = raw_bytes.decode(encoding)
            break
        except UnicodeDecodeError:
            continue

    if text is None:
        raise DocumentExtractionError("Could not decode TXT file with supported encodings.")

    cleaned = clean_text(text)
    if not cleaned:
        raise DocumentExtractionError("TXT file contains no meaningful text.")

    return ExtractionResult(
        segments=[ExtractedSegment(text=cleaned, page_number=None)],
        page_count=None,
    )


def extract_text(file_path: Path, file_type: str) -> ExtractionResult:
    """Safely extract text segments from a supported document on disk."""
    safe_path = _validate_safe_path(file_path)
    ext = file_type.lower().lstrip(".")
    if ext == "pdf":
        return _extract_pdf(safe_path)
    if ext == "docx":
        return _extract_docx(safe_path)
    if ext == "txt":
        return _extract_txt(safe_path)
    raise DocumentExtractionError(f"Unsupported document type: {file_type}")
