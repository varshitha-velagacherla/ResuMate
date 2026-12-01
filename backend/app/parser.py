"""In-memory PDF and text resume parsing, validation, and best-effort PII scrubbing."""

from __future__ import annotations

import io
import re
from dataclasses import dataclass
from typing import Literal

from pypdf import PdfReader
from pypdf.errors import (
    DependencyError,
    EmptyFileError,
    FileNotDecryptedError,
    ParseError,
    PdfReadError,
    PdfStreamError,
    PyPdfError,
    WrongPasswordError,
)

from .schemas import AppError

MIN_READABLE_CHARS = 20
PDF_MAGIC_HEADER = b"%PDF-"

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_URL_RE = re.compile(
    r"(?:https?://\S+|www\.\S+|\b(?:linkedin\.com|github\.com|gitlab\.com|behance\.net|dribbble\.com)/\S+)",
    re.IGNORECASE,
)
# Matches phone numbers with optional country code and separators, avoiding 4-digit year ranges like 2020-2024.
_PHONE_RE = re.compile(
    r"(?<!\d)(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)|\d{2,4})[\s.-]\d{3,4}[\s.-]\d{3,4}(?!\d)"
)
_PERSONAL_LABEL_RE = re.compile(
    r"^(\s*(?:full\s+name|candidate\s+name|name|gender|sex|age|date\s+of\s+birth|dob|birthdate|"
    r"marital\s+status|nationality|religion|photo|headshot|home\s+address|mailing\s+address|"
    r"address|email|e-mail|phone|mobile|cell|tel|telephone|contact)\s*:\s*).+$",
    re.IGNORECASE | re.MULTILINE,
)


@dataclass(frozen=True)
class ParsedInput:
    """Validated and PII-scrubbed text extracted from a PDF or pasted input."""

    source_type: Literal["pdf", "text"]
    filename: str | None
    page_count: int | None
    raw_text: str
    scrubbed_text: str
    redacted_categories: list[str]


def normalize_whitespace(text: str) -> str:
    """Normalize line endings and collapse excessive horizontal/vertical whitespace."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", " ")
    lines = [re.sub(r"[ \t\f\v]+", " ", line).strip() for line in text.split("\n")]
    joined = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", joined).strip()


def scrub_pii(text: str) -> tuple[str, list[str]]:
    """Remove reliably detectable PII before embedding and matching.

    This reduces exposure of contact and demographic fields in AI prompts and
    embeddings, but does not eliminate bias or guarantee anonymity.
    """
    categories: set[str] = set()
    cleaned = text

    if _EMAIL_RE.search(cleaned):
        categories.add("email")
        cleaned = _EMAIL_RE.sub("[EMAIL_REDACTED]", cleaned)

    if _URL_RE.search(cleaned):
        categories.add("url")
        cleaned = _URL_RE.sub("[URL_REDACTED]", cleaned)

    if _PHONE_RE.search(cleaned):
        categories.add("phone")
        cleaned = _PHONE_RE.sub("[PHONE_REDACTED]", cleaned)

    def _replace_labeled_line(match: re.Match[str]) -> str:
        categories.add("personal_header")
        return f"{match.group(1)}[REDACTED]"

    cleaned = _PERSONAL_LABEL_RE.sub(_replace_labeled_line, cleaned)
    return cleaned, sorted(categories)


def validate_pdf_bytes(
    data: bytes,
    filename: str | None = None,
    max_file_size_bytes: int = 5 * 1024 * 1024,
) -> None:
    """Validate uploaded PDF size, extension, and header without writing to disk."""
    if not data:
        raise AppError(
            code="EMPTY_INPUT",
            message="The uploaded PDF file is empty.",
            status_code=400,
        )

    if len(data) > max_file_size_bytes:
        max_mb = max(1, round(max_file_size_bytes / (1024 * 1024), 2))
        raise AppError(
            code="FILE_TOO_LARGE",
            message=f"PDF file exceeds the maximum allowed size of {max_mb} MB.",
            status_code=413,
            details={"max_file_size_bytes": max_file_size_bytes, "actual_bytes": len(data)},
        )

    if filename is not None and not filename.strip().lower().endswith(".pdf"):
        raise AppError(
            code="INVALID_PDF",
            message="Only PDF files (.pdf) are supported.",
            status_code=400,
        )

    if PDF_MAGIC_HEADER not in data[:1024]:
        raise AppError(
            code="INVALID_PDF",
            message="The uploaded file does not appear to be a valid PDF.",
            status_code=400,
        )


def parse_pdf_bytes(
    data: bytes,
    filename: str | None = None,
    max_file_size_bytes: int = 5 * 1024 * 1024,
    max_text_chars: int = 50000,
) -> ParsedInput:
    """Extract and scrub text from PDF bytes entirely in memory."""
    validate_pdf_bytes(
        data=data,
        filename=filename,
        max_file_size_bytes=max_file_size_bytes,
    )

    try:
        reader = PdfReader(io.BytesIO(data), strict=False)
    except EmptyFileError as exc:
        raise AppError(
            code="EMPTY_INPUT",
            message="The uploaded PDF file is empty.",
            status_code=400,
        ) from exc
    except (FileNotDecryptedError, WrongPasswordError) as exc:
        raise AppError(
            code="ENCRYPTED_PDF",
            message="This PDF is password-protected or encrypted. Please upload an unencrypted PDF.",
            status_code=400,
        ) from exc
    except (
        PdfReadError,
        PdfStreamError,
        ParseError,
        PyPdfError,
        ValueError,
        EOFError,
        KeyError,
        IndexError,
        TypeError,
    ) as exc:
        raise AppError(
            code="DAMAGED_PDF",
            message="Could not read this PDF because the file appears damaged or malformed.",
            status_code=400,
        ) from exc

    if reader.is_encrypted:
        try:
            decrypted = reader.decrypt("")
        except DependencyError as exc:
            raise AppError(
                code="ENCRYPTED_PDF",
                message="This PDF uses encryption that could not be unlocked. Please upload an unencrypted PDF.",
                status_code=400,
            ) from exc
        except (WrongPasswordError, FileNotDecryptedError, PdfReadError, PyPdfError) as exc:
            raise AppError(
                code="ENCRYPTED_PDF",
                message="This PDF is password-protected or encrypted. Please upload an unencrypted PDF.",
                status_code=400,
            ) from exc

        if decrypted == 0:
            raise AppError(
                code="ENCRYPTED_PDF",
                message="This PDF is password-protected. Please upload an unencrypted PDF.",
                status_code=400,
            )

    try:
        pages = list(reader.pages)
        if not pages:
            raise AppError(
                code="DAMAGED_PDF",
                message="This PDF has no readable pages.",
                status_code=400,
            )
        extracted_pages = [(page.extract_text() or "") for page in pages]
    except AppError:
        raise
    except (FileNotDecryptedError, WrongPasswordError) as exc:
        raise AppError(
            code="ENCRYPTED_PDF",
            message="This PDF is password-protected or encrypted. Please upload an unencrypted PDF.",
            status_code=400,
        ) from exc
    except (
        PdfReadError,
        PdfStreamError,
        ParseError,
        PyPdfError,
        ValueError,
        EOFError,
        KeyError,
        IndexError,
        TypeError,
    ) as exc:
        raise AppError(
            code="DAMAGED_PDF",
            message="Could not extract text from this PDF because the file appears damaged.",
            status_code=400,
        ) from exc

    normalized = normalize_whitespace("\n\n".join(extracted_pages))
    non_ws_len = len(re.sub(r"\s+", "", normalized))
    if non_ws_len < MIN_READABLE_CHARS:
        raise AppError(
            code="SCANNED_PDF",
            message=(
                "No readable text was found in this PDF. It appears to be a scanned or "
                "image-only PDF, which is not supported without OCR."
            ),
            status_code=422,
        )

    if len(normalized) > max_text_chars:
        raise AppError(
            code="TEXT_TOO_LONG",
            message=f"Extracted PDF text exceeds the {max_text_chars:,} character limit.",
            status_code=413,
            details={"max_text_chars": max_text_chars, "actual_chars": len(normalized)},
        )

    scrubbed, categories = scrub_pii(normalized)
    return ParsedInput(
        source_type="pdf",
        filename=filename,
        page_count=len(pages),
        raw_text=normalized,
        scrubbed_text=scrubbed,
        redacted_categories=categories,
    )


def parse_pasted_text(
    text: str,
    max_text_chars: int = 50000,
    label: str = "resume",
) -> ParsedInput:
    """Validate and scrub pasted resume or job description text."""
    if not text or not text.strip():
        raise AppError(
            code="EMPTY_INPUT",
            message=f"Please enter {label} text before submitting.",
            status_code=400,
        )

    normalized = normalize_whitespace(text)
    if len(re.sub(r"\s+", "", normalized)) < MIN_READABLE_CHARS:
        raise AppError(
            code="EMPTY_INPUT",
            message=f"The {label} text is too short to analyze (minimum {MIN_READABLE_CHARS} characters).",
            status_code=400,
        )

    if len(normalized) > max_text_chars:
        raise AppError(
            code="TEXT_TOO_LONG",
            message=f"The {label} text exceeds the {max_text_chars:,} character limit.",
            status_code=413,
            details={"max_text_chars": max_text_chars, "actual_chars": len(normalized)},
        )

    scrubbed, categories = scrub_pii(normalized)
    return ParsedInput(
        source_type="text",
        filename=None,
        page_count=None,
        raw_text=normalized,
        scrubbed_text=scrubbed,
        redacted_categories=categories,
    )
