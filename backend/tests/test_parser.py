"""Tests for Phase 3 PDF/text parsing, error handling, and PII scrubbing."""

from __future__ import annotations

import io

import pytest
from pypdf import PdfReader, PdfWriter

from app.parser import parse_pasted_text, parse_pdf_bytes, scrub_pii
from app.schemas import AppError


def _escape_pdf_text(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def make_text_pdf(pages_lines: list[list[str]]) -> bytes:
    """Build a valid multi-page PDF with real extractable text in memory."""
    objects: list[bytes] = []

    def add_obj(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    catalog_id = add_obj(b"")  # placeholder 1
    pages_id = add_obj(b"")    # placeholder 2
    font_id = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    page_ids: list[int] = []
    for lines in pages_lines:
        stream_cmds = ["BT", "/F1 11 Tf", "50 740 Td", "14 TL"]
        for idx, line in enumerate(lines):
            escaped = _escape_pdf_text(line)
            if idx == 0:
                stream_cmds.append(f"({escaped}) Tj")
            else:
                stream_cmds.append(f"T* ({escaped}) Tj")
        stream_cmds.append("ET")
        stream_bytes = "\n".join(stream_cmds).encode("latin-1")
        content_id = add_obj(
            f"<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
            + stream_bytes
            + b"\nendstream"
        )
        page_id = add_obj(
            (
                f"<< /Type /Page /Parent {pages_id} 0 R "
                f"/MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 {font_id} 0 R >> >> "
                f"/Contents {content_id} 0 R >>"
            ).encode("ascii")
        )
        page_ids.append(page_id)

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[catalog_id - 1] = f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode("ascii")
    objects[pages_id - 1] = (
        f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode("ascii")
    )

    buf = io.BytesIO()
    buf.write(b"%PDF-1.4\n")
    offsets = [0]
    for idx, obj in enumerate(objects, start=1):
        offsets.append(buf.tell())
        buf.write(f"{idx} 0 obj\n".encode("ascii"))
        buf.write(obj)
        buf.write(b"\nendobj\n")

    xref_pos = buf.tell()
    buf.write(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    buf.write(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.write(f"{off:010d} 00000 n \n".encode("ascii"))
    buf.write(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n"
        ).encode("ascii")
    )
    return buf.getvalue()


def make_encrypted_pdf(password: str = "secret123") -> bytes:
    raw = make_text_pdf([["Senior Python Engineer with FastAPI and PostgreSQL skills."]])
    reader = PdfReader(io.BytesIO(raw))
    writer = PdfWriter()
    for page in reader.pages:
        writer.add_page(page)
    writer.encrypt(password)
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def make_scanned_blank_pdf() -> bytes:
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def test_parse_valid_single_and_multipage_pdf() -> None:
    pdf_bytes = make_text_pdf(
        [
            ["Backend Software Engineer", "Built REST APIs using Python and FastAPI (2021-2024)."],
            ["Skills: PostgreSQL, Docker, Automated Testing, CI/CD."],
        ]
    )
    parsed = parse_pdf_bytes(pdf_bytes, filename="sample_resume.pdf")
    assert parsed.source_type == "pdf"
    assert parsed.filename == "sample_resume.pdf"
    assert parsed.page_count == 2
    assert "FastAPI" in parsed.raw_text
    assert "PostgreSQL" in parsed.raw_text
    assert "2021-2024" in parsed.scrubbed_text


def test_parse_empty_pdf_raises_empty_input() -> None:
    with pytest.raises(AppError) as exc_info:
        parse_pdf_bytes(b"", filename="empty.pdf")
    assert exc_info.value.code == "EMPTY_INPUT"


def test_parse_non_pdf_raises_invalid_pdf() -> None:
    with pytest.raises(AppError) as exc_info:
        parse_pdf_bytes(b"Plain text resume content here.", filename="resume.txt")
    assert exc_info.value.code == "INVALID_PDF"

    with pytest.raises(AppError) as exc_info2:
        parse_pdf_bytes(b"Not actually a PDF header", filename="fake.pdf")
    assert exc_info2.value.code == "INVALID_PDF"


def test_parse_oversized_pdf_raises_file_too_large() -> None:
    pdf_bytes = make_text_pdf([["Python FastAPI PostgreSQL Docker testing resume content."]])
    with pytest.raises(AppError) as exc_info:
        parse_pdf_bytes(pdf_bytes, filename="big.pdf", max_file_size_bytes=100)
    assert exc_info.value.code == "FILE_TOO_LARGE"
    assert exc_info.value.status_code == 413


def test_parse_damaged_pdf_raises_damaged_pdf() -> None:
    corrupt_bytes = b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog /Broken"
    with pytest.raises(AppError) as exc_info:
        parse_pdf_bytes(corrupt_bytes, filename="broken.pdf")
    assert exc_info.value.code == "DAMAGED_PDF"


def test_parse_encrypted_pdf_raises_encrypted_pdf() -> None:
    encrypted_bytes = make_encrypted_pdf("secret123")
    with pytest.raises(AppError) as exc_info:
        parse_pdf_bytes(encrypted_bytes, filename="locked.pdf")
    assert exc_info.value.code == "ENCRYPTED_PDF"


def test_parse_scanned_blank_pdf_raises_scanned_pdf() -> None:
    scanned_bytes = make_scanned_blank_pdf()
    with pytest.raises(AppError) as exc_info:
        parse_pdf_bytes(scanned_bytes, filename="scanned.pdf")
    assert exc_info.value.code == "SCANNED_PDF"


def test_parse_pasted_text_valid_and_errors() -> None:
    parsed = parse_pasted_text(
        "  Data Analyst with SQL, Python 3.12, and A/B Testing experience (2022-2025).  "
    )
    assert parsed.source_type == "text"
    assert "SQL" in parsed.scrubbed_text

    with pytest.raises(AppError) as empty_exc:
        parse_pasted_text("   \n\t ")
    assert empty_exc.value.code == "EMPTY_INPUT"

    with pytest.raises(AppError) as short_exc:
        parse_pasted_text("Too short")
    assert short_exc.value.code == "EMPTY_INPUT"

    with pytest.raises(AppError) as long_exc:
        parse_pasted_text("Python " * 200, max_text_chars=50)
    assert long_exc.value.code == "TEXT_TOO_LONG"


def test_scrub_pii_removes_contact_and_demographic_fields() -> None:
    sample = (
        "Name: Jordan Vance\n"
        "Email: jordan.vance@example.com\n"
        "Phone: +1 (555) 234-5678\n"
        "Address: 742 Evergreen Terrace, Springfield\n"
        "Age: 29\n"
        "Gender: Non-binary\n"
        "Portfolio: https://linkedin.com/in/jordan-vance-fake\n"
        "Summary: Built REST APIs with Python 3.12 and FastAPI from 2021-2024.\n"
    )
    scrubbed, categories = scrub_pii(sample)
    assert "jordan.vance@example.com" not in scrubbed
    assert "555" not in scrubbed
    assert "Evergreen Terrace" not in scrubbed
    assert "Jordan Vance" not in scrubbed
    assert "29" not in scrubbed
    assert "Non-binary" not in scrubbed
    assert "linkedin.com" not in scrubbed
    assert "Python 3.12" in scrubbed
    assert "FastAPI" in scrubbed
    assert "2021-2024" in scrubbed
    assert set(categories) == {"email", "personal_header", "phone", "url"}
