import fitz
import pytest

from app.parser import extract_text_from_pdf


def make_pdf(text: str) -> bytes:
    """Create a simple PDF with the given text."""
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), text, fontsize=12)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def test_extract_text_from_pdf():
    pdf_bytes = make_pdf("John Doe\nSoftware Engineer\nPython, AWS, Docker")
    text = extract_text_from_pdf(pdf_bytes)
    assert "John Doe" in text
    assert "Python" in text


def test_extract_text_multipage():
    doc = fitz.open()
    page1 = doc.new_page()
    page1.insert_text((72, 72), "Page 1 content", fontsize=12)
    page2 = doc.new_page()
    page2.insert_text((72, 72), "Page 2 content", fontsize=12)
    pdf_bytes = doc.tobytes()
    doc.close()

    text = extract_text_from_pdf(pdf_bytes)
    assert "Page 1 content" in text
    assert "Page 2 content" in text


def test_extract_text_empty_pdf():
    doc = fitz.open()
    doc.new_page()
    pdf_bytes = doc.tobytes()
    doc.close()

    with pytest.raises(ValueError, match="no extractable text"):
        extract_text_from_pdf(pdf_bytes)


def test_extract_text_invalid_pdf():
    with pytest.raises(Exception):
        extract_text_from_pdf(b"not a pdf")
