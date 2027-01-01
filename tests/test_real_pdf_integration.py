
"""Integration test using a real tender PDF and Docling."""

from pathlib import Path

import pytest

from app.ingestion.parser import DoclingPDFParser


SAMPLE_PDF = Path("data/samples/sample_tender.pdf")


@pytest.mark.skipif(
    not SAMPLE_PDF.exists(),
    reason="Real tender PDF is not available.",
)
def test_real_tender_pdf_parsing():
    """Verify Docling against an actual procurement tender."""

    parser = DoclingPDFParser()
    result = parser.parse(SAMPLE_PDF)

    assert result.filename == "sample_tender.pdf"
    assert result.page_count > 0
    assert result.markdown.strip()
    assert result.elements

    text_elements = [
        element
        for element in result.elements
        if element.element_type == "text"
    ]

    assert text_elements

    for element in result.elements:
        assert element.text.strip()

        for page_number in element.page_numbers:
            assert 1 <= page_number <= result.page_count

    print(f"\nPages extracted: {result.page_count}")
    print(f"Elements extracted: {len(result.elements)}")
    print(f"Text elements: {len(text_elements)}")
    print(
        "Table elements:",
        sum(
            element.element_type == "table"
            for element in result.elements
        ),
    )
