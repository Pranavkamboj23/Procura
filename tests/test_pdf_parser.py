
"""Tests for the PROCURA Docling PDF parser."""

from types import SimpleNamespace

import pytest

from app.ingestion import parser as parser_module
from app.ingestion.parser import DoclingPDFParser, PDFParsingError


class FakeTextItem:
    """Simulate a Docling text element."""

    def __init__(self, text: str, page_numbers: list[int]) -> None:
        self.text = text
        self.prov = [
            SimpleNamespace(page_no=page_number)
            for page_number in page_numbers
        ]


class FakeTableItem:
    """Simulate a Docling table element."""

    def __init__(self, markdown: str, page_numbers: list[int]) -> None:
        self.markdown = markdown
        self.prov = [
            SimpleNamespace(page_no=page_number)
            for page_number in page_numbers
        ]

    def export_to_markdown(self, doc: object) -> str:
        return self.markdown


class FakeDocument:
    """Simulate a converted Docling document."""

    def __init__(self) -> None:
        self.pages = {1: object(), 2: object()}

    def iterate_items(self):
        yield FakeTextItem("Minimum annual turnover: 50 lakh.", [1]), 0
        yield FakeTableItem(
            "| Parameter | Requirement |\n|---|---|\n| Turnover | 50 lakh |",
            [2],
        ), 0

    def export_to_markdown(self) -> str:
        return "# Tender\n\nMinimum annual turnover: 50 lakh."


class FakeConverter:
    """Simulate the Docling document converter."""

    def __init__(self, document: FakeDocument) -> None:
        self.document = document

    def convert(self, path):
        return SimpleNamespace(
            status=parser_module.ConversionStatus.SUCCESS,
            document=self.document,
        )


def test_parser_rejects_missing_file(tmp_path, monkeypatch):
    """A missing PDF should raise PDFParsingError."""

    monkeypatch.setattr(
        parser_module,
        "DocumentConverter",
        lambda: FakeConverter(FakeDocument()),
    )

    parser = DoclingPDFParser()

    with pytest.raises(PDFParsingError, match="does not exist"):
        parser.parse(tmp_path / "missing.pdf")


def test_parser_rejects_non_pdf_file(tmp_path, monkeypatch):
    """A non-PDF file should be rejected."""

    monkeypatch.setattr(
        parser_module,
        "DocumentConverter",
        lambda: FakeConverter(FakeDocument()),
    )

    file_path = tmp_path / "document.txt"
    file_path.write_text("This is not a PDF.")

    parser = DoclingPDFParser()

    with pytest.raises(PDFParsingError, match="Unsupported file type"):
        parser.parse(file_path)


def test_parser_extracts_text_tables_and_page_references(
    tmp_path,
    monkeypatch,
):
    """The parser should extract text, tables and page provenance."""

    document = FakeDocument()

    monkeypatch.setattr(
        parser_module,
        "DocumentConverter",
        lambda: FakeConverter(document),
    )
    monkeypatch.setattr(parser_module, "TextItem", FakeTextItem)
    monkeypatch.setattr(parser_module, "TableItem", FakeTableItem)

    file_path = tmp_path / "sample_tender.pdf"
    file_path.write_bytes(b"fake PDF content")

    parser = DoclingPDFParser()
    result = parser.parse(file_path)

    assert result.filename == "sample_tender.pdf"
    assert result.page_count == 2
    assert "# Tender" in result.markdown

    assert len(result.elements) == 2

    text_element = result.elements[0]
    assert text_element.element_type == "text"
    assert text_element.text == "Minimum annual turnover: 50 lakh."
    assert text_element.page_numbers == (1,)

    table_element = result.elements[1]
    assert table_element.element_type == "table"
    assert "Turnover" in table_element.text
    assert table_element.page_numbers == (2,)
