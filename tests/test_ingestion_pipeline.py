
"""Tests for the PROCURA document ingestion pipeline."""

from app.ingestion.chunker import ParentChildChunker
from app.ingestion.metadata import DocumentRole
from app.ingestion.parser import ParsedDocument, ParsedElement
from app.ingestion.pipeline import DocumentIngestionPipeline


class FakeParser:
    """Provide predictable parsed content for pipeline tests."""

    def parse(self, file_path):
        return ParsedDocument(
            filename="sample_tender.pdf",
            page_count=2,
            markdown="Sample tender content",
            elements=(
                ParsedElement(
                    element_type="text",
                    text="Minimum turnover requirement is 50 lakh.",
                    page_numbers=(1,),
                ),
                ParsedElement(
                    element_type="table",
                    text="Requirement | Value\nTurnover | 50 lakh",
                    page_numbers=(2,),
                ),
            ),
        )


def test_pipeline_processes_document(tmp_path):
    """The pipeline should return metadata, parsed content and chunks."""

    file_path = tmp_path / "sample_tender.pdf"
    file_path.write_bytes(b"Sample PDF content")

    pipeline = DocumentIngestionPipeline(
        parser=FakeParser(),
        chunker=ParentChildChunker(),
    )

    result = pipeline.ingest(
        file_path=file_path,
        workspace_id="workspace-001",
        doc_role=DocumentRole.TENDER,
    )

    assert result.metadata.workspace_id == "workspace-001"
    assert result.metadata.filename == "sample_tender.pdf"
    assert result.metadata.doc_role == DocumentRole.TENDER

    assert result.parsed_document.page_count == 2
    assert len(result.parsed_document.elements) == 2

    assert len(result.chunked_document.parents) == 1
    assert len(result.chunked_document.children) == 2


def test_pipeline_preserves_page_provenance(tmp_path):
    """The pipeline should preserve page references through chunking."""

    file_path = tmp_path / "sample_tender.pdf"
    file_path.write_bytes(b"Sample PDF content")

    pipeline = DocumentIngestionPipeline(parser=FakeParser())

    result = pipeline.ingest(
        file_path=file_path,
        workspace_id="workspace-001",
        doc_role=DocumentRole.TENDER,
    )

    children = result.chunked_document.children

    assert children[0].page_numbers == (1,)
    assert children[1].page_numbers == (2,)


def test_pipeline_supports_different_document_roles(tmp_path):
    """The pipeline should retain the supplied document role."""

    file_path = tmp_path / "company_report.pdf"
    file_path.write_bytes(b"Company financial report")

    pipeline = DocumentIngestionPipeline(parser=FakeParser())

    result = pipeline.ingest(
        file_path=file_path,
        workspace_id="workspace-002",
        doc_role=DocumentRole.FINANCIAL,
    )

    assert result.metadata.doc_role == DocumentRole.FINANCIAL
    assert result.metadata.workspace_id == "workspace-002"
