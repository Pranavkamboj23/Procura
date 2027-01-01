
"""Unified document ingestion pipeline for PROCURA."""

from dataclasses import dataclass
from pathlib import Path

from app.ingestion.chunker import ChunkedDocument, ParentChildChunker
from app.ingestion.metadata import (
    DocumentMetadata,
    DocumentRole,
    create_document_metadata,
)
from app.ingestion.parser import DoclingPDFParser, ParsedDocument


@dataclass(frozen=True)
class IngestionResult:
    """Complete result of processing an uploaded document."""

    metadata: DocumentMetadata
    parsed_document: ParsedDocument
    chunked_document: ChunkedDocument


class DocumentIngestionPipeline:
    """Coordinate metadata creation, PDF parsing and chunking."""

    def __init__(
        self,
        parser: DoclingPDFParser | None = None,
        chunker: ParentChildChunker | None = None,
    ) -> None:
        """Initialize the ingestion components."""

        self._parser = parser or DoclingPDFParser()
        self._chunker = chunker or ParentChildChunker()

    def ingest(
        self,
        file_path: str | Path,
        workspace_id: str,
        doc_role: DocumentRole,
    ) -> IngestionResult:
        """Process a PDF and return its metadata, content and chunks."""

        metadata = create_document_metadata(
            file_path=file_path,
            workspace_id=workspace_id,
            doc_role=doc_role,
        )

        parsed_document = self._parser.parse(file_path)

        chunked_document = self._chunker.chunk(parsed_document)

        return IngestionResult(
            metadata=metadata,
            parsed_document=parsed_document,
            chunked_document=chunked_document,
        )
