"""PDF document parsing using IBM Docling."""

from dataclasses import dataclass
from pathlib import Path

from docling.datamodel.base_models import ConversionStatus
from docling.document_converter import DocumentConverter
from docling_core.types.doc import TableItem, TextItem


class PDFParsingError(Exception):
    """Raised when a PDF cannot be parsed."""


@dataclass(frozen=True)
class ParsedElement:
    """A text or table element extracted from a PDF."""

    element_type: str
    text: str
    page_numbers: tuple[int, ...]
    level: int | None = None
    label: str | None = None
    reference: str | None = None
    parent_reference: str | None = None
    index: int | None = None


@dataclass(frozen=True)
class ParsedDocument:
    """Structured output from PDF parsing."""

    filename: str
    page_count: int
    markdown: str
    elements: tuple[ParsedElement, ...]


class DoclingPDFParser:
    """Convert PDF documents into structured content using Docling."""

    def __init__(self) -> None:
        """Initialize the reusable Docling converter."""

        self._converter = DocumentConverter()

    def parse(self, file_path: str | Path) -> ParsedDocument:
        """Parse a PDF and preserve its available page provenance."""

        path = Path(file_path)

        if not path.exists():
            raise PDFParsingError(f"PDF file does not exist: {path}")

        if not path.is_file():
            raise PDFParsingError(f"Expected a file, received: {path}")

        if path.suffix.lower() != ".pdf":
            raise PDFParsingError(f"Unsupported file type: {path.suffix}")

        try:
            result = self._converter.convert(path)

            if result.status != ConversionStatus.SUCCESS:
                raise PDFParsingError(
                    f"Docling conversion failed with status: {result.status}"
                )

            document = result.document
            elements: list[ParsedElement] = []

            for item, level in document.iterate_items():

                page_numbers = tuple(
                    sorted(
                        {
                            provenance.page_no
                            for provenance in item.prov
                        }
                    )
                )

                # Preserve Docling structural references.
                reference = getattr(item, "self_ref", None)

                parent = getattr(item, "parent", None)

                parent_reference = (
                    getattr(parent, "cref", None)
                    if parent is not None
                    else None
                )

                raw_label = getattr(item, "label", None)

                label = (
                    getattr(raw_label, "value", str(raw_label))
                    if raw_label is not None
                    else None
                )

                # Extract numeric index from the Docling reference.
                index = None

                if reference:
                    last_segment = reference.rsplit("/", 1)[-1]

                    if last_segment.isdigit():
                        index = int(last_segment)

                # Extract text elements.
                if isinstance(item, TextItem):
                    text = item.text.strip()

                    if text:
                        elements.append(
                            ParsedElement(
                                element_type="text",
                                text=text,
                                page_numbers=page_numbers,
                                level=level,
                                label=label,
                                reference=reference,
                                parent_reference=parent_reference,
                                index=index,
                            )
                        )

                # Extract table elements.
                elif isinstance(item, TableItem):
                    table_markdown = (
                        item.export_to_markdown(doc=document).strip()
                    )

                    if table_markdown:
                        elements.append(
                            ParsedElement(
                                element_type="table",
                                text=table_markdown,
                                page_numbers=page_numbers,
                                level=level,
                                label=label,
                                reference=reference,
                                parent_reference=parent_reference,
                                index=index,
                            )
                        )

            return ParsedDocument(
                filename=path.name,
                page_count=len(document.pages),
                markdown=document.export_to_markdown(),
                elements=tuple(elements),
            )

        except PDFParsingError:
            raise

        except Exception as exc:
            raise PDFParsingError(
                f"Failed to parse PDF '{path.name}': {exc}"
            ) from exc