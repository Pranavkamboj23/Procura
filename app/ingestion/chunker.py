
"""Parent-child chunking for PROCURA document ingestion."""

from dataclasses import dataclass
from uuid import uuid4

from app.ingestion.parser import ParsedDocument


@dataclass(frozen=True)
class ParentChunk:
    """A larger contextual passage containing child chunks."""

    parent_id: str
    text: str
    page_numbers: tuple[int, ...]


@dataclass(frozen=True)
class ChildChunk:
    """A smaller retrieval passage linked to its parent."""

    child_id: str
    parent_id: str
    text: str
    page_numbers: tuple[int, ...]
    element_type: str


@dataclass(frozen=True)
class ChunkedDocument:
    """Parent and child chunks generated from a parsed document."""

    parents: tuple[ParentChunk, ...]
    children: tuple[ChildChunk, ...]


class ParentChildChunker:
    """Generate contextual parent chunks and smaller child chunks."""

    def __init__(
        self,
        parent_max_chars: int = 3000,
        child_max_chars: int = 800,
        child_overlap: int = 100,
    ) -> None:
        """Configure chunk sizes and overlap."""

        if parent_max_chars <= 0:
            raise ValueError("Parent chunk size must be positive.")

        if child_max_chars <= 0:
            raise ValueError("Child chunk size must be positive.")

        if child_overlap < 0 or child_overlap >= child_max_chars:
            raise ValueError(
                "Child overlap must be non-negative and smaller than child size."
            )

        if parent_max_chars < child_max_chars:
            raise ValueError(
                "Parent chunk size must be greater than or equal to child size."
            )

        self.parent_max_chars = parent_max_chars
        self.child_max_chars = child_max_chars
        self.child_overlap = child_overlap

    def chunk(self, document: ParsedDocument) -> ChunkedDocument:
        """Create parent and child chunks from parsed document elements."""

        parents: list[ParentChunk] = []
        children: list[ChildChunk] = []

        current_elements = []
        current_length = 0

        for element in document.elements:
            text = element.text.strip()

            if not text:
                continue

            if (
                current_elements
                and current_length + len(text) > self.parent_max_chars
            ):
                parent, parent_children = self._create_parent(
                    current_elements
                )
                parents.append(parent)
                children.extend(parent_children)

                current_elements = []
                current_length = 0

            current_elements.append(element)
            current_length += len(text)

        if current_elements:
            parent, parent_children = self._create_parent(current_elements)
            parents.append(parent)
            children.extend(parent_children)

        return ChunkedDocument(
            parents=tuple(parents),
            children=tuple(children),
        )

    def _create_parent(self, elements) -> tuple[ParentChunk, list[ChildChunk]]:
        """Create one parent and its associated child chunks."""

        parent_id = str(uuid4())

        parent_text = "\n\n".join(
            element.text.strip() for element in elements
        )

        page_numbers = tuple(
            sorted(
                {
                    page
                    for element in elements
                    for page in element.page_numbers
                }
            )
        )

        parent = ParentChunk(
            parent_id=parent_id,
            text=parent_text,
            page_numbers=page_numbers,
        )

        children: list[ChildChunk] = []

        for element in elements:
            for text in self._split_text(element.text):
                children.append(
                    ChildChunk(
                        child_id=str(uuid4()),
                        parent_id=parent_id,
                        text=text,
                        page_numbers=element.page_numbers,
                        element_type=element.element_type,
                    )
                )

        return parent, children

    def _split_text(self, text: str) -> list[str]:
        """Split text into overlapping character-based chunks."""

        text = text.strip()

        if not text:
            return []

        chunks = []
        start = 0

        while start < len(text):
            end = min(start + self.child_max_chars, len(text))

            if end < len(text):
                boundary = text.rfind(" ", start, end)

                if boundary > start:
                    end = boundary

            chunk = text[start:end].strip()

            if chunk:
                chunks.append(chunk)

            if end >= len(text):
                break

            next_start = end - self.child_overlap

            if next_start <= start:
                next_start = end

            start = next_start

        return chunks
