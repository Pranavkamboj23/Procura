
"""Tests for PROCURA parent-child chunking."""

import pytest

from app.ingestion.chunker import ParentChildChunker
from app.ingestion.parser import ParsedDocument, ParsedElement


def create_document(elements):
    """Create a parsed document for testing."""

    return ParsedDocument(
        filename="sample_tender.pdf",
        page_count=3,
        markdown="Sample tender content",
        elements=tuple(elements),
    )


def test_chunker_creates_parent_and_child_chunks():
    """Every child should reference an existing parent."""

    document = create_document(
        [
            ParsedElement(
                element_type="text",
                text="Financial eligibility requirements.",
                page_numbers=(1,),
            ),
            ParsedElement(
                element_type="table",
                text="Turnover | 50 lakh",
                page_numbers=(2,),
            ),
        ]
    )

    chunker = ParentChildChunker(
        parent_max_chars=1000,
        child_max_chars=100,
        child_overlap=10,
    )

    result = chunker.chunk(document)

    assert len(result.parents) == 1
    assert len(result.children) == 2

    parent_ids = {parent.parent_id for parent in result.parents}

    for child in result.children:
        assert child.parent_id in parent_ids


def test_chunker_preserves_page_references():
    """Parent and child chunks should retain source pages."""

    document = create_document(
        [
            ParsedElement(
                element_type="text",
                text="Eligibility criteria.",
                page_numbers=(1,),
            ),
            ParsedElement(
                element_type="text",
                text="Financial requirements.",
                page_numbers=(2,),
            ),
        ]
    )

    result = ParentChildChunker().chunk(document)

    assert result.parents[0].page_numbers == (1, 2)
    assert result.children[0].page_numbers == (1,)
    assert result.children[1].page_numbers == (2,)


def test_chunker_splits_large_text():
    """Large elements should produce multiple child chunks."""

    document = create_document(
        [
            ParsedElement(
                element_type="text",
                text="A " * 100,
                page_numbers=(1,),
            )
        ]
    )

    chunker = ParentChildChunker(
        parent_max_chars=1000,
        child_max_chars=50,
        child_overlap=10,
    )

    result = chunker.chunk(document)

    assert len(result.parents) == 1
    assert len(result.children) > 1

    assert all(
        len(child.text) <= 50
        for child in result.children
    )


def test_chunker_preserves_table_type():
    """Table chunks should retain their original element type."""

    document = create_document(
        [
            ParsedElement(
                element_type="table",
                text="Item | Specification",
                page_numbers=(2,),
            )
        ]
    )

    result = ParentChildChunker().chunk(document)

    assert result.children[0].element_type == "table"


def test_chunker_handles_empty_document():
    """An empty document should produce no chunks."""

    document = create_document([])

    result = ParentChildChunker().chunk(document)

    assert result.parents == ()
    assert result.children == ()


def test_chunker_rejects_invalid_configuration():
    """Invalid chunk sizes and overlaps should be rejected."""

    with pytest.raises(ValueError):
        ParentChildChunker(child_max_chars=100, child_overlap=100)

    with pytest.raises(ValueError):
        ParentChildChunker(parent_max_chars=100, child_max_chars=200)
