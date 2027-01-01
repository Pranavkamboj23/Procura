"""Tests for PROCURA BM25 sparse retrieval."""

from uuid import uuid4

import pytest

from app.ingestion.chunker import ChildChunk
from app.ingestion.metadata import DocumentMetadata, DocumentRole
from app.retrieval.bm25 import BM25Retriever


@pytest.fixture
def retriever():
    """Create an isolated BM25 retriever."""

    return BM25Retriever()


def create_metadata(
    workspace_id="workspace-001",
    document_id="document-001",
    role=DocumentRole.TENDER,
):
    """Create test document metadata."""

    return DocumentMetadata(
        workspace_id=workspace_id,
        document_id=document_id,
        filename="tender.pdf",
        doc_role=role,
        content_hash=f"sha256:{'a' * 64}",
        file_size_bytes=100,
    )


def create_chunk(text):
    """Create a child chunk."""

    return ChildChunk(
        child_id=str(uuid4()),
        parent_id=str(uuid4()),
        text=text,
        page_numbers=(1,),
        element_type="text",
    )


def test_bm25_indexes_chunks(retriever):
    """Chunks should be indexed successfully."""

    chunk = create_chunk("Minimum annual turnover is 50 lakh.")

    count = retriever.upsert_chunks(
        [chunk],
        create_metadata(),
    )

    assert count == 1


def test_bm25_retrieves_relevant_chunks(retriever):
    """Keyword-relevant chunks should be retrieved."""

    relevant_chunk = create_chunk(
        "Minimum annual turnover requirement is 50 lakh."
    )
    irrelevant_chunk = create_chunk(
        "The contractor must provide painting services."
    )

    retriever.upsert_chunks(
        [relevant_chunk, irrelevant_chunk],
        create_metadata(),
    )

    results = retriever.search(
        query="annual turnover 50 lakh",
        workspace_id="workspace-001",
    )

    assert results
    assert results[0].child_id == relevant_chunk.child_id


def test_bm25_enforces_workspace_isolation(retriever):
    """Search must not return another workspace's chunks."""

    retriever.upsert_chunks(
        [create_chunk("Annual turnover requirement 50 lakh.")],
        create_metadata("workspace-001"),
    )

    retriever.upsert_chunks(
        [create_chunk("Annual turnover requirement 50 lakh.")],
        create_metadata("workspace-002"),
    )

    results = retriever.search(
        "annual turnover",
        workspace_id="workspace-001",
    )

    assert all(
        result.workspace_id == "workspace-001"
        for result in results
    )


def test_bm25_filters_by_document_role(retriever):
    """Search should support document-role filtering."""

    retriever.upsert_chunks(
        [create_chunk("Tender eligibility requirements.")],
        create_metadata(role=DocumentRole.TENDER),
    )

    financial_chunk = create_chunk(
        "Annual financial turnover requirement."
    )

    retriever.upsert_chunks(
        [financial_chunk],
        create_metadata(
            role=DocumentRole.FINANCIAL,
            document_id="document-002",
        ),
    )

    results = retriever.search(
        "annual financial turnover",
        workspace_id="workspace-001",
        doc_roles=["financial"],
    )

    assert results
    assert all(result.doc_role == "financial" for result in results)


def test_bm25_returns_empty_for_unknown_workspace(retriever):
    """Unknown workspaces should return no results."""

    retriever.upsert_chunks(
        [create_chunk("Annual turnover requirement.")],
        create_metadata(),
    )

    results = retriever.search(
        "annual turnover",
        workspace_id="workspace-unknown",
    )

    assert results == []


def test_bm25_returns_empty_for_empty_query(retriever):
    """An empty query should return no results."""

    results = retriever.search(
        "",
        workspace_id="workspace-001",
    )

    assert results == []


def test_bm25_rejects_empty_workspace(retriever):
    """Workspace ID must not be empty."""

    with pytest.raises(ValueError, match="Workspace ID"):
        retriever.search("turnover", workspace_id=" ")


def test_bm25_rejects_invalid_limit(retriever):
    """Search limit must be positive."""

    with pytest.raises(ValueError, match="limit"):
        retriever.search(
            "turnover",
            workspace_id="workspace-001",
            limit=0,
        )


def test_bm25_deletes_workspace(retriever):
    """Deleting a workspace should remove its indexed chunks."""

    retriever.upsert_chunks(
        [create_chunk("Annual turnover requirement 50 lakh.")],
        create_metadata("workspace-001"),
    )

    retriever.delete_workspace("workspace-001")

    results = retriever.search(
        "annual turnover",
        workspace_id="workspace-001",
    )

    assert results == []


def test_bm25_deletes_document(retriever):
    """Deleting a document should preserve other documents."""

    retriever.upsert_chunks(
        [create_chunk("Annual turnover requirement 50 lakh.")],
        create_metadata(document_id="document-001"),
    )

    remaining_chunk = create_chunk(
        "Annual turnover requirement 75 lakh."
    )

    retriever.upsert_chunks(
        [remaining_chunk],
        create_metadata(document_id="document-002"),
    )

    retriever.delete_document(
        workspace_id="workspace-001",
        document_id="document-001",
    )

    results = retriever.search(
        "annual turnover",
        workspace_id="workspace-001",
    )

    assert len(results) == 1
    assert results[0].child_id == remaining_chunk.child_id