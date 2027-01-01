
"""Tests for PROCURA Qdrant vector storage."""

from uuid import uuid4

import pytest

from app.ingestion.chunker import ChildChunk
from app.ingestion.metadata import DocumentMetadata, DocumentRole
from app.retrieval.vector_store import QdrantVectorStore


@pytest.fixture
def store(tmp_path):
    """Create an isolated local Qdrant store for each test."""

    instance = QdrantVectorStore(
        storage_path=tmp_path / "qdrant"
    )

    yield instance
    instance.close()


def create_metadata(
    workspace_id="workspace-001",
    role=DocumentRole.TENDER,
):
    """Create test document metadata."""

    return DocumentMetadata(
        workspace_id=workspace_id,
        document_id="document-001",
        filename="tender.pdf",
        doc_role=role,
        content_hash=f"sha256:{'a' * 64}",
        file_size_bytes=100,
    )


def create_chunk(text="Tender eligibility requirements."):
    """Create a test child chunk."""

    return ChildChunk(
        child_id=str(uuid4()),
        parent_id=str(uuid4()),
        text=text,
        page_numbers=(1,),
        element_type="text",
    )


def create_vector(value=0.1):
    """Create a valid 384-dimensional vector."""

    return [value] * 384


def test_vector_store_initializes_collection(store):
    """The Qdrant collection should be created."""

    assert store._client.collection_exists(
        store._collection_name
    )


def test_vector_store_inserts_chunks(store):
    """Chunks and vectors should be stored successfully."""

    chunk = create_chunk()

    store.upsert_chunks(
        chunks=[chunk],
        vectors=[create_vector()],
        metadata=create_metadata(),
    )

    results = store.search(
        query_vector=create_vector(),
        workspace_id="workspace-001",
    )

    assert len(results) == 1
    assert results[0].payload["text"] == chunk.text
    assert results[0].payload["page_numbers"] == [1]


def test_vector_store_filters_by_workspace(store):
    """Search results must remain inside the requested workspace."""

    store.upsert_chunks(
        [create_chunk("Workspace one")],
        [create_vector()],
        create_metadata("workspace-001"),
    )

    store.upsert_chunks(
        [create_chunk("Workspace two")],
        [create_vector()],
        create_metadata("workspace-002"),
    )

    results = store.search(
        create_vector(),
        workspace_id="workspace-001",
    )

    assert len(results) == 1
    assert results[0].payload["workspace_id"] == "workspace-001"


def test_vector_store_filters_by_document_role(store):
    """Optional role filtering should restrict search results."""

    store.upsert_chunks(
        [create_chunk("Tender requirement")],
        [create_vector()],
        create_metadata(role=DocumentRole.TENDER),
    )

    store.upsert_chunks(
        [create_chunk("Financial information")],
        [create_vector()],
        create_metadata(
            role=DocumentRole.FINANCIAL
        ),
    )

    results = store.search(
        create_vector(),
        workspace_id="workspace-001",
        doc_roles=["financial"],
    )

    assert len(results) == 1
    assert results[0].payload["doc_role"] == "financial"


def test_vector_store_rejects_mismatched_counts(store):
    """Chunk and vector counts must match."""

    with pytest.raises(ValueError, match="number of chunks"):
        store.upsert_chunks(
            [create_chunk()],
            [],
            create_metadata(),
        )


def test_vector_store_rejects_invalid_vector_dimensions(store):
    """Incorrect vector dimensions must be rejected."""

    with pytest.raises(ValueError, match="dimensions"):
        store.upsert_chunks(
            [create_chunk()],
            [[0.1, 0.2]],
            create_metadata(),
        )


def test_vector_store_rejects_empty_workspace(store):
    """Search must require a workspace identifier."""

    with pytest.raises(ValueError, match="Workspace ID"):
        store.search(create_vector(), workspace_id=" ")


def test_vector_store_deletes_workspace(store):
    """Deleting one workspace must preserve other workspaces."""

    store.upsert_chunks(
        [create_chunk("Workspace one")],
        [create_vector()],
        create_metadata("workspace-001"),
    )

    store.upsert_chunks(
        [create_chunk("Workspace two")],
        [create_vector()],
        create_metadata("workspace-002"),
    )

    store.delete_workspace("workspace-001")

    results = store.search(
        create_vector(),
        workspace_id="workspace-002",
    )

    assert len(results) == 1

    deleted_results = store.search(
        create_vector(),
        workspace_id="workspace-001",
    )

    assert deleted_results == []

def test_vector_store_persists_data_after_reopening(tmp_path):
    """Stored vectors should survive closing and reopening Qdrant."""

    storage_path = tmp_path / "persistent_qdrant"
    vector = create_vector()

    first_store = QdrantVectorStore(
        storage_path=storage_path
    )

    first_store.upsert_chunks(
        chunks=[create_chunk("Persistent tender requirement")],
        vectors=[vector],
        metadata=create_metadata(),
    )

    first_store.close()

    second_store = QdrantVectorStore(
        storage_path=storage_path
    )

    try:
        results = second_store.search(
            query_vector=vector,
            workspace_id="workspace-001",
        )

        assert len(results) == 1
        assert (
            results[0].payload["text"]
            == "Persistent tender requirement"
        )
    finally:
        second_store.close()

def test_get_workspace_chunks_returns_empty_list(store):
    """An empty workspace should return no stored chunks."""

    results = store.get_workspace_chunks("workspace-empty")

    assert results == []


def test_get_workspace_chunks_filters_by_workspace(store):
    """Only chunks from the requested workspace should be returned."""

    store.upsert_chunks(
        chunks=[
            create_chunk("Workspace one chunk"),
            create_chunk("Another workspace one chunk"),
        ],
        vectors=[
            create_vector(0.1),
            create_vector(0.2),
        ],
        metadata=create_metadata("workspace-001"),
    )

    store.upsert_chunks(
        chunks=[create_chunk("Workspace two chunk")],
        vectors=[create_vector(0.3)],
        metadata=create_metadata("workspace-002"),
    )

    results = store.get_workspace_chunks("workspace-001")

    assert len(results) == 2
    assert all(
        record["workspace_id"] == "workspace-001"
        for record in results
    )


def test_get_workspace_chunks_handles_pagination(store):
    """All chunks should be retrieved across multiple scroll batches."""

    chunks = [
        create_chunk(f"Tender requirement {index}")
        for index in range(5)
    ]

    store.upsert_chunks(
        chunks=chunks,
        vectors=[
            create_vector(0.1 + index * 0.01)
            for index in range(5)
        ],
        metadata=create_metadata("workspace-001"),
    )

    results = store.get_workspace_chunks(
        workspace_id="workspace-001",
        batch_size=2,
    )

    assert len(results) == 5

    retrieved_texts = {
        record["text"]
        for record in results
    }

    expected_texts = {
        chunk.text
        for chunk in chunks
    }

    assert retrieved_texts == expected_texts