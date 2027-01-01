
"""Tests for the integrated hybrid retriever."""

from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.ingestion.chunker import ChildChunk
from app.ingestion.metadata import DocumentMetadata, DocumentRole
from app.retrieval.hybrid_search import HybridSearchResult
from app.retrieval.retriever import HybridRetriever


class FakeEmbeddings:
    """Fake embedding generator for integration tests."""

    def embed_documents(self, texts):
        return [[0.1] * 384 for _ in texts]

    def embed_query(self, query):
        return [0.1] * 384


class FakeVectorStore:
    """Fake Qdrant store for integration tests."""

    def __init__(self):
        self.records = []
        self.upsert_calls = []
        self.search_calls = []
        self.deleted_workspaces = []

    def upsert_chunks(self, chunks, vectors, metadata):
        self.upsert_calls.append((chunks, vectors, metadata))

        for chunk in chunks:
            self.records.append(
                {
                    "child_id": chunk.child_id,
                    "parent_id": chunk.parent_id,
                    "text": chunk.text,
                    "workspace_id": metadata.workspace_id,
                    "document_id": metadata.document_id,
                    "filename": metadata.filename,
                    "doc_role": metadata.doc_role.value,
                    "page_numbers": list(chunk.page_numbers),
                    "element_type": chunk.element_type,
                }
            )

    def get_workspace_chunks(self, workspace_id):
        return [
            record
            for record in self.records
            if record["workspace_id"] == workspace_id
        ]

    def search(
        self,
        query_vector,
        workspace_id,
        limit=5,
        doc_roles=None,
    ):
        self.search_calls.append(
            {
                "workspace_id": workspace_id,
                "limit": limit,
                "doc_roles": doc_roles,
            }
        )
        return []

    def delete_workspace(self, workspace_id):
        self.deleted_workspaces.append(workspace_id)
        self.records = [
            record
            for record in self.records
            if record["workspace_id"] != workspace_id
        ]


class FakeReranker:
    """Fake reranker for integration tests."""

    def __init__(self):
        self.calls = []

    def rerank(self, query, results, limit=5):
        self.calls.append((query, results, limit))
        return results[:limit]


class FakeBM25:
    """Fake BM25 component that records calls."""

    def __init__(self):
        self.upsert_calls = []
        self.search_calls = []
        self.restore_calls = []
        self.deleted_workspaces = []

    def upsert_chunks(self, chunks, metadata):
        self.upsert_calls.append((chunks, metadata))
        return len(chunks)

    def search(
        self,
        query,
        workspace_id,
        limit=5,
        doc_roles=None,
    ):
        self.search_calls.append(
            {
                "query": query,
                "workspace_id": workspace_id,
                "limit": limit,
                "doc_roles": doc_roles,
            }
        )
        return []

    def restore_workspace(self, workspace_id, records):
        self.restore_calls.append((workspace_id, records))
        return len(records)

    def delete_workspace(self, workspace_id):
        self.deleted_workspaces.append(workspace_id)


def create_metadata(workspace_id="workspace-001"):
    """Create test document metadata."""

    return DocumentMetadata(
        workspace_id=workspace_id,
        document_id="document-001",
        filename="tender.pdf",
        doc_role=DocumentRole.TENDER,
        content_hash=f"sha256:{'a' * 64}",
        file_size_bytes=100,
    )


def create_chunk(text="Annual turnover requirement."):
    """Create a test child chunk."""

    return ChildChunk(
        child_id=str(uuid4()),
        parent_id=str(uuid4()),
        text=text,
        page_numbers=(2,),
        element_type="text",
    )


def create_ingestion_result(chunks=None):
    """Create a lightweight ingestion result."""

    if chunks is None:
        chunks = [create_chunk()]

    return SimpleNamespace(
        metadata=create_metadata(),
        chunked_document=SimpleNamespace(children=chunks),
    )


@pytest.fixture
def components():
    """Create fake retrieval components."""

    embeddings = FakeEmbeddings()
    vector_store = FakeVectorStore()
    bm25 = FakeBM25()
    reranker = FakeReranker()

    retriever = HybridRetriever(
        embedding_generator=embeddings,
        vector_store=vector_store,
        bm25_retriever=bm25,
        reranker=reranker,
    )

    return retriever, embeddings, vector_store, bm25, reranker


def test_index_document_indexes_both_retrieval_systems(components):
    """Document chunks should be indexed in Qdrant and BM25."""

    retriever, _, vector_store, bm25, _ = components

    ingestion = create_ingestion_result(
        [
            create_chunk("Annual turnover requirement."),
            create_chunk("Experience requirement."),
        ]
    )

    indexed = retriever.index_document(ingestion)

    assert indexed == 2
    assert len(vector_store.upsert_calls) == 1
    assert len(bm25.upsert_calls) == 1

    chunks, vectors, _ = vector_store.upsert_calls[0]

    assert len(chunks) == 2
    assert len(vectors) == 2


def test_index_document_handles_empty_chunks(components):
    """An empty document should not trigger indexing."""

    retriever, _, vector_store, bm25, _ = components

    indexed = retriever.index_document(
        create_ingestion_result([])
    )

    assert indexed == 0
    assert vector_store.upsert_calls == []
    assert bm25.upsert_calls == []


def test_index_document_rejects_embedding_count_mismatch(components):
    """Embedding count must match the chunk count."""

    retriever, _embeddings, _, _, _ = components

    class InvalidEmbeddings:
        def embed_documents(self, texts):
            return []

        def embed_query(self, query):
            return [0.1] * 384

    retriever = HybridRetriever(
        embedding_generator=InvalidEmbeddings(),
        vector_store=FakeVectorStore(),
        bm25_retriever=FakeBM25(),
        reranker=FakeReranker(),
    )

    with pytest.raises(ValueError, match="Embedding count"):
        retriever.index_document(create_ingestion_result())


def test_restore_workspace_loads_qdrant_payloads(components):
    """Workspace restoration should rebuild BM25 from Qdrant."""

    retriever, _, vector_store, bm25, _ = components

    vector_store.records.append(
        {
            "child_id": "child-001",
            "parent_id": "parent-001",
            "text": "Annual turnover requirement.",
            "workspace_id": "workspace-001",
            "document_id": "document-001",
            "filename": "tender.pdf",
            "doc_role": "tender",
            "page_numbers": [2],
            "element_type": "text",
        }
    )

    restored = retriever.restore_workspace("workspace-001")

    assert restored == 1
    assert len(bm25.restore_calls) == 1
    assert bm25.restore_calls[0][0] == "workspace-001"


def test_search_propagates_workspace_and_role_filters(components):
    """Both retrieval methods should receive identical filters."""

    retriever, _, vector_store, bm25, _ = components

    retriever.search(
        query="annual turnover",
        workspace_id="workspace-001",
        limit=3,
        candidate_limit=15,
        doc_roles=["tender"],
    )

    assert vector_store.search_calls[0] == {
        "workspace_id": "workspace-001",
        "limit": 15,
        "doc_roles": ["tender"],
    }

    assert bm25.search_calls[0] == {
        "query": "annual turnover",
        "workspace_id": "workspace-001",
        "limit": 15,
        "doc_roles": ["tender"],
    }


def test_search_returns_empty_when_no_candidates(components):
    """No reranking should occur when fusion has no candidates."""

    retriever, _, _, _, reranker = components

    results = retriever.search(
        query="annual turnover",
        workspace_id="workspace-001",
    )

    assert results == []
    assert reranker.calls == []


def test_search_reranks_fused_results(components):
    """Fused candidates should be passed to the reranker."""

    retriever, _, vector_store, bm25, reranker = components

    class FakeFusion:
        def fuse(self, dense_results, sparse_results, limit=10):
            return [
                HybridSearchResult(
                    child_id="child-001",
                    score=0.03,
                    dense_rank=1,
                    sparse_rank=None,
                    payload={"text": "Annual turnover requirement."},
                )
            ]

    retriever = HybridRetriever(
        embedding_generator=FakeEmbeddings(),
        vector_store=vector_store,
        bm25_retriever=bm25,
        fusion=FakeFusion(),
        reranker=reranker,
    )

    results = retriever.search(
        query="annual turnover",
        workspace_id="workspace-001",
        limit=1,
    )

    assert len(results) == 1
    assert results[0].child_id == "child-001"
    assert len(reranker.calls) == 1


@pytest.mark.parametrize(
    ("query", "workspace_id", "limit", "candidate_limit"),
    [
        (" ", "workspace-001", 5, 20),
        ("annual turnover", " ", 5, 20),
        ("annual turnover", "workspace-001", 0, 20),
        ("annual turnover", "workspace-001", 5, 0),
        ("annual turnover", "workspace-001", 5, 3),
    ],
)
def test_search_rejects_invalid_arguments(
    components,
    query,
    workspace_id,
    limit,
    candidate_limit,
):
    """Invalid search parameters should be rejected."""

    retriever, _, _, _, _ = components

    with pytest.raises(ValueError):
        retriever.search(
            query=query,
            workspace_id=workspace_id,
            limit=limit,
            candidate_limit=candidate_limit,
        )


def test_delete_workspace_removes_both_indexes(components):
    """Workspace deletion should reach Qdrant and BM25."""

    retriever, _, vector_store, bm25, _ = components

    retriever.delete_workspace("workspace-001")

    assert vector_store.deleted_workspaces == ["workspace-001"]
    assert bm25.deleted_workspaces == ["workspace-001"]


def test_delete_workspace_rejects_empty_id(components):
    """Workspace deletion requires a valid workspace identifier."""

    retriever, _, _, _, _ = components

    with pytest.raises(ValueError, match="Workspace ID"):
        retriever.delete_workspace(" ")
