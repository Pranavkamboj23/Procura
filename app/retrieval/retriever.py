
"""Integrated hybrid retrieval service for PROCURA."""

from app.ingestion.pipeline import IngestionResult
from app.retrieval.bm25 import BM25Retriever
from app.retrieval.embeddings import EmbeddingGenerator
from app.retrieval.hybrid_search import (
    HybridSearchResult,
    ReciprocalRankFusion,
)
from app.retrieval.reranker import FlashRankReranker
from app.retrieval.vector_store import QdrantVectorStore


class HybridRetriever:
    """Coordinate document indexing and hybrid evidence retrieval."""

    def __init__(
        self,
        embedding_generator: EmbeddingGenerator | None = None,
        vector_store: QdrantVectorStore | None = None,
        bm25_retriever: BM25Retriever | None = None,
        fusion: ReciprocalRankFusion | None = None,
        reranker: FlashRankReranker | None = None,
    ) -> None:
        """Initialize the hybrid retrieval components."""

        self._embeddings = (
            embedding_generator or EmbeddingGenerator()
        )
        self._vector_store = vector_store or QdrantVectorStore()
        self._bm25 = bm25_retriever or BM25Retriever()
        self._fusion = fusion or ReciprocalRankFusion()
        self._reranker = reranker or FlashRankReranker()

    def index_document(
        self,
        ingestion_result: IngestionResult,
    ) -> int:
        """Embed and index an ingested document in both retrieval systems."""

        metadata = ingestion_result.metadata
        chunks = ingestion_result.chunked_document.children

        if not chunks:
            return 0

        texts = [chunk.text for chunk in chunks]

        vectors = self._embeddings.embed_documents(texts)

        if len(vectors) != len(chunks):
            raise ValueError(
                "Embedding count does not match the number of chunks."
            )

        self._vector_store.upsert_chunks(
            chunks=chunks,
            vectors=vectors,
            metadata=metadata,
        )

        self._bm25.upsert_chunks(
            chunks=chunks,
            metadata=metadata,
        )

        return len(chunks)

    def restore_workspace(
        self,
        workspace_id: str,
    ) -> int:
        """Rebuild the in-memory BM25 index from persisted Qdrant payloads."""

        records = self._vector_store.get_workspace_chunks(
            workspace_id=workspace_id,
        )

        return self._bm25.restore_workspace(
            workspace_id=workspace_id,
            records=records,
        )

    def search(
        self,
        query: str,
        workspace_id: str,
        limit: int = 5,
        candidate_limit: int = 20,
        doc_roles: list[str] | None = None,
    ) -> list[HybridSearchResult]:
        """Perform dense and sparse retrieval, fusion and reranking."""

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        if not workspace_id.strip():
            raise ValueError("Workspace ID cannot be empty.")

        if limit <= 0:
            raise ValueError("Result limit must be positive.")

        if candidate_limit <= 0:
            raise ValueError("Candidate limit must be positive.")

        if candidate_limit < limit:
            raise ValueError(
                "Candidate limit must be greater than or equal to "
                "the result limit."
            )

        query_vector = self._embeddings.embed_query(query)

        dense_results = self._vector_store.search(
            query_vector=query_vector,
            workspace_id=workspace_id,
            limit=candidate_limit,
            doc_roles=doc_roles,
        )

        sparse_results = self._bm25.search(
            query=query,
            workspace_id=workspace_id,
            limit=candidate_limit,
            doc_roles=doc_roles,
        )

        fused_results = self._fusion.fuse(
            dense_results=dense_results,
            sparse_results=sparse_results,
            limit=candidate_limit,
        )

        if not fused_results:
            return []

        return self._reranker.rerank(
            query=query,
            results=fused_results,
            limit=limit,
        )

    def delete_workspace(self, workspace_id: str) -> None:
        """Delete a workspace from dense and sparse retrieval indexes."""

        if not workspace_id.strip():
            raise ValueError("Workspace ID cannot be empty.")

        self._vector_store.delete_workspace(workspace_id)
        self._bm25.delete_workspace(workspace_id)
