
"""Real end-to-end integration test for PROCURA hybrid retrieval."""

from pathlib import Path

import pytest

from app.ingestion.metadata import DocumentRole
from app.ingestion.pipeline import DocumentIngestionPipeline
from app.retrieval.bm25 import BM25Retriever
from app.retrieval.embeddings import EmbeddingGenerator
from app.retrieval.hybrid_search import ReciprocalRankFusion
from app.retrieval.reranker import FlashRankReranker
from app.retrieval.retriever import HybridRetriever
from app.retrieval.vector_store import QdrantVectorStore

SAMPLE_PDF = Path("data/samples/sample_tender.pdf")

pytestmark = pytest.mark.skipif(
    not SAMPLE_PDF.exists(),
    reason="Real tender PDF is not available.",
)


def test_real_tender_hybrid_retrieval_and_persistence(tmp_path):
    """Validate ingestion, indexing, hybrid search and restoration."""

    workspace_id = "real-tender-integration"
    storage_path = tmp_path / "qdrant_data"

    ingestion_pipeline = DocumentIngestionPipeline()

    ingestion_result = ingestion_pipeline.ingest(
        file_path=SAMPLE_PDF,
        workspace_id=workspace_id,
        doc_role=DocumentRole.TENDER,
    )

    assert ingestion_result.chunked_document.children

    embeddings = EmbeddingGenerator()
    vector_store = QdrantVectorStore(storage_path=storage_path)
    bm25 = BM25Retriever()

    retriever = HybridRetriever(
        embedding_generator=embeddings,
        vector_store=vector_store,
        bm25_retriever=bm25,
        fusion=ReciprocalRankFusion(),
        reranker=FlashRankReranker(),
    )

    try:
        indexed_count = retriever.index_document(ingestion_result)

        assert indexed_count == len(
            ingestion_result.chunked_document.children
        )

        assert indexed_count > 0

        queries = [
            "average annual turnover requirement",
            "similar completed work experience",
        ]

        for query in queries:
            results = retriever.search(
                query=query,
                workspace_id=workspace_id,
                limit=5,
                candidate_limit=20,
                doc_roles=[DocumentRole.TENDER.value],
            )

            assert results, f"No results found for query: {query}"

            for result in results:
                payload = result.payload

                assert payload["workspace_id"] == workspace_id
                assert payload["doc_role"] == DocumentRole.TENDER.value
                assert payload["filename"] == SAMPLE_PDF.name
                assert payload["document_id"] == (
                    ingestion_result.metadata.document_id
                )
                assert payload["page_numbers"]
                assert all(
                    page >= 1
                    for page in payload["page_numbers"]
                )
                assert payload["text"].strip()

            print(f"\nQuery: {query}")

            for rank, result in enumerate(results, start=1):
                print(f"\nRank: {rank}")
                print(f"Score: {result.score:.6f}")
                print(f"Pages: {result.payload['page_numbers']}")
                print(f"Text: {result.payload['text'][:250]}")

        stored_chunks = vector_store.get_workspace_chunks(
            workspace_id=workspace_id,
        )

        assert len(stored_chunks) == indexed_count

    finally:
        vector_store.close()

    # Reopen Qdrant and rebuild the in-memory BM25 index.
    restored_vector_store = QdrantVectorStore(
        storage_path=storage_path,
    )

    restored_bm25 = BM25Retriever()

    try:
        restored_retriever = HybridRetriever(
            embedding_generator=embeddings,
            vector_store=restored_vector_store,
            bm25_retriever=restored_bm25,
            fusion=ReciprocalRankFusion(),
            reranker=FlashRankReranker(),
        )

        restored_count = restored_retriever.restore_workspace(
            workspace_id=workspace_id,
        )

        assert restored_count == indexed_count

        restored_results = restored_bm25.search(
            query="annual turnover",
            workspace_id=workspace_id,
            limit=5,
            doc_roles=[DocumentRole.TENDER.value],
        )

        assert restored_results

        assert all(
            result.workspace_id == workspace_id
            for result in restored_results
        )

        print(f"\nSuccessfully restored {restored_count} chunks.")
        print("Qdrant persistence: SUCCESS")
        print("BM25 restoration: SUCCESS")

    finally:
        restored_vector_store.close()
