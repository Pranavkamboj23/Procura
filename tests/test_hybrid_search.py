"""Tests for PROCURA hybrid retrieval."""

from uuid import uuid4

import pytest
from qdrant_client.models import ScoredPoint

from app.retrieval.bm25 import BM25SearchResult
from app.retrieval.hybrid_search import ReciprocalRankFusion


def create_dense_result(
    child_id: str,
    score: float = 0.9,
) -> ScoredPoint:
    """Create a simulated Qdrant search result."""

    return ScoredPoint(
        id=child_id,
        version=1,
        score=score,
        payload={
            "child_id": child_id,
            "text": f"Dense result {child_id}",
            "workspace_id": "workspace-001",
            "doc_role": "tender",
        },
    )


def create_sparse_result(
    child_id: str,
    score: float = 1.0,
) -> BM25SearchResult:
    """Create a simulated BM25 search result."""

    return BM25SearchResult(
        child_id=child_id,
        parent_id=str(uuid4()),
        text=f"Sparse result {child_id}",
        workspace_id="workspace-001",
        document_id="document-001",
        filename="tender.pdf",
        doc_role="tender",
        page_numbers=(1,),
        element_type="text",
        score=score,
    )


@pytest.fixture
def fusion():
    """Create an RRF instance."""

    return ReciprocalRankFusion()


def test_rrf_combines_dense_and_sparse_results(fusion):
    """Results from both retrieval systems should be combined."""

    shared_id = str(uuid4())

    dense = [create_dense_result(shared_id)]
    sparse = [create_sparse_result(shared_id)]

    results = fusion.fuse(dense, sparse)

    assert len(results) == 1
    assert results[0].child_id == shared_id
    assert results[0].dense_rank == 1
    assert results[0].sparse_rank == 1


def test_rrf_rewards_results_found_by_both_systems(fusion):
    """A result ranked highly by both systems should score higher."""

    shared_id = str(uuid4())
    dense_only_id = str(uuid4())

    dense = [
        create_dense_result(shared_id),
        create_dense_result(dense_only_id),
    ]

    sparse = [
        create_sparse_result(shared_id),
    ]

    results = fusion.fuse(dense, sparse)

    assert results[0].child_id == shared_id
    assert results[0].score > results[1].score


def test_rrf_preserves_dense_only_results(fusion):
    """Dense-only results should remain in the fused ranking."""

    child_id = str(uuid4())

    results = fusion.fuse(
        [create_dense_result(child_id)],
        [],
    )

    assert len(results) == 1
    assert results[0].child_id == child_id
    assert results[0].dense_rank == 1
    assert results[0].sparse_rank is None


def test_rrf_preserves_sparse_only_results(fusion):
    """Sparse-only results should remain in the fused ranking."""

    child_id = str(uuid4())

    results = fusion.fuse(
        [],
        [create_sparse_result(child_id)],
    )

    assert len(results) == 1
    assert results[0].child_id == child_id
    assert results[0].dense_rank is None
    assert results[0].sparse_rank == 1


def test_rrf_sorts_results_by_fused_score(fusion):
    """Results should be ordered by descending RRF score."""

    shared_id = str(uuid4())
    dense_only_id = str(uuid4())

    results = fusion.fuse(
        [
            create_dense_result(shared_id),
            create_dense_result(dense_only_id),
        ],
        [
            create_sparse_result(shared_id),
        ],
    )

    assert results[0].child_id == shared_id
    assert results[0].score >= results[1].score


def test_rrf_respects_result_limit(fusion):
    """Fusion should return no more than the requested limit."""

    dense = [
        create_dense_result(str(uuid4()))
        for _ in range(5)
    ]

    results = fusion.fuse(dense, [], limit=2)

    assert len(results) == 2


def test_rrf_rejects_invalid_limit(fusion):
    """Result limit must be positive."""

    with pytest.raises(ValueError, match="limit"):
        fusion.fuse([], [], limit=0)


def test_rrf_rejects_invalid_constant():
    """RRF constant must be positive."""

    with pytest.raises(ValueError, match="constant"):
        ReciprocalRankFusion(k=0)


def test_rrf_returns_empty_for_empty_inputs(fusion):
    """Empty retrieval results should produce an empty ranking."""

    assert fusion.fuse([], []) == []


def test_rrf_deduplicates_repeated_results(fusion):
    """A chunk should only contribute once per retrieval system."""

    child_id = str(uuid4())

    results = fusion.fuse(
        [
            create_dense_result(child_id),
            create_dense_result(child_id),
        ],
        [
            create_sparse_result(child_id),
            create_sparse_result(child_id),
        ],
    )

    assert len(results) == 1
    assert results[0].dense_rank == 1
    assert results[0].sparse_rank == 1