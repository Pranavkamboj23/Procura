"""Tests for PROCURA FlashRank reranking."""

from uuid import uuid4

import pytest

from app.retrieval.hybrid_search import HybridSearchResult
from app.retrieval.reranker import (
    FlashRankReranker,
    RerankerError,
)


class FakeRanker:
    """Simulate FlashRank without downloading a model."""

    def rerank(self, request):
        """Return passages in relevance order."""

        ranked = []

        for rank, passage in enumerate(
            reversed(request.passages)
        ):
            ranked.append(
                {
                    "id": passage["id"],
                    "text": passage["text"],
                    "score": 0.9 - rank * 0.1,
                }
            )

        return ranked

@pytest.fixture
def reranker():
    """Create a reranker with a fake model."""

    return FlashRankReranker(ranker=FakeRanker())


def create_hybrid_result(text):
    """Create a sample hybrid search result."""

    return HybridSearchResult(
        child_id=str(uuid4()),
        score=0.03,
        dense_rank=1,
        sparse_rank=2,
        payload={"text": text},
    )


def test_reranker_reorders_results(reranker):
    """Results should be returned in FlashRank order."""

    first = create_hybrid_result("Painting services.")
    second = create_hybrid_result("Annual turnover requirements.")
    third = create_hybrid_result("GST registration.")

    results = reranker.rerank(
        query="Annual turnover requirements",
        results=[first, second, third],
    )

    assert results[0].child_id == third.child_id
    assert results[0].score > results[1].score


def test_reranker_preserves_original_metadata(reranker):
    """Original evidence metadata should remain intact."""

    original = create_hybrid_result("Tender eligibility requirements.")

    results = reranker.rerank(
        query="Tender eligibility",
        results=[original],
    )

    assert results[0].child_id == original.child_id
    assert results[0].payload == original.payload
    assert results[0].dense_rank == original.dense_rank
    assert results[0].sparse_rank == original.sparse_rank


def test_reranker_respects_result_limit(reranker):
    """Only the requested number of results should be returned."""

    results = [
        create_hybrid_result(f"Document {index}")
        for index in range(5)
    ]

    ranked = reranker.rerank(
        query="document",
        results=results,
        limit=2,
    )

    assert len(ranked) == 2


def test_reranker_returns_empty_for_empty_results(reranker):
    """Empty retrieval results should return an empty list."""

    assert reranker.rerank(
        query="turnover",
        results=[],
    ) == []


def test_reranker_rejects_empty_query(reranker):
    """Query must not be empty."""

    with pytest.raises(ValueError, match="Query"):
        reranker.rerank("", [])


def test_reranker_rejects_invalid_limit(reranker):
    """Result limit must be positive."""

    with pytest.raises(ValueError, match="limit"):
        reranker.rerank(
            query="turnover",
            results=[],
            limit=0,
        )


def test_reranker_rejects_empty_passage(reranker):
    """Passages must contain searchable text."""

    result = create_hybrid_result(" ")

    with pytest.raises(ValueError, match="Passage text"):
        reranker.rerank(
            query="turnover",
            results=[result],
        )


def test_reranker_wraps_initialization_errors():
    """Initialization failures should use RerankerError."""

    class BrokenRanker:
        def __init__(self, **kwargs):
            raise RuntimeError("Model unavailable")

    from unittest.mock import patch

    with patch(
        "app.retrieval.reranker.Ranker",
        BrokenRanker,
    ), pytest.raises(RerankerError, match="initialize"):
        FlashRankReranker()


def test_reranker_wraps_inference_errors():
    """Inference failures should use RerankerError."""

    class BrokenRanker:
        def rerank(self, request):
            raise RuntimeError("Inference failed")

    reranker = FlashRankReranker(ranker=BrokenRanker())

    with pytest.raises(RerankerError, match="rerank"):
        reranker.rerank(
            query="turnover",
            results=[
                create_hybrid_result("Annual turnover requirement.")
            ],
        )