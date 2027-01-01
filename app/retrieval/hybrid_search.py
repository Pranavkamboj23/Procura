"""Hybrid retrieval and Reciprocal Rank Fusion for PROCURA."""

from dataclasses import dataclass
from typing import Any

from qdrant_client.models import ScoredPoint

from app.retrieval.bm25 import BM25SearchResult


@dataclass(frozen=True)
class HybridSearchResult:
    """A document ranked by combined dense and sparse retrieval."""

    child_id: str
    score: float
    dense_rank: int | None
    sparse_rank: int | None
    payload: dict[str, Any]


class ReciprocalRankFusion:
    """Combine dense and sparse rankings using RRF."""

    def __init__(self, k: int = 60) -> None:
        """Initialize the fusion algorithm."""

        if k <= 0:
            raise ValueError("RRF constant k must be positive.")

        self.k = k

    def fuse(
        self,
        dense_results: list[ScoredPoint],
        sparse_results: list[BM25SearchResult],
        limit: int = 10,
    ) -> list[HybridSearchResult]:
        """Combine dense and sparse retrieval rankings."""

        if limit <= 0:
            raise ValueError("Result limit must be positive.")

        fused: dict[str, dict[str, Any]] = {}

        # Process dense retrieval rankings.
        seen_dense: set[str] = set()

        for rank, point in enumerate(dense_results, start=1):
            payload = dict(point.payload or {})
            child_id = payload.get("child_id", str(point.id))

            if child_id in seen_dense:
                continue

            seen_dense.add(child_id)

            entry = fused.setdefault(
                child_id,
                {
                    "score": 0.0,
                    "dense_rank": None,
                    "sparse_rank": None,
                    "payload": payload,
                },
            )

            entry["score"] += 1.0 / (self.k + rank)
            entry["dense_rank"] = rank

            if not entry["payload"]:
                entry["payload"] = payload

        # Process sparse retrieval rankings.
        seen_sparse: set[str] = set()

        for rank, result in enumerate(sparse_results, start=1):
            child_id = result.child_id

            if child_id in seen_sparse:
                continue

            seen_sparse.add(child_id)

            sparse_payload = {
                "child_id": result.child_id,
                "parent_id": result.parent_id,
                "text": result.text,
                "workspace_id": result.workspace_id,
                "document_id": result.document_id,
                "filename": result.filename,
                "doc_role": result.doc_role,
                "page_numbers": list(result.page_numbers),
                "element_type": result.element_type,
            }

            entry = fused.setdefault(
                child_id,
                {
                    "score": 0.0,
                    "dense_rank": None,
                    "sparse_rank": None,
                    "payload": sparse_payload,
                },
            )

            entry["score"] += 1.0 / (self.k + rank)
            entry["sparse_rank"] = rank

            if not entry["payload"]:
                entry["payload"] = sparse_payload

        results = [
            HybridSearchResult(
                child_id=child_id,
                score=entry["score"],
                dense_rank=entry["dense_rank"],
                sparse_rank=entry["sparse_rank"],
                payload=entry["payload"],
            )
            for child_id, entry in fused.items()
        ]

        results.sort(
            key=lambda result: (-result.score, result.child_id)
        )

        return results[:limit]