"""FlashRank reranking for PROCURA."""

from pathlib import Path
from typing import Any

from flashrank import Ranker, RerankRequest

from app.retrieval.hybrid_search import HybridSearchResult


class RerankerError(Exception):
    """Raised when reranking fails."""


class FlashRankReranker:
    """Rerank hybrid retrieval results using FlashRank."""

    MODEL_NAME = "ms-marco-MiniLM-L-12-v2"

    def __init__(
        self,
        cache_dir: str | Path = "models/flashrank",
        ranker: Any | None = None,
    ) -> None:
        """Initialize FlashRank."""

        try:
            self._ranker = ranker or Ranker(
                model_name=self.MODEL_NAME,
                cache_dir=str(cache_dir),
                max_length=512,
            )
        except Exception as exc:
            raise RerankerError(
                f"Failed to initialize FlashRank: {exc}"
            ) from exc

    def rerank(
        self,
        query: str,
        results: list[HybridSearchResult],
        limit: int = 5,
    ) -> list[HybridSearchResult]:
        """Rerank hybrid results according to query relevance."""

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        if limit <= 0:
            raise ValueError("Result limit must be positive.")

        if not results:
            return []

        passages = [
            {
                "id": index,
                "text": result.payload.get("text", ""),
            }
            for index, result in enumerate(results)
        ]

        if any(not passage["text"].strip() for passage in passages):
            raise ValueError("Passage text cannot be empty.")

        try:
            request = RerankRequest(
                query=query,
                passages=passages,
            )

            ranked_passages = self._ranker.rerank(request)

            reranked = []

            for passage in ranked_passages:
                original_index = int(passage["id"])
                original = results[original_index]

                reranked.append(
                    HybridSearchResult(
                        child_id=original.child_id,
                        score=float(passage["score"]),
                        dense_rank=original.dense_rank,
                        sparse_rank=original.sparse_rank,
                        payload=original.payload,
                    )
                )

            return reranked[:limit]

        except (ValueError, IndexError, KeyError):
            raise
        except Exception as exc:
            raise RerankerError(
                f"Failed to rerank search results: {exc}"
            ) from exc