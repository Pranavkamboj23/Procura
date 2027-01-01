
"""Embedding generation using Sentence Transformers and BGE."""

from collections.abc import Sequence

from sentence_transformers import SentenceTransformer


class EmbeddingError(Exception):
    """Raised when embedding generation fails."""


class EmbeddingGenerator:
    """Generate normalized document and query embeddings."""

    MODEL_NAME = "BAAI/bge-small-en-v1.5"
    EMBEDDING_DIMENSION = 384
    QUERY_INSTRUCTION = (
        "Represent this sentence for searching relevant passages: "
    )

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        device: str | None = None,
    ) -> None:
        """Load the configured embedding model."""

        try:
            self._model = SentenceTransformer(
                model_name,
                device=device,
            )
            self._dimension = self._model.get_sentence_embedding_dimension()

            if self._dimension != self.EMBEDDING_DIMENSION:
                raise EmbeddingError(
                    f"Expected {self.EMBEDDING_DIMENSION} dimensions, "
                    f"received {self._dimension}."
                )

        except EmbeddingError:
            raise
        except Exception as exc:
            raise EmbeddingError(
                f"Failed to load embedding model '{model_name}': {exc}"
            ) from exc

    @property
    def dimension(self) -> int:
        """Return the embedding vector dimension."""

        return self._dimension

    def embed_documents(
        self,
        texts: Sequence[str],
        batch_size: int = 32,
    ) -> list[list[float]]:
        """Generate embeddings for document passages."""

        if batch_size <= 0:
            raise ValueError("Batch size must be positive.")

        if not texts:
            return []

        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("Document texts must be non-empty strings.")

        try:
            vectors = self._model.encode(
                list(texts),
                batch_size=batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )

            return vectors.tolist()

        except Exception as exc:
            raise EmbeddingError(
                f"Failed to generate document embeddings: {exc}"
            ) from exc

    def embed_query(self, query: str) -> list[float]:
        """Generate an embedding for a search query."""

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")

        try:
            vector = self._model.encode(
                self.QUERY_INSTRUCTION + query.strip(),
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )

            return vector.tolist()

        except Exception as exc:
            raise EmbeddingError(
                f"Failed to generate query embedding: {exc}"
            ) from exc
