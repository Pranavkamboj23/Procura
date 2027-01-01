
"""Local Qdrant vector storage for PROCURA."""

from pathlib import Path
from uuid import UUID

from qdrant_client import QdrantClient, models

from app.ingestion.chunker import ChildChunk
from app.ingestion.metadata import DocumentMetadata


class VectorStoreError(Exception):
    """Raised when a vector storage operation fails."""


class QdrantVectorStore:
    """Manage document vectors and workspace-aware retrieval."""

    COLLECTION_NAME = "procura_documents"
    VECTOR_SIZE = 384

    def __init__(
        self,
        storage_path: str | Path = "qdrant_data",
        collection_name: str = COLLECTION_NAME,
    ) -> None:
        """Initialize local Qdrant storage."""

        self._storage_path = Path(storage_path)
        self._storage_path.mkdir(parents=True, exist_ok=True)

        self._collection_name = collection_name

        try:
            self._client = QdrantClient(
                path=str(self._storage_path.resolve())
            )
            self._ensure_collection()
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to initialize Qdrant: {exc}"
            ) from exc

    def _ensure_collection(self) -> None:
        """Create the collection if it does not already exist."""

        if not self._client.collection_exists(self._collection_name):
            self._client.create_collection(
                collection_name=self._collection_name,
                vectors_config=models.VectorParams(
                    size=self.VECTOR_SIZE,
                    distance=models.Distance.COSINE,
                ),
            )

    def upsert_chunks(
        self,
        chunks: list[ChildChunk],
        vectors: list[list[float]],
        metadata: DocumentMetadata,
    ) -> None:
        """Store child chunks and their corresponding embeddings."""

        if len(chunks) != len(vectors):
            raise ValueError(
                "The number of chunks must match the number of vectors."
            )

        points = []

        for chunk, vector in zip(chunks, vectors, strict=True):
            if len(vector) != self.VECTOR_SIZE:
                raise ValueError(
                    f"Expected {self.VECTOR_SIZE} vector dimensions, "
                    f"received {len(vector)}."
                )

            try:
                point_id = str(UUID(chunk.child_id))
            except ValueError as exc:
                raise ValueError(
                    f"Invalid child chunk UUID: {chunk.child_id}"
                ) from exc

            points.append(
                models.PointStruct(
                    id=point_id,
                    vector=vector,
                    payload={
                        "workspace_id": metadata.workspace_id,
                        "document_id": metadata.document_id,
                        "filename": metadata.filename,
                        "doc_role": metadata.doc_role.value,
                        "parent_id": chunk.parent_id,
                        "child_id": chunk.child_id,
                        "text": chunk.text,
                        "page_numbers": list(chunk.page_numbers),
                        "element_type": chunk.element_type,
                    },
                )
            )

        if points:
            try:
                self._client.upsert(
                    collection_name=self._collection_name,
                    points=points,
                )
            except Exception as exc:
                raise VectorStoreError(
                    f"Failed to store document chunks: {exc}"
                ) from exc

    def search(
        self,
        query_vector: list[float],
        workspace_id: str,
        limit: int = 5,
        doc_roles: list[str] | None = None,
    ) -> list[models.ScoredPoint]:
        """Search vectors within a mandatory workspace boundary."""

        if not workspace_id.strip():
            raise ValueError("Workspace ID cannot be empty.")

        if limit <= 0:
            raise ValueError("Search limit must be positive.")

        if len(query_vector) != self.VECTOR_SIZE:
            raise ValueError(
                f"Expected {self.VECTOR_SIZE} query dimensions."
            )

        conditions = [
            models.FieldCondition(
                key="workspace_id",
                match=models.MatchValue(value=workspace_id),
            )
        ]

        if doc_roles:
            conditions.append(
                models.FieldCondition(
                    key="doc_role",
                    match=models.MatchAny(any=doc_roles),
                )
            )

        try:
            result = self._client.query_points(
                collection_name=self._collection_name,
                query=query_vector,
                query_filter=models.Filter(must=conditions),
                limit=limit,
                with_payload=True,
            )

            return result.points

        except Exception as exc:
            raise VectorStoreError(
                f"Vector search failed: {exc}"
            ) from exc

    def delete_workspace(self, workspace_id: str) -> None:
        """Delete all indexed points belonging to a workspace."""

        if not workspace_id.strip():
            raise ValueError("Workspace ID cannot be empty.")

        try:
            self._client.delete(
                collection_name=self._collection_name,
                points_selector=models.FilterSelector(
                    filter=models.Filter(
                        must=[
                            models.FieldCondition(
                                key="workspace_id",
                                match=models.MatchValue(
                                    value=workspace_id
                                ),
                            )
                        ]
                    )
                ),
                wait=True,
            )
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to delete workspace vectors: {exc}"
            ) from exc



    def get_workspace_chunks(
        self,
        workspace_id: str,
        batch_size: int = 256,
    ) -> list[dict]:
        """Retrieve persisted chunk payloads for one workspace."""

        if not workspace_id.strip():
            raise ValueError("Workspace ID cannot be empty.")

        if batch_size <= 0:
            raise ValueError("Batch size must be positive.")

        workspace_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="workspace_id",
                    match=models.MatchValue(value=workspace_id),
                )
            ]
        )

        chunks = []
        offset = None

        try:
            while True:
                records, offset = self._client.scroll(
                    collection_name=self._collection_name,
                    scroll_filter=workspace_filter,
                    limit=batch_size,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                )

                for record in records:
                    chunks.append(dict(record.payload or {}))

                if offset is None:
                    break

            return chunks

        except Exception as exc:
            raise VectorStoreError(
                f"Failed to retrieve workspace chunks: {exc}"
            ) from exc




    def close(self) -> None:
        """Close the local Qdrant client."""

        self._client.close()
