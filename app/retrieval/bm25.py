
"""BM25 sparse retrieval for PROCURA."""

import re
from dataclasses import dataclass
from typing import Any, ClassVar

from rank_bm25 import BM25Okapi

from app.ingestion.chunker import ChildChunk
from app.ingestion.metadata import DocumentMetadata


class BM25RetrievalError(Exception):
    """Raised when a BM25 retrieval operation fails."""


@dataclass(frozen=True)
class BM25SearchResult:
    """A ranked BM25 search result with its evidence metadata."""

    child_id: str
    parent_id: str
    text: str
    workspace_id: str
    document_id: str
    filename: str
    doc_role: str
    page_numbers: tuple[int, ...]
    element_type: str
    score: float


class BM25Retriever:
    """Manage workspace-aware BM25 indexes for document chunks."""

    REQUIRED_PAYLOAD_FIELDS: ClassVar[set[str]] = {
        "child_id",
        "parent_id",
        "text",
        "workspace_id",
        "document_id",
        "filename",
        "doc_role",
        "page_numbers",
        "element_type",
    }

    def __init__(self) -> None:
        """Initialize an empty BM25 retriever."""

        self._records: dict[str, BM25SearchResult] = {}
        self._tokens: dict[str, list[str]] = {}
        self._indexes: dict[str, BM25Okapi] = {}

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """Convert text into normalized word and number tokens."""

        return re.findall(r"\w+", text.casefold())

    def _rebuild_workspace_index(self, workspace_id: str) -> None:
        """Rebuild the BM25 index for one workspace."""

        workspace_records = [
            record
            for record in self._records.values()
            if record.workspace_id == workspace_id
        ]

        if not workspace_records:
            self._indexes.pop(workspace_id, None)
            return

        corpus = [
            self._tokens[record.child_id]
            for record in workspace_records
        ]

        self._indexes[workspace_id] = BM25Okapi(corpus)

    def upsert_chunks(
        self,
        chunks: list[ChildChunk],
        metadata: DocumentMetadata,
    ) -> int:
        """Insert or replace child chunks in the workspace index."""

        affected_workspaces = {metadata.workspace_id}

        for chunk in chunks:
            existing = self._records.get(chunk.child_id)

            if existing is not None:
                affected_workspaces.add(existing.workspace_id)

            tokens = self._tokenize(chunk.text)

            self._records[chunk.child_id] = BM25SearchResult(
                child_id=chunk.child_id,
                parent_id=chunk.parent_id,
                text=chunk.text,
                workspace_id=metadata.workspace_id,
                document_id=metadata.document_id,
                filename=metadata.filename,
                doc_role=metadata.doc_role.value,
                page_numbers=chunk.page_numbers,
                element_type=chunk.element_type,
                score=0.0,
            )

            self._tokens[chunk.child_id] = tokens

        for workspace_id in affected_workspaces:
            self._rebuild_workspace_index(workspace_id)

        return len(chunks)

    def restore_workspace(
        self,
        workspace_id: str,
        records: list[dict[str, Any]],
    ) -> int:
        """Restore a workspace BM25 index from persisted chunk payloads."""

        if not workspace_id.strip():
            raise ValueError("Workspace ID cannot be empty.")

        restored_records: dict[str, BM25SearchResult] = {}
        restored_tokens: dict[str, list[str]] = {}

        try:
            for payload in records:
                if not isinstance(payload, dict):
                    raise BM25RetrievalError(
                        "Workspace payload must be a dictionary."
                    )

                missing_fields = (
                    self.REQUIRED_PAYLOAD_FIELDS - payload.keys()
                )

                if missing_fields:
                    raise BM25RetrievalError(
                        "Workspace payload is missing required fields: "
                        f"{sorted(missing_fields)}"
                    )

                record_workspace = payload["workspace_id"]

                if record_workspace != workspace_id:
                    raise BM25RetrievalError(
                        "Workspace payload contains a different workspace ID."
                    )

                child_id = payload["child_id"]
                parent_id = payload["parent_id"]
                text = payload["text"]
                page_numbers = payload["page_numbers"]

                if not all(
                    isinstance(value, str) and value.strip()
                    for value in (
                        child_id,
                        parent_id,
                        text,
                        payload["document_id"],
                        payload["filename"],
                        payload["doc_role"],
                        payload["element_type"],
                    )
                ):
                    raise BM25RetrievalError(
                        "Workspace payload contains invalid string fields."
                    )

                if (
                    not isinstance(page_numbers, list)
                    or not page_numbers
                    or any(
                        not isinstance(page, int)
                        or isinstance(page, bool)
                        or page <= 0
                        for page in page_numbers
                    )
                ):
                    raise BM25RetrievalError(
                        "Workspace payload contains invalid page numbers."
                    )

                if len(set(page_numbers)) != len(page_numbers):
                    raise BM25RetrievalError(
                        "Workspace payload contains duplicate page numbers."
                    )

                if child_id in restored_records:
                    raise BM25RetrievalError(
                        f"Duplicate child ID in workspace payload: {child_id}"
                    )

                restored_records[child_id] = BM25SearchResult(
                    child_id=child_id,
                    parent_id=parent_id,
                    text=text,
                    workspace_id=workspace_id,
                    document_id=payload["document_id"],
                    filename=payload["filename"],
                    doc_role=payload["doc_role"],
                    page_numbers=tuple(page_numbers),
                    element_type=payload["element_type"],
                    score=0.0,
                )

                restored_tokens[child_id] = self._tokenize(text)

        except BM25RetrievalError:
            raise
        except (TypeError, ValueError, KeyError) as exc:
            raise BM25RetrievalError(
                f"Failed to restore workspace records: {exc}"
            ) from exc

        # Replace only the requested workspace.
        self.delete_workspace(workspace_id)

        self._records.update(restored_records)
        self._tokens.update(restored_tokens)

        self._rebuild_workspace_index(workspace_id)

        return len(restored_records)

    def search(
        self,
        query: str,
        workspace_id: str,
        limit: int = 5,
        doc_roles: list[str] | None = None,
    ) -> list[BM25SearchResult]:
        """Retrieve keyword-relevant chunks within one workspace."""

        if not workspace_id.strip():
            raise ValueError("Workspace ID cannot be empty.")

        if limit <= 0:
            raise ValueError("Search limit must be positive.")

        query_tokens = self._tokenize(query)

        if not query_tokens:
            return []

        index = self._indexes.get(workspace_id)

        if index is None:
            return []

        workspace_records = [
            record
            for record in self._records.values()
            if record.workspace_id == workspace_id
        ]

        scores = index.get_scores(query_tokens)
        scored_results = []

        for record, score in zip(
            workspace_records,
            scores,
            strict=True,
        ):
            if doc_roles and record.doc_role not in doc_roles:
                continue

            score = float(score)

            if not set(query_tokens).intersection(
                self._tokens[record.child_id]
            ):
                continue

            scored_results.append(
                BM25SearchResult(
                    child_id=record.child_id,
                    parent_id=record.parent_id,
                    text=record.text,
                    workspace_id=record.workspace_id,
                    document_id=record.document_id,
                    filename=record.filename,
                    doc_role=record.doc_role,
                    page_numbers=record.page_numbers,
                    element_type=record.element_type,
                    score=score,
                )
            )

        scored_results.sort(
            key=lambda result: (-result.score, result.child_id)
        )

        return scored_results[:limit]

    def delete_workspace(self, workspace_id: str) -> None:
        """Remove all indexed chunks belonging to a workspace."""

        if not workspace_id.strip():
            raise ValueError("Workspace ID cannot be empty.")

        child_ids = [
            child_id
            for child_id, record in self._records.items()
            if record.workspace_id == workspace_id
        ]

        for child_id in child_ids:
            self._records.pop(child_id)
            self._tokens.pop(child_id)

        self._rebuild_workspace_index(workspace_id)

    def delete_document(
        self,
        workspace_id: str,
        document_id: str,
    ) -> None:
        """Remove one document from a workspace index."""

        if not workspace_id.strip() or not document_id.strip():
            raise ValueError("Workspace and document IDs are required.")

        child_ids = [
            child_id
            for child_id, record in self._records.items()
            if record.workspace_id == workspace_id
            and record.document_id == document_id
        ]

        for child_id in child_ids:
            self._records.pop(child_id)
            self._tokens.pop(child_id)

        self._rebuild_workspace_index(workspace_id)
