
"""Tests for BM25 workspace restoration."""

import pytest

from app.retrieval.bm25 import (
    BM25RetrievalError,
    BM25Retriever,
)


def create_payload(
    child_id="child-001",
    workspace_id="workspace-001",
    text="Annual turnover must be at least 2 lakh rupees.",
):
    """Create a Qdrant-compatible chunk payload."""

    return {
        "child_id": child_id,
        "parent_id": "parent-001",
        "text": text,
        "workspace_id": workspace_id,
        "document_id": "document-001",
        "filename": "tender.pdf",
        "doc_role": "tender",
        "page_numbers": [3, 4],
        "element_type": "text",
    }


def test_restore_workspace_restores_records():
    """Persisted payloads should rebuild the BM25 index."""

    retriever = BM25Retriever()

    restored = retriever.restore_workspace(
        "workspace-001",
        [
            create_payload(
                text="Annual turnover must be at least 2 lakh rupees."
            ),
            create_payload(
                child_id="child-002",
                text="Experience in similar contracts is required.",
            ),
        ],
    )

    results = retriever.search(
        query="annual turnover",
        workspace_id="workspace-001",
    )

    assert restored == 2
    assert len(results) == 1
    assert results[0].child_id == "child-001"
    assert results[0].page_numbers == (3, 4)


def test_restore_workspace_replaces_existing_records():
    """Restoration should replace old records in the same workspace."""

    retriever = BM25Retriever()

    retriever.restore_workspace(
        "workspace-001",
        [create_payload(text="Old eligibility requirements.")],
    )

    retriever.restore_workspace(
        "workspace-001",
        [
            create_payload(
                text="New annual turnover requirements."
            )
        ],
    )

    assert len(retriever._records) == 1

    results = retriever.search(
        query="annual turnover",
        workspace_id="workspace-001",
    )

    assert len(results) == 1
    assert "New annual turnover" in results[0].text


def test_restore_workspace_preserves_other_workspaces():
    """Restoring one workspace must not affect another."""

    retriever = BM25Retriever()

    retriever.restore_workspace(
        "workspace-001",
        [create_payload()],
    )

    retriever.restore_workspace(
        "workspace-002",
        [
            create_payload(
                child_id="child-002",
                workspace_id="workspace-002",
                text="Barber business registration requirements.",
            )
        ],
    )

    retriever.restore_workspace(
        "workspace-001",
        [
            create_payload(
                text="Updated annual turnover requirements."
            )
        ],
    )

    results = retriever.search(
        query="barber business registration",
        workspace_id="workspace-002",
    )

    assert len(results) == 1
    assert results[0].workspace_id == "workspace-002"


def test_restore_workspace_rejects_cross_workspace_payload():
    """Payloads from another workspace must be rejected."""

    retriever = BM25Retriever()

    with pytest.raises(
        BM25RetrievalError,
        match="different workspace ID",
    ):
        retriever.restore_workspace(
            "workspace-001",
            [
                create_payload(
                    workspace_id="workspace-002"
                )
            ],
        )


def test_restore_workspace_rejects_missing_fields():
    """Incomplete persisted payloads must be rejected."""

    retriever = BM25Retriever()
    payload = create_payload()
    payload.pop("document_id")

    with pytest.raises(
        BM25RetrievalError,
        match="missing required fields",
    ):
        retriever.restore_workspace(
            "workspace-001",
            [payload],
        )


def test_restore_workspace_rejects_duplicate_child_ids():
    """Duplicate child IDs must be rejected."""

    retriever = BM25Retriever()
    payload = create_payload()

    with pytest.raises(
        BM25RetrievalError,
        match="Duplicate child ID",
    ):
        retriever.restore_workspace(
            "workspace-001",
            [payload, payload],
        )


def test_restore_workspace_rejects_invalid_page_numbers():
    """Page numbers must be positive integers."""

    retriever = BM25Retriever()
    payload = create_payload()
    payload["page_numbers"] = [0, 3]

    with pytest.raises(
        BM25RetrievalError,
        match="invalid page numbers",
    ):
        retriever.restore_workspace(
            "workspace-001",
            [payload],
        )


def test_restore_workspace_rejects_empty_workspace():
    """Workspace ID must not be empty."""

    retriever = BM25Retriever()

    with pytest.raises(ValueError, match="Workspace ID"):
        retriever.restore_workspace(" ", [])


def test_restore_workspace_empty_payload_clears_workspace():
    """Restoring an empty payload should clear that workspace index."""

    retriever = BM25Retriever()

    retriever.restore_workspace(
        "workspace-001",
        [create_payload()],
    )

    restored = retriever.restore_workspace(
        "workspace-001",
        [],
    )

    assert restored == 0
    assert retriever.search(
        "annual turnover",
        "workspace-001",
    ) == []
