
"""Tests for PROCURA document metadata."""

import hashlib

import pytest
from pydantic import ValidationError

from app.ingestion.metadata import (
    DocumentMetadata,
    DocumentRole,
    calculate_file_hash,
    create_document_metadata,
)


def test_create_document_metadata(tmp_path):
    """Metadata should contain the correct document information."""

    file_path = tmp_path / "tender.pdf"
    content = b"Sample tender document."
    file_path.write_bytes(content)

    metadata = create_document_metadata(
        file_path=file_path,
        workspace_id="workspace-001",
        doc_role=DocumentRole.TENDER,
    )

    expected_hash = hashlib.sha256(content).hexdigest()

    assert metadata.workspace_id == "workspace-001"
    assert metadata.filename == "tender.pdf"
    assert metadata.doc_role == DocumentRole.TENDER
    assert metadata.document_id == expected_hash
    assert metadata.content_hash == f"sha256:{expected_hash}"
    assert metadata.file_size_bytes == len(content)


def test_calculate_file_hash(tmp_path):
    """File hashing should produce the correct SHA-256 digest."""

    file_path = tmp_path / "document.pdf"
    content = b"PROCURA document hashing test."
    file_path.write_bytes(content)

    result = calculate_file_hash(file_path)

    assert result == f"sha256:{hashlib.sha256(content).hexdigest()}"


def test_metadata_rejects_empty_workspace_id():
    """Workspace identifiers must not be empty."""

    with pytest.raises(ValidationError):
        DocumentMetadata(
            workspace_id="   ",
            document_id="document-001",
            filename="tender.pdf",
            doc_role=DocumentRole.TENDER,
            content_hash=f"sha256:{'a' * 64}",
            file_size_bytes=100,
        )


def test_metadata_is_immutable(tmp_path):
    """Created metadata should not be modified."""

    file_path = tmp_path / "tender.pdf"
    file_path.write_bytes(b"Sample")

    metadata = create_document_metadata(
        file_path,
        "workspace-001",
        DocumentRole.TENDER,
    )

    with pytest.raises(ValidationError):
        metadata.workspace_id = "workspace-002"


def test_metadata_rejects_missing_file(tmp_path):
    """A missing document should raise FileNotFoundError."""

    with pytest.raises(FileNotFoundError):
        create_document_metadata(
            tmp_path / "missing.pdf",
            "workspace-001",
            DocumentRole.TENDER,
        )
