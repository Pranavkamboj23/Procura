
"""Document metadata and identity management for PROCURA."""

import hashlib
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator


class DocumentRole(StrEnum):
    """Supported document roles within a PROCURA workspace."""

    TENDER = "tender"
    CORRIGENDUM = "corrigendum"
    FINANCIAL = "financial"
    DATASHEET = "datasheet"


class DocumentMetadata(BaseModel):
    """Validated metadata associated with an ingested document."""

    model_config = ConfigDict(frozen=True)

    workspace_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    filename: str = Field(min_length=1)
    doc_role: DocumentRole
    content_hash: str = Field(pattern=r"^sha256:[a-f0-9]{64}$")
    file_size_bytes: int = Field(ge=0)

    @field_validator("workspace_id", "document_id", "filename")
    @classmethod
    def validate_non_empty_strings(cls, value: str) -> str:
        """Reject values containing only whitespace."""

        cleaned = value.strip()

        if not cleaned:
            raise ValueError("Value cannot be empty or whitespace.")

        return cleaned


def calculate_file_hash(file_path: str | Path) -> str:
    """Calculate a SHA-256 hash without loading the entire file into memory."""

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Document does not exist: {path}")

    if not path.is_file():
        raise ValueError(f"Expected a file, received: {path}")

    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return f"sha256:{digest.hexdigest()}"


def create_document_metadata(
    file_path: str | Path,
    workspace_id: str,
    doc_role: DocumentRole,
) -> DocumentMetadata:
    """Create validated metadata for a document."""

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Document does not exist: {path}")

    if not path.is_file():
        raise ValueError(f"Expected a file, received: {path}")

    content_hash = calculate_file_hash(path)
    document_id = content_hash.removeprefix("sha256:")

    return DocumentMetadata(
        workspace_id=workspace_id,
        document_id=document_id,
        filename=path.name,
        doc_role=doc_role,
        content_hash=content_hash,
        file_size_bytes=path.stat().st_size,
    )
