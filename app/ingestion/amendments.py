
"""Clause identity and corrigendum amendment models for PROCURA."""

from datetime import UTC, datetime
from enum import StrEnum

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)


class AmendmentType(StrEnum):
    """Supported types of tender clause amendments."""

    ADD = "add"
    REPLACE = "replace"
    MODIFY = "modify"
    DELETE = "delete"
    CLARIFY = "clarify"


class ClauseReference(BaseModel):
    """Identify a clause while preserving its document provenance."""

    model_config = ConfigDict(frozen=True)

    workspace_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    clause_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    page_numbers: tuple[int, ...] = Field(min_length=1)
    element_references: tuple[str, ...] = ()
    parent_references: tuple[str, ...] = ()

    @field_validator(
        "workspace_id",
        "document_id",
        "clause_id",
        "text",
    )
    @classmethod
    def validate_non_empty_strings(cls, value: str) -> str:
        """Reject empty or whitespace-only values."""

        cleaned = value.strip()

        if not cleaned:
            raise ValueError("Value cannot be empty or whitespace.")

        return cleaned

    @field_validator("page_numbers")
    @classmethod
    def validate_page_numbers(
        cls,
        value: tuple[int, ...],
    ) -> tuple[int, ...]:
        """Require unique positive page numbers."""

        if any(page <= 0 for page in value):
            raise ValueError("Page numbers must be positive.")

        if len(value) != len(set(value)):
            raise ValueError("Page numbers must be unique.")

        return tuple(sorted(value))


class ClauseAmendment(BaseModel):
    """An explicitly identified amendment to a tender clause."""

    model_config = ConfigDict(frozen=True)

    amendment_id: str = Field(min_length=1)
    workspace_id: str = Field(min_length=1)

    source_document_id: str = Field(min_length=1)
    target_document_id: str = Field(min_length=1)

    amendment_type: AmendmentType

    # The clause being amended. ADD may introduce a new clause
    # without targeting an existing clause.
    target_clause_id: str | None = None

    # Reference to the clause containing the amendment in the
    # corrigendum document.
    source_clause_id: str = Field(min_length=1)

    amended_text: str | None = None

    replacement_is_complete: bool = False

    source_page_numbers: tuple[int, ...] = Field(min_length=1)
    source_element_references: tuple[str, ...] = ()

    # Optional explicit chronology information.
    issued_at: datetime | None = None

    @field_validator(
        "amendment_id",
        "workspace_id",
        "source_document_id",
        "target_document_id",
        "source_clause_id",
    )
    @classmethod
    def validate_non_empty_strings(cls, value: str) -> str:
        """Reject empty or whitespace-only identifiers."""

        cleaned = value.strip()

        if not cleaned:
            raise ValueError("Value cannot be empty or whitespace.")

        return cleaned

    @field_validator("target_clause_id", "amended_text")
    @classmethod
    def validate_optional_strings(
        cls,
        value: str | None,
    ) -> str | None:
        """Normalize optional strings and reject blank values."""

        if value is None:
            return None

        cleaned = value.strip()

        if not cleaned:
            raise ValueError("Optional values cannot be whitespace only.")

        return cleaned

    @field_validator("source_page_numbers")
    @classmethod
    def validate_source_pages(
        cls,
        value: tuple[int, ...],
    ) -> tuple[int, ...]:
        """Require unique positive source page numbers."""

        if any(page <= 0 for page in value):
            raise ValueError("Page numbers must be positive.")

        if len(value) != len(set(value)):
            raise ValueError("Page numbers must be unique.")

        return tuple(sorted(value))

    @field_validator("issued_at")
    @classmethod
    def validate_issued_at(
        cls,
        value: datetime | None,
    ) -> datetime | None:
        """Require timezone-aware amendment dates."""

        if value is not None and (
            value.tzinfo is None or value.utcoffset() is None
        ):
            raise ValueError("issued_at must be timezone-aware.")

        if value is not None:
            return value.astimezone(UTC)

        return value

    @model_validator(mode="after")
    def validate_amendment_structure(self) -> "ClauseAmendment":
        """Validate fields according to the amendment operation."""

        if self.source_document_id == self.target_document_id:
            raise ValueError(
                "Source and target documents must be different."
            )

        if self.amendment_type == AmendmentType.ADD:
            if self.target_clause_id is not None:
                raise ValueError(
                    "ADD amendments cannot target an existing clause."
                )

            if not self.amended_text:
                raise ValueError(
                    "ADD amendments require amended_text."
                )

        else:
            if not self.target_clause_id:
                raise ValueError(
                    "This amendment type requires target_clause_id."
                )

            if self.amendment_type == AmendmentType.DELETE:
                if self.amended_text is not None:
                    raise ValueError(
                        "DELETE amendments cannot contain amended_text."
                    )

            elif not self.amended_text:
                raise ValueError(
                    f"{self.amendment_type.value.upper()} amendments "
                    "require amended_text."
                )

        return self
