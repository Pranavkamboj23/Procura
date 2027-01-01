
"""Tests for PROCURA clause amendment models."""

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from app.ingestion.amendments import (
    AmendmentType,
    ClauseAmendment,
    ClauseReference,
)


@pytest.fixture
def original_clause():
    """Create a sample original tender clause."""

    return ClauseReference(
        workspace_id="workspace-001",
        document_id="tender-001",
        clause_id="4.2",
        text="Minimum average annual turnover must be Rs 2.1 lakh.",
        page_numbers=(5,),
        element_references=("#/texts/36",),
        parent_references=("#/body",),
    )


@pytest.fixture
def replacement_amendment():
    """Create a sample replacement amendment."""

    return ClauseAmendment(
        amendment_id="amendment-001",
        workspace_id="workspace-001",
        source_document_id="corrigendum-001",
        target_document_id="tender-001",
        amendment_type=AmendmentType.REPLACE,
        target_clause_id="4.2",
        source_clause_id="2.1",
        amended_text="Minimum average annual turnover must be Rs 3 lakh.",
        source_page_numbers=(2,),
        source_element_references=("#/texts/12",),
        issued_at=datetime(2026, 12, 20, tzinfo=UTC),
    )


def test_clause_reference_creation(original_clause):
    assert original_clause.clause_id == "4.2"
    assert original_clause.page_numbers == (5,)
    assert original_clause.element_references == ("#/texts/36",)


def test_clause_reference_sorts_page_numbers():
    clause = ClauseReference(
        workspace_id="workspace-001",
        document_id="tender-001",
        clause_id="4.2",
        text="Eligibility requirement.",
        page_numbers=(8, 3, 5),
    )

    assert clause.page_numbers == (3, 5, 8)


def test_clause_reference_rejects_invalid_page_numbers():
    with pytest.raises(ValidationError):
        ClauseReference(
            workspace_id="workspace-001",
            document_id="tender-001",
            clause_id="4.2",
            text="Eligibility requirement.",
            page_numbers=(0,),
        )


def test_clause_reference_rejects_empty_text():
    with pytest.raises(ValidationError):
        ClauseReference(
            workspace_id="workspace-001",
            document_id="tender-001",
            clause_id="4.2",
            text="   ",
            page_numbers=(5,),
        )


def test_replacement_amendment_creation(replacement_amendment):
    assert replacement_amendment.amendment_type == AmendmentType.REPLACE
    assert replacement_amendment.target_clause_id == "4.2"
    assert replacement_amendment.source_clause_id == "2.1"
    assert "Rs 3 lakh" in replacement_amendment.amended_text


def test_add_amendment_does_not_require_target_clause():
    amendment = ClauseAmendment(
        amendment_id="amendment-002",
        workspace_id="workspace-001",
        source_document_id="corrigendum-001",
        target_document_id="tender-001",
        amendment_type=AmendmentType.ADD,
        source_clause_id="3.1",
        amended_text="A new eligibility requirement.",
        source_page_numbers=(3,),
    )

    assert amendment.target_clause_id is None
    assert amendment.amendment_type == AmendmentType.ADD


def test_delete_amendment_does_not_require_amended_text():
    amendment = ClauseAmendment(
        amendment_id="amendment-003",
        workspace_id="workspace-001",
        source_document_id="corrigendum-001",
        target_document_id="tender-001",
        amendment_type=AmendmentType.DELETE,
        target_clause_id="4.3",
        source_clause_id="3.2",
        source_page_numbers=(3,),
    )

    assert amendment.amended_text is None


def test_replace_amendment_requires_target_clause():
    with pytest.raises(ValidationError, match="target_clause_id"):
        ClauseAmendment(
            amendment_id="amendment-004",
            workspace_id="workspace-001",
            source_document_id="corrigendum-001",
            target_document_id="tender-001",
            amendment_type=AmendmentType.REPLACE,
            source_clause_id="2.1",
            amended_text="Revised requirement.",
            source_page_numbers=(2,),
        )


def test_replace_amendment_requires_amended_text():
    with pytest.raises(ValidationError, match="amended_text"):
        ClauseAmendment(
            amendment_id="amendment-005",
            workspace_id="workspace-001",
            source_document_id="corrigendum-001",
            target_document_id="tender-001",
            amendment_type=AmendmentType.REPLACE,
            target_clause_id="4.2",
            source_clause_id="2.1",
            source_page_numbers=(2,),
        )


def test_delete_amendment_rejects_amended_text():
    with pytest.raises(ValidationError, match="DELETE"):
        ClauseAmendment(
            amendment_id="amendment-006",
            workspace_id="workspace-001",
            source_document_id="corrigendum-001",
            target_document_id="tender-001",
            amendment_type=AmendmentType.DELETE,
            target_clause_id="4.2",
            source_clause_id="2.1",
            amended_text="Some replacement text.",
            source_page_numbers=(2,),
        )


def test_amendment_rejects_same_source_and_target_document():
    with pytest.raises(ValidationError, match="different"):
        ClauseAmendment(
            amendment_id="amendment-007",
            workspace_id="workspace-001",
            source_document_id="tender-001",
            target_document_id="tender-001",
            amendment_type=AmendmentType.REPLACE,
            target_clause_id="4.2",
            source_clause_id="2.1",
            amended_text="Revised requirement.",
            source_page_numbers=(2,),
        )


def test_amendment_rejects_naive_datetime():
    with pytest.raises(ValidationError, match="timezone-aware"):
        ClauseAmendment(
            amendment_id="amendment-008",
            workspace_id="workspace-001",
            source_document_id="corrigendum-001",
            target_document_id="tender-001",
            amendment_type=AmendmentType.REPLACE,
            target_clause_id="4.2",
            source_clause_id="2.1",
            amended_text="Revised requirement.",
            source_page_numbers=(2,),
            issued_at=datetime(2026, 12, 20),
        )


def test_amendment_normalizes_datetime_to_utc():
    amendment = ClauseAmendment(
        amendment_id="amendment-009",
        workspace_id="workspace-001",
        source_document_id="corrigendum-001",
        target_document_id="tender-001",
        amendment_type=AmendmentType.REPLACE,
        target_clause_id="4.2",
        source_clause_id="2.1",
        amended_text="Revised requirement.",
        source_page_numbers=(2,),
        issued_at=datetime.fromisoformat("2026-12-20T10:00:00+05:30"),
    )

    assert amendment.issued_at == datetime(
        2026, 12, 20, 4, 30, tzinfo=UTC
    )


def test_amendment_rejects_duplicate_source_pages():
    with pytest.raises(ValidationError, match="unique"):
        ClauseAmendment(
            amendment_id="amendment-010",
            workspace_id="workspace-001",
            source_document_id="corrigendum-001",
            target_document_id="tender-001",
            amendment_type=AmendmentType.REPLACE,
            target_clause_id="4.2",
            source_clause_id="2.1",
            amended_text="Revised requirement.",
            source_page_numbers=(2, 2),
        )


def test_models_are_immutable(original_clause):
    with pytest.raises(ValidationError):
        original_clause.clause_id = "5.1"
