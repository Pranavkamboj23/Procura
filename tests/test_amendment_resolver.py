
"""Tests for PROCURA corrigendum amendment resolution."""

from datetime import UTC, datetime

import pytest

from app.ingestion.amendment_resolver import (
    ClauseResolutionStatus,
    CorrigendumResolver,
)
from app.ingestion.amendments import (
    AmendmentType,
    ClauseAmendment,
    ClauseReference,
)


@pytest.fixture
def original_clause() -> ClauseReference:
    return ClauseReference(
        workspace_id="workspace-1",
        document_id="tender-1",
        clause_id="eligibility-1",
        text="Minimum annual turnover must be Rs 2 lakh.",
        page_numbers=(5,),
        element_references=("#/texts/10",),
        parent_references=("#/groups/2",),
    )


def make_amendment(
    *,
    amendment_id: str = "amendment-1",
    amendment_type: AmendmentType = AmendmentType.REPLACE,
    workspace_id: str = "workspace-1",
    target_document_id: str = "tender-1",
    target_clause_id: str | None = "eligibility-1",
    amended_text: str | None = "Minimum annual turnover must be Rs 3 lakh.",
    replacement_is_complete: bool = True,
    issued_at: datetime | None = datetime(
        2026, 1, 10, tzinfo=UTC
    ),
    source_document_id: str = "corrigendum-1",
) -> ClauseAmendment:
    return ClauseAmendment(
        amendment_id=amendment_id,
        workspace_id=workspace_id,
        source_document_id=source_document_id,
        target_document_id=target_document_id,
        amendment_type=amendment_type,
        target_clause_id=target_clause_id,
        source_clause_id="corrigendum-clause-1",
        amended_text=amended_text,
        replacement_is_complete=replacement_is_complete,
        source_page_numbers=(2,),
        source_element_references=("#/texts/4",),
        issued_at=issued_at,
    )


def test_original_clause_remains_active_without_amendments(
    original_clause: ClauseReference,
) -> None:
    resolver = CorrigendumResolver()

    result = resolver.resolve_clause(original_clause, [])

    assert result.status == ClauseResolutionStatus.ACTIVE
    assert result.effective_text == original_clause.text
    assert result.effective_source_document_id == "tender-1"
    assert result.effective_page_numbers == (5,)
    assert result.applied_amendments == ()


def test_single_replacement_updates_effective_clause(
    original_clause: ClauseReference,
) -> None:
    resolver = CorrigendumResolver()
    amendment = make_amendment()

    result = resolver.resolve_clause(original_clause, [amendment])

    assert result.status == ClauseResolutionStatus.ACTIVE
    assert result.effective_text == (
        "Minimum annual turnover must be Rs 3 lakh."
    )
    assert result.effective_source_document_id == "corrigendum-1"
    assert result.effective_page_numbers == (2,)
    assert result.applied_amendments == (amendment,)


def test_multiple_amendments_are_applied_in_issue_date_order(
    original_clause: ClauseReference,
) -> None:
    resolver = CorrigendumResolver()

    first = make_amendment(
        amendment_id="amendment-1",
        amended_text="Minimum annual turnover must be Rs 3 lakh.",
        issued_at=datetime(2026, 1, 10, tzinfo=UTC),
        source_document_id="corrigendum-1",
    )

    second = make_amendment(
        amendment_id="amendment-2",
        amended_text="Minimum annual turnover must be Rs 4 lakh.",
        issued_at=datetime(2026, 1, 20, tzinfo=UTC),
        source_document_id="corrigendum-2",
    )

    result = resolver.resolve_clause(
        original_clause,
        [second, first],
    )

    assert result.status == ClauseResolutionStatus.ACTIVE
    assert result.effective_text == (
        "Minimum annual turnover must be Rs 4 lakh."
    )
    assert result.applied_amendments == (first, second)
    assert result.effective_source_document_id == "corrigendum-2"
    assert result.effective_page_numbers == (2,)


def test_delete_amendment_marks_clause_as_deleted(
    original_clause: ClauseReference,
) -> None:
    resolver = CorrigendumResolver()

    amendment = make_amendment(
        amendment_type=AmendmentType.DELETE,
        amended_text=None,
    )

    result = resolver.resolve_clause(original_clause, [amendment])

    assert result.status == ClauseResolutionStatus.DELETED
    assert result.effective_text is None
    assert result.effective_source_document_id == "corrigendum-1"
    assert result.applied_amendments == (amendment,)


def test_missing_dates_for_multiple_amendments_require_review(
    original_clause: ClauseReference,
) -> None:
    resolver = CorrigendumResolver()

    first = make_amendment(
        amendment_id="amendment-1",
        issued_at=None,
    )
    second = make_amendment(
        amendment_id="amendment-2",
        issued_at=None,
        source_document_id="corrigendum-2",
    )

    result = resolver.resolve_clause(
        original_clause,
        [first, second],
    )

    assert result.status == ClauseResolutionStatus.REVIEW
    assert result.effective_text is None
    assert result.review_reason is not None


def test_identical_issue_dates_require_review(
    original_clause: ClauseReference,
) -> None:
    resolver = CorrigendumResolver()
    issue_date = datetime(2026, 1, 10, tzinfo=UTC)

    first = make_amendment(
        amendment_id="amendment-1",
        issued_at=issue_date,
    )
    second = make_amendment(
        amendment_id="amendment-2",
        issued_at=issue_date,
        source_document_id="corrigendum-2",
    )

    result = resolver.resolve_clause(
        original_clause,
        [first, second],
    )

    assert result.status == ClauseResolutionStatus.REVIEW
    assert result.effective_text is None
    assert result.review_reason is not None


def test_cross_workspace_amendment_requires_review(
    original_clause: ClauseReference,
) -> None:
    resolver = CorrigendumResolver()

    amendment = make_amendment(
        workspace_id="workspace-2",
    )

    result = resolver.resolve_clause(original_clause, [amendment])

    assert result.status == ClauseResolutionStatus.REVIEW
    assert result.effective_text is None
    assert result.review_reason is not None


def test_unrelated_amendment_does_not_change_clause(
    original_clause: ClauseReference,
) -> None:
    resolver = CorrigendumResolver()

    amendment = make_amendment(
        target_clause_id="another-clause",
    )

    result = resolver.resolve_clause(original_clause, [amendment])

    assert result.status == ClauseResolutionStatus.ACTIVE
    assert result.effective_text == original_clause.text
    assert result.applied_amendments == ()


def test_original_clause_evidence_is_preserved_after_replacement(
    original_clause: ClauseReference,
) -> None:
    resolver = CorrigendumResolver()
    amendment = make_amendment()

    result = resolver.resolve_clause(original_clause, [amendment])

    assert result.original_clause == original_clause
    assert result.original_clause.text == (
        "Minimum annual turnover must be Rs 2 lakh."
    )
    assert result.original_clause.page_numbers == (5,)
    assert result.original_clause.element_references == ("#/texts/10",)

    assert result.effective_text == (
        "Minimum annual turnover must be Rs 3 lakh."
    )
    assert result.effective_page_numbers == (2,)


def test_add_amendment_creates_new_active_clause() -> None:
    resolver = CorrigendumResolver()

    amendment = make_amendment(
        amendment_id="addition-1",
        amendment_type=AmendmentType.ADD,
        target_clause_id=None,
        amended_text="Bidders must submit an additional declaration.",
    )

    results = resolver.resolve_additions(
        [amendment],
        workspace_id="workspace-1",
        target_document_id="tender-1",
    )

    assert len(results) == 1

    result = results[0]

    assert result.status == ClauseResolutionStatus.ACTIVE
    assert result.clause_id == amendment.source_clause_id
    assert result.effective_text == (
        "Bidders must submit an additional declaration."
    )
    assert result.original_clause is None
    assert result.applied_amendments == (amendment,)
    assert result.effective_source_document_id == "corrigendum-1"
    assert result.effective_page_numbers == (2,)


def test_add_amendment_respects_workspace_isolation() -> None:
    resolver = CorrigendumResolver()

    amendment = make_amendment(
        amendment_id="addition-1",
        amendment_type=AmendmentType.ADD,
        target_clause_id=None,
        workspace_id="workspace-2",
        amended_text="Additional eligibility requirement.",
    )

    results = resolver.resolve_additions(
        [amendment],
        workspace_id="workspace-1",
        target_document_id="tender-1",
    )

    assert results == ()


def test_review_result_preserves_conflicting_amendment_evidence(
    original_clause: ClauseReference,
) -> None:
    resolver = CorrigendumResolver()

    first = make_amendment(
        amendment_id="amendment-1",
        issued_at=None,
    )

    second = make_amendment(
        amendment_id="amendment-2",
        issued_at=None,
        source_document_id="corrigendum-2",
    )

    result = resolver.resolve_clause(
        original_clause,
        [first, second],
    )

    assert result.status == ClauseResolutionStatus.REVIEW
    assert result.effective_text is None
    assert result.original_clause == original_clause
    assert result.applied_amendments == (first, second)
    assert result.review_reason is not None


def test_incomplete_replacement_requires_review(
    original_clause: ClauseReference,
) -> None:
    resolver = CorrigendumResolver()

    amendment = make_amendment(
        replacement_is_complete=False,
        amended_text="Replace Rs 2 lakh with Rs 3 lakh.",
    )

    result = resolver.resolve_clause(original_clause, [amendment])

    assert result.status == ClauseResolutionStatus.REVIEW
    assert result.effective_text is None
    assert result.original_clause == original_clause
    assert result.applied_amendments == (amendment,)
    assert result.review_reason is not None
