
"""Resolve explicit corrigendum amendments while preserving evidence."""

from dataclasses import dataclass
from enum import StrEnum

from app.ingestion.amendments import (
    AmendmentType,
    ClauseAmendment,
    ClauseReference,
)


class ClauseResolutionStatus(StrEnum):
    """Possible outcomes of clause amendment resolution."""

    ACTIVE = "active"
    DELETED = "deleted"
    REVIEW = "review"


@dataclass(frozen=True)
class ResolvedClause:
    """Effective clause with original and amendment provenance."""

    clause_id: str
    workspace_id: str
    target_document_id: str
    effective_text: str | None
    status: ClauseResolutionStatus
    original_clause: ClauseReference | None
    applied_amendments: tuple[ClauseAmendment, ...]
    effective_source_document_id: str
    effective_page_numbers: tuple[int, ...]
    review_reason: str | None = None


class CorrigendumResolver:
    """Resolve explicit amendments without losing original evidence."""

    REPLACEMENT_TYPES = frozenset(
        {
            AmendmentType.REPLACE,
            AmendmentType.MODIFY,
            AmendmentType.CLARIFY,
        }
    )

    def resolve_clause(
        self,
        original_clause: ClauseReference,
        amendments: list[ClauseAmendment],
    ) -> ResolvedClause:
        """Resolve amendments targeting an existing tender clause."""

        applicable = [
            amendment
            for amendment in amendments
            if amendment.amendment_type != AmendmentType.ADD
            and amendment.target_clause_id == original_clause.clause_id
            and amendment.target_document_id == original_clause.document_id
            and amendment.workspace_id == original_clause.workspace_id
        ]

        mismatched = [
            amendment
            for amendment in amendments
            if amendment.amendment_type != AmendmentType.ADD
            and amendment.target_clause_id == original_clause.clause_id
            and amendment.target_document_id == original_clause.document_id
            and amendment.workspace_id != original_clause.workspace_id
        ]

        if mismatched:
            return self._review_result(
                original_clause,
                (
                    "An amendment targeting this clause belongs "
                    "to another workspace."
                ),
                tuple(mismatched),
            )

        if not applicable:
            return self._original_result(original_clause)

        if len(applicable) == 1:
            ordered = applicable
        else:
            if any(item.issued_at is None for item in applicable):
                return self._review_result(
                    original_clause,
                    (
                        "Multiple amendments exist but one or more "
                        "issue dates are missing."
                    ),
                    tuple(applicable),
                )

            timestamps = [item.issued_at for item in applicable]

            if len(timestamps) != len(set(timestamps)):
                return self._review_result(
                    original_clause,
                    "Multiple amendments have identical issue dates.",
                    tuple(applicable),
                )

            ordered = sorted(
                applicable,
                key=lambda item: item.issued_at,
            )

        effective_text: str | None = original_clause.text
        effective_document_id = original_clause.document_id
        effective_pages = original_clause.page_numbers
        status = ClauseResolutionStatus.ACTIVE

        for amendment in ordered:
            if amendment.amendment_type == AmendmentType.DELETE:
                effective_text = None
                status = ClauseResolutionStatus.DELETED

            elif amendment.amendment_type in self.REPLACEMENT_TYPES:
                if not amendment.replacement_is_complete:
                    return self._review_result(
                        original_clause,
                        (
                            "Amendment does not confirm that its text "
                            "contains the complete revised clause."
                        ),
                        tuple(ordered),
                    )

                effective_text = amendment.amended_text
                status = ClauseResolutionStatus.ACTIVE

            else:
                return self._review_result(
                    original_clause,
                    (
                        "Unsupported amendment operation: "
                        f"{amendment.amendment_type.value}"
                    ),
                    tuple(ordered),
                )

            effective_document_id = amendment.source_document_id
            effective_pages = amendment.source_page_numbers

        return ResolvedClause(
            clause_id=original_clause.clause_id,
            workspace_id=original_clause.workspace_id,
            target_document_id=original_clause.document_id,
            effective_text=effective_text,
            status=status,
            original_clause=original_clause,
            applied_amendments=tuple(ordered),
            effective_source_document_id=effective_document_id,
            effective_page_numbers=effective_pages,
        )

    def resolve_additions(
        self,
        amendments: list[ClauseAmendment],
        workspace_id: str,
        target_document_id: str,
    ) -> tuple[ResolvedClause, ...]:
        """Resolve new clauses introduced by ADD amendments."""

        additions = [
            amendment
            for amendment in amendments
            if amendment.amendment_type == AmendmentType.ADD
            and amendment.workspace_id == workspace_id
            and amendment.target_document_id == target_document_id
        ]

        results = []

        for amendment in additions:
            results.append(
                ResolvedClause(
                    clause_id=amendment.source_clause_id,
                    workspace_id=workspace_id,
                    target_document_id=target_document_id,
                    effective_text=amendment.amended_text,
                    status=ClauseResolutionStatus.ACTIVE,
                    original_clause=None,
                    applied_amendments=(amendment,),
                    effective_source_document_id=(
                        amendment.source_document_id
                    ),
                    effective_page_numbers=(
                        amendment.source_page_numbers
                    ),
                )
            )

        return tuple(results)

    @staticmethod
    def _original_result(
        original_clause: ClauseReference,
    ) -> ResolvedClause:
        return ResolvedClause(
            clause_id=original_clause.clause_id,
            workspace_id=original_clause.workspace_id,
            target_document_id=original_clause.document_id,
            effective_text=original_clause.text,
            status=ClauseResolutionStatus.ACTIVE,
            original_clause=original_clause,
            applied_amendments=(),
            effective_source_document_id=original_clause.document_id,
            effective_page_numbers=original_clause.page_numbers,
        )

    @staticmethod
    def _review_result(
        original_clause: ClauseReference,
        reason: str,
        amendments: tuple[ClauseAmendment, ...] = (),
    ) -> ResolvedClause:
        return ResolvedClause(
            clause_id=original_clause.clause_id,
            workspace_id=original_clause.workspace_id,
            target_document_id=original_clause.document_id,
            effective_text=None,
            status=ClauseResolutionStatus.REVIEW,
            original_clause=original_clause,
            applied_amendments=amendments,
            effective_source_document_id=original_clause.document_id,
            effective_page_numbers=original_clause.page_numbers,
            review_reason=reason,
        )
