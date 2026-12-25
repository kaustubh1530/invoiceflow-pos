"""
Stage F Step 5A: Tests for the invoice review state layer.

All test data is entirely synthetic.  No real invoice files, no real catalog
database, and no OpenAI API calls are made.

Coverage map (requirement → test(s))
─────────────────────────────────────
 R1  Build review session from PROCESSED result
       test_build_session_returns_session
       test_build_session_header_not_reviewed
 R2  Correct line count and indexes
       test_build_session_line_count
       test_build_session_line_indexes
       test_build_session_original_match_statuses
 R3  ExtractionResult unchanged
       test_extraction_result_not_mutated
 R4  UniversalInvoice and UniversalLineItem unchanged
       test_universal_invoice_not_mutated
       test_universal_line_item_not_mutated
 R5  MatchResult unchanged
       test_match_result_not_mutated
 R6  User-edited values override extracted values
       test_edited_field_overrides_extracted
 R7  Optional field can be edited to None
       test_edit_optional_field_to_none
 R8  Unedited fields use original extracted values
       test_unedited_field_uses_extracted
 R9  User-selected candidate overrides engine without mutation
       test_selected_candidate_overrides_engine
       test_engine_candidate_not_mutated_after_selection
R10  MATCHED requires explicit review
       test_matched_pending_blocks_submission
       test_matched_approved_unblocks
R11  REVIEW requires explicit resolution
       test_review_pending_blocks_submission
       test_review_approved_without_candidate_blocks
       test_review_approved_with_candidate_unblocks
R12  AMBIGUOUS requires explicit resolution
       test_ambiguous_pending_blocks_submission
       test_ambiguous_approved_with_candidate_unblocks
R13  CONFLICT requires explicit resolution
       test_conflict_pending_blocks_submission
       test_conflict_approved_with_candidate_unblocks
       test_conflict_no_match_unblocks
R14  NO_MATCH requires an explicit decision
       test_no_match_original_pending_blocks
       test_no_match_original_approved_with_candidate_unblocks
       test_no_match_original_explicit_no_match_unblocks
R15  Header review is required
       test_header_not_reviewed_blocks
       test_header_reviewed_unblocks_when_lines_resolved
R16  Validation ERROR cannot be bypassed
       test_validation_failed_cannot_build_session
       test_monetary_field_error_blocks_submission
       test_monetary_field_error_cleared_by_valid_edit
R17  Validation WARNING acknowledgment
       test_line_warning_unacknowledged_blocks
       test_line_warning_acknowledged_unblocks
       test_header_warning_requires_header_reviewed
R18  Readiness updates as state changes
       test_readiness_updates_incrementally
R19  Invalid indexes and candidates handled safely
       test_out_of_range_line_index_raises
       test_overridden_without_candidate_blocks
       test_approved_non_matched_without_candidate_blocks
R20  Unsuccessful extraction statuses raise ValueError
       test_unsupported_supplier_raises
       test_extraction_failed_raises
       test_empty_invoice_raises
       test_validation_failed_raises
"""

from __future__ import annotations

from dataclasses import field
from datetime import datetime, timezone

import pytest

from app.extraction_pipeline import ExtractionResult, ExtractionStatus
from app.models.invoice import UniversalInvoice
from app.models.line_item import UniversalLineItem
from app.models.validation import ValidationIssue, ValidationResult, ValidationSeverity
from app.pos.matching.matched_invoice import MatchedInvoice, SupplierResolution
from app.pos.matching.models import MatchCandidate, MatchResult, MatchStatus
from app.review.models import (
    InvoiceReviewSession,
    LineReviewState,
    LineReviewStatus,
    build_review_session,
    get_effective_candidate,
    get_effective_field,
)
from app.review.models import _monetary_edit_error  # private; imported for edge-case tests


# ── Synthetic data helpers ────────────────────────────────────────────────────


def _candidate(
    catalog_product_id: int = 1,
    item_name: str = "SYNTHETIC PRODUCT A",
    main_upc: str = "000000000001",
    size_name: str | None = "750 ML",
    score: float = 1.0,
    strategy: str = "upc_exact",
    explanation: str = "Exact UPC match.",
) -> MatchCandidate:
    return MatchCandidate(
        catalog_product_id=catalog_product_id,
        item_name=item_name,
        main_upc=main_upc,
        size_name=size_name,
        score=score,
        strategy=strategy,
        explanation=explanation,
    )


def _line_item(
    product_name: str = "SYNTHETIC SPIRIT 750ML",
    unit_price: str | None = "120.00",
    unit_discount: str | None = "5.00",
    net_unit_price: str | None = "115.00",
    case_quantity: int | None = 2,
    bottles_per_case: int | None = 12,
    bottle_quantity: int | None = 24,
    upc_or_barcode: str | None = "000000000001",
    item_size: str | None = "750 ML",
    supplier_item_number: str | None = "SYN-001",
) -> UniversalLineItem:
    return UniversalLineItem(
        product_name=product_name,
        unit_price=unit_price,
        unit_discount=unit_discount,
        net_unit_price=net_unit_price,
        case_quantity=case_quantity,
        bottles_per_case=bottles_per_case,
        bottle_quantity=bottle_quantity,
        upc_or_barcode=upc_or_barcode,
        item_size=item_size,
        supplier_item_number=supplier_item_number,
    )


def _match_result(
    line_item: UniversalLineItem,
    status: MatchStatus = MatchStatus.MATCHED,
    matched_candidate: MatchCandidate | None = None,
    conflict_candidates: list[MatchCandidate] | None = None,
    review_candidates: list[MatchCandidate] | None = None,
    strategy_used: str | None = "upc_exact",
) -> MatchResult:
    return MatchResult(
        line_item=line_item,
        status=status,
        matched_candidate=matched_candidate,
        conflict_candidates=conflict_candidates or [],
        review_candidates=review_candidates or [],
        strategy_used=strategy_used,
    )


def _invoice(line_items: list[UniversalLineItem]) -> UniversalInvoice:
    return UniversalInvoice(
        supplier_name="Breakthru Beverage",
        invoice_number="INV-TEST-001",
        invoice_date="12/23/2026",
        grand_total="2000.00",
        line_items=line_items,
    )


def _matched_invoice(
    match_results: list[MatchResult],
) -> MatchedInvoice:
    """Build a MatchedInvoice from a list of MatchResults (line_items taken from them)."""
    from app.pos.matching.matched_invoice import LineItemMatchResult

    line_items = [r.line_item for r in match_results]
    inv = _invoice(line_items)
    results = [
        LineItemMatchResult(line_item=r.line_item, match_result=r)
        for r in match_results
    ]
    return MatchedInvoice(
        invoice=inv,
        supplier_id="breakthru",
        supplier_resolution=SupplierResolution.RESOLVED,
        results=results,
    )


def _extraction_result(
    match_results: list[MatchResult],
    validation_issues: list[ValidationIssue] | None = None,
    status: ExtractionStatus = ExtractionStatus.PROCESSED,
) -> ExtractionResult:
    """
    Build a synthetic ExtractionResult.

    For PROCESSED status, matched_invoice is populated from match_results.
    For other statuses, matched_invoice is None (mimicking the pipeline).
    """
    mi = _matched_invoice(match_results) if status == ExtractionStatus.PROCESSED else None
    # universal_invoice: use the MatchedInvoice's invoice for PROCESSED,
    # else build a minimal one.
    ui = mi.invoice if mi is not None else _invoice([r.line_item for r in match_results])
    vr = ValidationResult(issues=validation_issues or [])
    return ExtractionResult(
        status=status,
        file_path="test/synthetic_invoice.pdf",
        supplier_id="breakthru",
        raw_text="Invoice from Breakthru Beverage",
        raw_invoice=None,
        universal_invoice=ui,
        matched_invoice=mi,
        error=None,
        validation_result=vr,
    )


# ── Convenience builder ───────────────────────────────────────────────────────


def _simple_session(
    n_lines: int = 1,
    status: MatchStatus = MatchStatus.MATCHED,
    validation_issues: list[ValidationIssue] | None = None,
) -> tuple[ExtractionResult, InvoiceReviewSession]:
    """
    Build a session with n identical PROCESSED lines of the given match status.
    Returns (extraction_result, session) so tests can inspect both.
    """
    candidate = _candidate()
    match_results = []
    for _ in range(n_lines):
        item = _line_item()
        if status == MatchStatus.MATCHED:
            mr = _match_result(item, status=status, matched_candidate=candidate)
        elif status == MatchStatus.CONFLICT:
            cand_a = _candidate(catalog_product_id=1, item_name="PRODUCT A")
            cand_b = _candidate(catalog_product_id=2, item_name="PRODUCT B", main_upc="000000000002")
            mr = _match_result(item, status=status, conflict_candidates=[cand_a, cand_b], strategy_used="conflict")
        elif status in (MatchStatus.REVIEW, MatchStatus.AMBIGUOUS):
            mr = _match_result(item, status=status, review_candidates=[candidate], strategy_used="name_size")
        else:  # NO_MATCH
            mr = _match_result(item, status=status, strategy_used=None)
        match_results.append(mr)

    er = _extraction_result(match_results, validation_issues=validation_issues)
    session = build_review_session(er)
    return er, session


def _resolve_all_lines(
    session: InvoiceReviewSession,
    candidate: MatchCandidate | None = None,
) -> None:
    """
    Approve all lines in a session.  For MATCHED lines, sets APPROVED with no
    selected_candidate.  For all others, sets APPROVED with the provided
    candidate (or a synthetic one).
    """
    if candidate is None:
        candidate = _candidate()
    for state in session.line_states:
        if state.original_match_status == MatchStatus.MATCHED:
            state.review_status = LineReviewStatus.APPROVED
        else:
            state.review_status = LineReviewStatus.APPROVED
            state.selected_candidate = candidate


# ── R1: Build review session ──────────────────────────────────────────────────


def test_build_session_returns_session():
    _, session = _simple_session()
    assert isinstance(session, InvoiceReviewSession)


def test_build_session_header_not_reviewed():
    _, session = _simple_session()
    assert session.header_reviewed is False


# ── R2: Line count and indexes ────────────────────────────────────────────────


def test_build_session_line_count():
    _, session = _simple_session(n_lines=3)
    assert len(session.line_states) == 3


def test_build_session_line_indexes():
    _, session = _simple_session(n_lines=4)
    assert [s.line_index for s in session.line_states] == [0, 1, 2, 3]


def test_build_session_original_match_statuses():
    item_m  = _line_item(product_name="MATCHED LINE")
    item_r  = _line_item(product_name="REVIEW LINE")
    item_nm = _line_item(product_name="NO MATCH LINE")

    cand = _candidate()
    mr_matched  = _match_result(item_m, status=MatchStatus.MATCHED, matched_candidate=cand)
    mr_review   = _match_result(item_r, status=MatchStatus.REVIEW, review_candidates=[cand], strategy_used="name_size")
    mr_no_match = _match_result(item_nm, status=MatchStatus.NO_MATCH, strategy_used=None)

    er = _extraction_result([mr_matched, mr_review, mr_no_match])
    session = build_review_session(er)

    assert session.line_states[0].original_match_status == MatchStatus.MATCHED
    assert session.line_states[1].original_match_status == MatchStatus.REVIEW
    assert session.line_states[2].original_match_status == MatchStatus.NO_MATCH


# ── R3: ExtractionResult not mutated ─────────────────────────────────────────


def test_extraction_result_not_mutated():
    er, session = _simple_session()

    original_status   = er.status
    original_path     = er.file_path
    original_supplier = er.supplier_id

    # Perform edits and state changes on the session
    session.line_states[0].set_field("unit_price", "99.00")
    session.line_states[0].review_status = LineReviewStatus.APPROVED
    session.header_reviewed = True

    assert er.status      == original_status
    assert er.file_path   == original_path
    assert er.supplier_id == original_supplier


# ── R4: UniversalInvoice and UniversalLineItem not mutated ────────────────────


def test_universal_invoice_not_mutated():
    er, session = _simple_session()

    original_supplier_name = er.universal_invoice.supplier_name
    original_invoice_number = er.universal_invoice.invoice_number

    session.header_reviewed = True

    assert er.universal_invoice.supplier_name  == original_supplier_name
    assert er.universal_invoice.invoice_number == original_invoice_number


def test_universal_line_item_not_mutated():
    er, session = _simple_session()
    original_product_name = er.matched_invoice.results[0].line_item.product_name
    original_unit_price   = er.matched_invoice.results[0].line_item.unit_price

    session.line_states[0].set_field("product_name", "EDITED NAME")
    session.line_states[0].set_field("unit_price", "50.00")

    assert er.matched_invoice.results[0].line_item.product_name == original_product_name
    assert er.matched_invoice.results[0].line_item.unit_price   == original_unit_price


# ── R5: MatchResult not mutated ───────────────────────────────────────────────


def test_match_result_not_mutated():
    er, session = _simple_session()
    mr = er.matched_invoice.results[0].match_result
    original_status    = mr.status
    original_candidate = mr.matched_candidate

    session.line_states[0].selected_candidate = _candidate(catalog_product_id=99)
    session.line_states[0].review_status = LineReviewStatus.OVERRIDDEN

    assert mr.status            == original_status
    assert mr.matched_candidate is original_candidate


# ── R6: User-edited values override extracted values ─────────────────────────


def test_edited_field_overrides_extracted():
    er, session = _simple_session()
    line_item = er.matched_invoice.results[0].line_item
    state     = session.line_states[0]

    state.set_field("unit_price", "99.00")

    assert get_effective_field(state, line_item, "unit_price") == "99.00"
    assert line_item.unit_price == "120.00"  # original unchanged


def test_edited_non_monetary_field_overrides_extracted():
    er, session = _simple_session()
    line_item = er.matched_invoice.results[0].line_item
    state     = session.line_states[0]

    state.set_field("product_name", "CORRECTED NAME 750ML")

    assert get_effective_field(state, line_item, "product_name") == "CORRECTED NAME 750ML"
    assert line_item.product_name != "CORRECTED NAME 750ML"


# ── R7: Optional field can be edited to None ─────────────────────────────────


def test_edit_optional_field_to_none():
    er, session = _simple_session()
    line_item = er.matched_invoice.results[0].line_item
    state     = session.line_states[0]

    # unit_discount has an original value; user explicitly clears it.
    assert line_item.unit_discount is not None
    state.set_field("unit_discount", None)

    result = get_effective_field(state, line_item, "unit_discount")
    assert result is None, (
        "get_effective_field must return the edited None, not the original value."
    )


def test_edit_optional_int_field_to_none():
    er, session = _simple_session()
    line_item = er.matched_invoice.results[0].line_item
    state     = session.line_states[0]

    assert line_item.bottle_quantity is not None
    state.set_field("bottle_quantity", None)

    assert get_effective_field(state, line_item, "bottle_quantity") is None
    assert line_item.bottle_quantity is not None  # original unchanged


# ── R8: Unedited fields use original extracted values ─────────────────────────


def test_unedited_field_uses_extracted():
    er, session = _simple_session()
    line_item = er.matched_invoice.results[0].line_item
    state     = session.line_states[0]

    # Confirm no edits on case_quantity
    assert "case_quantity" not in state.edited_fields
    assert get_effective_field(state, line_item, "case_quantity") == line_item.case_quantity


def test_unedited_field_none_original_returns_none():
    # Build a line item with net_bottle_price=None; it should stay None when unedited.
    item = _line_item(unit_price="100.00", unit_discount=None, net_unit_price=None)
    mr   = _match_result(item, matched_candidate=_candidate())
    er   = _extraction_result([mr])
    session = build_review_session(er)
    state   = session.line_states[0]

    assert get_effective_field(state, item, "unit_discount") is None
    assert "unit_discount" not in state.edited_fields  # has not been edited


# ── R9: User-selected candidate overrides engine without mutation ─────────────


def test_selected_candidate_overrides_engine():
    er, session = _simple_session()
    mr    = er.matched_invoice.results[0].match_result
    state = session.line_states[0]

    user_candidate = _candidate(catalog_product_id=42, item_name="USER CHOICE")
    state.selected_candidate = user_candidate

    result = get_effective_candidate(mr, state)
    assert result is user_candidate
    assert result.catalog_product_id == 42


def test_get_effective_candidate_uses_engine_when_not_overridden():
    er, session = _simple_session()
    mr    = er.matched_invoice.results[0].match_result
    state = session.line_states[0]

    assert state.selected_candidate is None
    result = get_effective_candidate(mr, state)
    assert result is mr.matched_candidate


def test_engine_candidate_not_mutated_after_selection():
    er, session = _simple_session()
    mr    = er.matched_invoice.results[0].match_result
    state = session.line_states[0]

    original_candidate_id   = mr.matched_candidate.catalog_product_id
    original_candidate_name = mr.matched_candidate.item_name

    state.selected_candidate = _candidate(catalog_product_id=99)

    assert mr.matched_candidate.catalog_product_id == original_candidate_id
    assert mr.matched_candidate.item_name          == original_candidate_name


# ── R10: MATCHED requires explicit review ────────────────────────────────────


def test_matched_pending_blocks_submission():
    _, session = _simple_session(status=MatchStatus.MATCHED)
    session.header_reviewed = True
    # Line is still PENDING
    assert session.is_ready_to_submit is False


def test_matched_approved_unblocks():
    _, session = _simple_session(status=MatchStatus.MATCHED)
    session.header_reviewed = True
    session.line_states[0].review_status = LineReviewStatus.APPROVED
    assert session.is_ready_to_submit is True


def test_matched_overridden_with_candidate_unblocks():
    _, session = _simple_session(status=MatchStatus.MATCHED)
    session.header_reviewed = True
    state = session.line_states[0]
    state.review_status = LineReviewStatus.OVERRIDDEN
    state.selected_candidate = _candidate(catalog_product_id=55)
    assert session.is_ready_to_submit is True


# ── R11: REVIEW requires explicit resolution ─────────────────────────────────


def test_review_pending_blocks_submission():
    _, session = _simple_session(status=MatchStatus.REVIEW)
    session.header_reviewed = True
    assert session.is_ready_to_submit is False


def test_review_approved_without_candidate_blocks():
    _, session = _simple_session(status=MatchStatus.REVIEW)
    session.header_reviewed = True
    session.line_states[0].review_status = LineReviewStatus.APPROVED
    # selected_candidate is still None — must block
    assert session.is_ready_to_submit is False


def test_review_approved_with_candidate_unblocks():
    _, session = _simple_session(status=MatchStatus.REVIEW)
    session.header_reviewed = True
    state = session.line_states[0]
    state.review_status = LineReviewStatus.APPROVED
    state.selected_candidate = _candidate()
    assert session.is_ready_to_submit is True


def test_review_no_match_unblocks():
    _, session = _simple_session(status=MatchStatus.REVIEW)
    session.header_reviewed = True
    session.line_states[0].review_status = LineReviewStatus.NO_MATCH
    assert session.is_ready_to_submit is True


# ── R12: AMBIGUOUS requires explicit resolution ───────────────────────────────


def test_ambiguous_pending_blocks_submission():
    _, session = _simple_session(status=MatchStatus.AMBIGUOUS)
    session.header_reviewed = True
    assert session.is_ready_to_submit is False


def test_ambiguous_approved_without_candidate_blocks():
    _, session = _simple_session(status=MatchStatus.AMBIGUOUS)
    session.header_reviewed = True
    session.line_states[0].review_status = LineReviewStatus.APPROVED
    assert session.is_ready_to_submit is False


def test_ambiguous_approved_with_candidate_unblocks():
    _, session = _simple_session(status=MatchStatus.AMBIGUOUS)
    session.header_reviewed = True
    state = session.line_states[0]
    state.review_status = LineReviewStatus.APPROVED
    state.selected_candidate = _candidate()
    assert session.is_ready_to_submit is True


# ── R13: CONFLICT requires explicit resolution ───────────────────────────────


def test_conflict_pending_blocks_submission():
    _, session = _simple_session(status=MatchStatus.CONFLICT)
    session.header_reviewed = True
    assert session.is_ready_to_submit is False


def test_conflict_approved_with_candidate_unblocks():
    _, session = _simple_session(status=MatchStatus.CONFLICT)
    session.header_reviewed = True
    state = session.line_states[0]
    state.review_status = LineReviewStatus.APPROVED
    state.selected_candidate = _candidate()
    assert session.is_ready_to_submit is True


def test_conflict_no_match_unblocks():
    _, session = _simple_session(status=MatchStatus.CONFLICT)
    session.header_reviewed = True
    session.line_states[0].review_status = LineReviewStatus.NO_MATCH
    assert session.is_ready_to_submit is True


def test_conflict_overridden_with_candidate_unblocks():
    _, session = _simple_session(status=MatchStatus.CONFLICT)
    session.header_reviewed = True
    state = session.line_states[0]
    state.review_status = LineReviewStatus.OVERRIDDEN
    state.selected_candidate = _candidate(catalog_product_id=7)
    assert session.is_ready_to_submit is True


# ── R14: NO_MATCH requires an explicit decision ───────────────────────────────


def test_no_match_original_pending_blocks():
    _, session = _simple_session(status=MatchStatus.NO_MATCH)
    session.header_reviewed = True
    assert session.is_ready_to_submit is False


def test_no_match_original_approved_with_candidate_unblocks():
    _, session = _simple_session(status=MatchStatus.NO_MATCH)
    session.header_reviewed = True
    state = session.line_states[0]
    state.review_status = LineReviewStatus.APPROVED
    state.selected_candidate = _candidate()
    assert session.is_ready_to_submit is True


def test_no_match_original_explicit_no_match_unblocks():
    _, session = _simple_session(status=MatchStatus.NO_MATCH)
    session.header_reviewed = True
    session.line_states[0].review_status = LineReviewStatus.NO_MATCH
    assert session.is_ready_to_submit is True


def test_no_match_original_overridden_with_candidate_unblocks():
    _, session = _simple_session(status=MatchStatus.NO_MATCH)
    session.header_reviewed = True
    state = session.line_states[0]
    state.review_status = LineReviewStatus.OVERRIDDEN
    state.selected_candidate = _candidate(catalog_product_id=3)
    assert session.is_ready_to_submit is True


# ── R15: Header review is required ───────────────────────────────────────────


def test_header_not_reviewed_blocks():
    _, session = _simple_session()
    # Fully approve the line but do NOT set header_reviewed
    session.line_states[0].review_status = LineReviewStatus.APPROVED
    assert session.is_ready_to_submit is False


def test_header_reviewed_unblocks_when_lines_resolved():
    _, session = _simple_session()
    session.line_states[0].review_status = LineReviewStatus.APPROVED
    session.header_reviewed = True
    assert session.is_ready_to_submit is True


def test_header_alone_does_not_unblock():
    _, session = _simple_session()
    # Set header but leave lines PENDING
    session.header_reviewed = True
    assert session.is_ready_to_submit is False


# ── R16: Validation ERROR cannot be bypassed ─────────────────────────────────


def test_validation_failed_cannot_build_session():
    """VALIDATION_FAILED status (which carries ERROR-level issues) is not reviewable."""
    item = _line_item()
    mr   = _match_result(item)
    er   = _extraction_result([mr], status=ExtractionStatus.VALIDATION_FAILED)
    with pytest.raises(ValueError, match="VALIDATION_FAILED"):
        build_review_session(er)


def test_monetary_field_error_blocks_submission():
    """A user edit that sets a monetary field to an invalid string must block submission."""
    _, session = _simple_session()
    session.header_reviewed = True
    state = session.line_states[0]
    state.review_status = LineReviewStatus.APPROVED

    # Inject an invalid monetary value
    state.set_field("unit_price", "not-a-number")

    assert "unit_price" in state.field_errors
    assert session.is_ready_to_submit is False


def test_monetary_field_error_cleared_by_valid_edit():
    """Providing a valid replacement for a bad monetary edit clears the error."""
    _, session = _simple_session()
    session.header_reviewed = True
    state = session.line_states[0]
    state.review_status = LineReviewStatus.APPROVED

    state.set_field("unit_price", "not-a-number")
    assert "unit_price" in state.field_errors

    state.set_field("unit_price", "95.00")
    assert "unit_price" not in state.field_errors
    assert session.is_ready_to_submit is True


def test_monetary_field_error_cleared_by_none_edit():
    """Setting a monetary field to None (intentional clear) is valid and clears the error."""
    _, session = _simple_session()
    session.header_reviewed = True
    state = session.line_states[0]
    state.review_status = LineReviewStatus.APPROVED

    state.set_field("line_total", "GARBAGE")
    assert "line_total" in state.field_errors

    state.set_field("line_total", None)
    assert "line_total" not in state.field_errors
    assert session.is_ready_to_submit is True


def test_non_monetary_field_does_not_produce_error():
    """Editing a non-monetary field (e.g. product_name) does not populate field_errors."""
    _, session = _simple_session()
    state = session.line_states[0]
    state.set_field("product_name", "NEW NAME")
    assert "product_name" not in state.field_errors


# ── R17: Validation WARNING acknowledgment ───────────────────────────────────


def test_line_warning_unacknowledged_blocks():
    """A line with a validation WARNING must have warnings_acknowledged=True to submit."""
    warning = ValidationIssue(
        field="unit_price",
        severity=ValidationSeverity.WARNING,
        message="unit_price is negative.",
        row_index=0,
    )
    _, session = _simple_session(validation_issues=[warning])
    session.header_reviewed = True
    state = session.line_states[0]
    state.review_status = LineReviewStatus.APPROVED

    # warnings_acknowledged is still False
    assert session.is_ready_to_submit is False


def test_line_warning_acknowledged_unblocks():
    warning = ValidationIssue(
        field="unit_price",
        severity=ValidationSeverity.WARNING,
        message="unit_price is negative.",
        row_index=0,
    )
    _, session = _simple_session(validation_issues=[warning])
    session.header_reviewed = True
    state = session.line_states[0]
    state.review_status = LineReviewStatus.APPROVED
    state.warnings_acknowledged = True

    assert session.is_ready_to_submit is True


def test_header_warning_requires_header_reviewed():
    """A header-level WARNING (row_index=None) is covered by header_reviewed=True."""
    header_warning = ValidationIssue(
        field="invoice_total",
        severity=ValidationSeverity.WARNING,
        message="invoice_total is negative.",
        row_index=None,  # header-level
    )
    _, session = _simple_session(validation_issues=[header_warning])
    session.line_states[0].review_status = LineReviewStatus.APPROVED

    # header_reviewed=False → blocked (header warning not acknowledged)
    assert session.is_ready_to_submit is False

    session.header_reviewed = True
    assert session.is_ready_to_submit is True


def test_no_warnings_no_acknowledgment_required():
    """A line with no warnings does not require warnings_acknowledged=True."""
    _, session = _simple_session(validation_issues=[])
    session.header_reviewed = True
    state = session.line_states[0]
    state.review_status = LineReviewStatus.APPROVED
    # warnings_acknowledged stays False — should not block when no warnings exist
    assert session.is_ready_to_submit is True


# ── R18: Readiness updates as state changes ───────────────────────────────────


def test_readiness_updates_incrementally():
    """
    Verify that is_ready_to_submit tracks the actual state at each step
    rather than being cached from a previous evaluation.
    """
    _, session = _simple_session(n_lines=2)

    # Both lines PENDING, header not reviewed — not ready
    assert session.is_ready_to_submit is False

    # Approve first line; second still PENDING — not ready
    session.line_states[0].review_status = LineReviewStatus.APPROVED
    assert session.is_ready_to_submit is False

    # Approve second line; header still not reviewed — not ready
    session.line_states[1].review_status = LineReviewStatus.APPROVED
    assert session.is_ready_to_submit is False

    # Review header — now ready
    session.header_reviewed = True
    assert session.is_ready_to_submit is True

    # Inject a field error — no longer ready
    session.line_states[0].set_field("unit_price", "INVALID")
    assert session.is_ready_to_submit is False

    # Fix the field error — ready again
    session.line_states[0].set_field("unit_price", "88.00")
    assert session.is_ready_to_submit is True


# ── R19: Invalid indexes and candidates handled safely ────────────────────────


def test_out_of_range_line_index_raises():
    """Accessing a line_states index beyond the invoice raises IndexError naturally."""
    _, session = _simple_session(n_lines=1)
    with pytest.raises(IndexError):
        _ = session.line_states[99]


def test_overridden_without_candidate_blocks():
    """OVERRIDDEN without selected_candidate is an incomplete state and blocks submission."""
    _, session = _simple_session(status=MatchStatus.MATCHED)
    session.header_reviewed = True
    session.line_states[0].review_status = LineReviewStatus.OVERRIDDEN
    # selected_candidate left as None
    assert session.is_ready_to_submit is False


def test_approved_non_matched_without_candidate_blocks():
    """APPROVED on a CONFLICT line without selected_candidate blocks submission."""
    _, session = _simple_session(status=MatchStatus.CONFLICT)
    session.header_reviewed = True
    session.line_states[0].review_status = LineReviewStatus.APPROVED
    # selected_candidate not set
    assert session.is_ready_to_submit is False


def test_approved_matched_without_candidate_does_not_block():
    """APPROVED on a MATCHED line without selected_candidate is correct (uses engine candidate)."""
    _, session = _simple_session(status=MatchStatus.MATCHED)
    session.header_reviewed = True
    session.line_states[0].review_status = LineReviewStatus.APPROVED
    # selected_candidate is None — OK for MATCHED
    assert session.is_ready_to_submit is True


# ── R20: Unsuccessful extraction statuses raise ValueError ────────────────────


def test_unsupported_supplier_raises():
    item = _line_item()
    mr   = _match_result(item)
    er   = _extraction_result([mr], status=ExtractionStatus.UNSUPPORTED_SUPPLIER)
    with pytest.raises(ValueError, match="UNSUPPORTED_SUPPLIER"):
        build_review_session(er)


def test_extraction_failed_raises():
    item = _line_item()
    mr   = _match_result(item)
    er   = _extraction_result([mr], status=ExtractionStatus.EXTRACTION_FAILED)
    with pytest.raises(ValueError, match="EXTRACTION_FAILED"):
        build_review_session(er)


def test_empty_invoice_raises():
    item = _line_item()
    mr   = _match_result(item)
    er   = _extraction_result([mr], status=ExtractionStatus.EMPTY_INVOICE)
    with pytest.raises(ValueError, match="EMPTY_INVOICE"):
        build_review_session(er)


def test_validation_failed_raises():
    item = _line_item()
    mr   = _match_result(item)
    er   = _extraction_result([mr], status=ExtractionStatus.VALIDATION_FAILED)
    with pytest.raises(ValueError, match="VALIDATION_FAILED"):
        build_review_session(er)


# ── Additional edge cases ─────────────────────────────────────────────────────


def test_empty_invoice_zero_lines():
    """A PROCESSED invoice with zero line items produces a session with no line states."""
    # Build a MatchedInvoice with no results (empty invoice)
    from app.pos.matching.matched_invoice import MatchedInvoice

    ui = _invoice([])
    mi = MatchedInvoice(
        invoice=ui,
        supplier_id="breakthru",
        supplier_resolution=SupplierResolution.RESOLVED,
        results=[],
    )
    er = ExtractionResult(
        status=ExtractionStatus.PROCESSED,
        file_path="test.pdf",
        supplier_id="breakthru",
        raw_text="Invoice from Breakthru Beverage",
        raw_invoice=None,
        universal_invoice=ui,
        matched_invoice=mi,
        error=None,
        validation_result=ValidationResult(),
    )
    session = build_review_session(er)
    assert len(session.line_states) == 0
    # No lines means no line-level blocking — only header blocks
    assert session.is_ready_to_submit is False
    session.header_reviewed = True
    assert session.is_ready_to_submit is True


def test_multiple_monetary_field_errors():
    """Multiple concurrent field errors all block submission and each clears independently."""
    _, session = _simple_session()
    session.header_reviewed = True
    state = session.line_states[0]
    state.review_status = LineReviewStatus.APPROVED

    state.set_field("unit_price", "BAD")
    state.set_field("line_total", "ALSO BAD")
    assert len(state.field_errors) == 2
    assert session.is_ready_to_submit is False

    state.set_field("unit_price", "100.00")
    assert session.is_ready_to_submit is False  # one error remains

    state.set_field("line_total", "200.00")
    assert session.is_ready_to_submit is True


def test_mixed_match_statuses_all_must_be_resolved():
    """All lines regardless of original match status must be resolved before submission."""
    item_m = _line_item(product_name="MATCHED")
    item_c = _line_item(product_name="CONFLICT")
    item_n = _line_item(product_name="NO MATCH")

    cand_a = _candidate(catalog_product_id=1)
    cand_b = _candidate(catalog_product_id=2, main_upc="000000000002")

    mr_matched  = _match_result(item_m, status=MatchStatus.MATCHED, matched_candidate=cand_a)
    mr_conflict = _match_result(item_c, status=MatchStatus.CONFLICT,
                                conflict_candidates=[cand_a, cand_b], strategy_used="conflict")
    mr_no_match = _match_result(item_n, status=MatchStatus.NO_MATCH, strategy_used=None)

    er      = _extraction_result([mr_matched, mr_conflict, mr_no_match])
    session = build_review_session(er)
    session.header_reviewed = True

    # Approve MATCHED line only
    session.line_states[0].review_status = LineReviewStatus.APPROVED
    assert session.is_ready_to_submit is False  # conflict + no_match still pending

    # Resolve CONFLICT — must pick a candidate
    session.line_states[1].review_status = LineReviewStatus.APPROVED
    session.line_states[1].selected_candidate = cand_a
    assert session.is_ready_to_submit is False  # no_match still pending

    # Resolve NO_MATCH — explicitly mark as no match
    session.line_states[2].review_status = LineReviewStatus.NO_MATCH
    assert session.is_ready_to_submit is True


def test_set_field_key_presence_distinguishes_none_edit():
    """
    Verify the dict-key-presence contract:
    - Editing to None stores the key with value None
    - An unedited field has no key
    Both are distinct from each other.
    """
    er, session = _simple_session()
    state = session.line_states[0]

    # Before any edit
    assert "net_bottle_price" not in state.edited_fields

    # After edit to None
    state.set_field("net_bottle_price", None)
    assert "net_bottle_price" in state.edited_fields
    assert state.edited_fields["net_bottle_price"] is None


def test_line_warning_on_other_line_does_not_affect_this_line():
    """A WARNING on row_index=1 must not require warnings_acknowledged on row_index=0."""
    warning_on_line_1 = ValidationIssue(
        field="unit_price",
        severity=ValidationSeverity.WARNING,
        message="Negative price.",
        row_index=1,
    )
    item0 = _line_item(product_name="LINE 0")
    item1 = _line_item(product_name="LINE 1")
    cand  = _candidate()
    mr0 = _match_result(item0, matched_candidate=cand)
    mr1 = _match_result(item1, matched_candidate=cand)
    er  = _extraction_result([mr0, mr1], validation_issues=[warning_on_line_1])
    session = build_review_session(er)
    session.header_reviewed = True

    # Approve line 0 (no warnings) — no acknowledgment needed
    session.line_states[0].review_status = LineReviewStatus.APPROVED
    # Line 1 pending still blocks
    assert session.is_ready_to_submit is False

    # Approve line 1 without acknowledgment — still blocked
    session.line_states[1].review_status = LineReviewStatus.APPROVED
    assert session.is_ready_to_submit is False

    # Acknowledge line 1's warning — now ready
    session.line_states[1].warnings_acknowledged = True
    assert session.is_ready_to_submit is True


# ── Monetary edge-case tests (audit findings L2 / M1) ────────────────────────
# These tests exercise _monetary_edit_error directly to verify specific
# parsing paths that are not covered by the submission-gate tests above.


def test_monetary_float_input_rejected():
    """A Python float (not a string) must be rejected — test the type-check path."""
    error = _monetary_edit_error(120.0)
    assert error is not None
    assert "float" in error


def test_monetary_integer_input_rejected():
    """A Python int must be rejected — only str and None are valid."""
    error = _monetary_edit_error(0)
    assert error is not None
    assert "int" in error


def test_monetary_nan_string_rejected():
    """'NaN' must be rejected — Decimal('NaN').is_finite() is False."""
    error = _monetary_edit_error("NaN")
    assert error is not None
    assert "finite" in error.lower() or "NaN" in error


def test_monetary_infinity_string_rejected():
    """'Infinity' must be rejected — Decimal('Infinity').is_finite() is False."""
    error = _monetary_edit_error("Infinity")
    assert error is not None


def test_monetary_negative_infinity_string_rejected():
    """-Infinity must be rejected."""
    error = _monetary_edit_error("-Infinity")
    assert error is not None


def test_monetary_negative_amount_accepted():
    """
    Negative monetary amounts (e.g. '-120.00') must be accepted.

    Credits, adjustments, and discount rows may legitimately carry negative
    values.  The review edit validator intentionally does not block them;
    the caller is responsible for surfacing a warning to the user.
    """
    error = _monetary_edit_error("-120.00")
    assert error is None, (
        "Negative monetary amounts are valid edits (credits/adjustments); "
        "_monetary_edit_error must return None."
    )


def test_monetary_negative_in_parens_accepted():
    """Accounting-negative notation '(12.50)' must be accepted."""
    error = _monetary_edit_error("(12.50)")
    assert error is None


def test_monetary_bad_comma_grouping_rejected():
    """
    '12,34.56' must be rejected — commas are only valid as thousands separators
    in groups of exactly three digits.  This is the M1 fix verified.
    """
    error = _monetary_edit_error("12,34.56")
    assert error is not None, (
        "'12,34.56' has invalid comma grouping and must be rejected."
    )


def test_monetary_other_bad_comma_groupings_rejected():
    """Additional malformed comma groupings must all be rejected."""
    bad_values = ["1,23,456.00", "1234,567.89", "1,2345.00"]
    for v in bad_values:
        error = _monetary_edit_error(v)
        assert error is not None, f"Expected error for {v!r} but got None."


def test_monetary_valid_comma_groupings_accepted():
    """Well-formed thousands-separator amounts must all be accepted."""
    good_values = ["1,234.56", "$1,234.56", "12,345,678.90", "1,234"]
    for v in good_values:
        error = _monetary_edit_error(v)
        assert error is None, f"Expected None (valid) for {v!r} but got: {error!r}"


# ── get_effective_candidate: both candidates None ─────────────────────────────


def test_get_effective_candidate_both_none():
    """
    When neither selected_candidate nor matched_candidate is set, the function
    must return None.  This is the normal state for a REVIEW or NO_MATCH line
    before the user has made a selection.
    """
    item  = _line_item(product_name="UNMATCHED LINE")
    mr    = _match_result(item, status=MatchStatus.NO_MATCH, strategy_used=None)
    state = LineReviewState(line_index=0, original_match_status=MatchStatus.NO_MATCH)

    # Confirm preconditions
    assert mr.matched_candidate     is None
    assert state.selected_candidate is None

    result = get_effective_candidate(mr, state)
    assert result is None


def test_get_effective_candidate_review_line_before_selection():
    """
    A REVIEW line before the user has picked a candidate: selected_candidate is
    None and matched_candidate is None → get_effective_candidate returns None.
    """
    item  = _line_item(product_name="REVIEW LINE")
    cand  = _candidate()
    mr    = _match_result(
        item,
        status=MatchStatus.REVIEW,
        review_candidates=[cand],
        strategy_used="name_size",
    )
    # matched_candidate is explicitly None for REVIEW results
    assert mr.matched_candidate is None

    state = LineReviewState(line_index=0, original_match_status=MatchStatus.REVIEW)
    assert state.selected_candidate is None

    assert get_effective_candidate(mr, state) is None


# ── ExtractionResult identity preservation ───────────────────────────────────


def test_extraction_result_identity_preserved():
    """
    build_review_session must store the SAME ExtractionResult object (identity),
    not a copy.  This guarantees all downstream readers share one source of truth.
    """
    er, session = _simple_session()
    assert session.extraction_result is er, (
        "session.extraction_result must be the identical object passed to "
        "build_review_session(), not a copy."
    )
