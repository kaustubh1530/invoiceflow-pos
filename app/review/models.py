"""
Stage F Step 5A: Invoice review state layer.

Provides an in-memory overlay for user review decisions on top of an
ExtractionResult.  The original extraction objects (ExtractionResult,
UniversalInvoice, UniversalLineItem, MatchResult) are never modified.

Design principles
─────────────────
Immutability of extraction artefacts
    All original objects are stored by reference and never mutated.
    User edits and decisions live exclusively in LineReviewState and
    InvoiceReviewSession.

Optional-field editing
    Edited fields are stored in a dict[str, object] keyed by field name.
    The presence of a key signals that the user has edited that field,
    regardless of value.  This correctly models an intentional edit to None
    (the user explicitly cleared an optional field) separately from a field
    that has never been touched.

Monetary field validation
    When the user edits a monetary string field via set_field(), the value
    is validated immediately.  Any error is recorded in field_errors under
    that field name.  A line with any field_error cannot be submitted.
    Providing a corrected value clears the error automatically.

Validation ERROR boundary
    build_review_session() raises ValueError for any non-PROCESSED
    ExtractionResult.  VALIDATION_FAILED results (which carry ERROR-level
    issues) are therefore unreviewable by design — the pipeline already
    blocked matching for them.  For PROCESSED results, no ERROR-level
    validation issues exist.  User edits that introduce invalid monetary
    values are caught by field_errors (see above).

Readiness
    is_ready_to_submit is a derived property; it cannot be set manually.
    See InvoiceReviewSession.is_ready_to_submit for the full set of
    blocking conditions.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from enum import Enum
from typing import Any, Optional

from app.extraction_pipeline import ExtractionResult, ExtractionStatus
from app.models.line_item import UniversalLineItem
from app.models.validation import ValidationSeverity
from app.pos.matching.models import MatchCandidate, MatchResult, MatchStatus

__all__ = [
    "LineReviewStatus",
    "LineReviewState",
    "InvoiceReviewSession",
    "get_effective_field",
    "get_effective_candidate",
    "build_review_session",
]


# ── Monetary field names on UniversalLineItem ─────────────────────────────────
# When the user edits one of these fields, the value is validated immediately.

_MONETARY_LINE_ITEM_FIELDS: frozenset[str] = frozenset({
    "unit_price",
    "unit_discount",
    "net_unit_price",
    "net_bottle_price",
    "line_total",
})

# Regex for valid thousands-separator comma grouping.
# Applied after stripping outer parentheses and the leading "$", so the
# pattern never needs to handle those wrappers.
# Matches:   1234.56  |  1,234.56  |  12,345,678.90  |  1,234
# Rejects:   12,34.56 |  1,23,456  |  1234,567.89    |  1,2345
# Convention is identical to _VALID_COMMA_NUMBER_RE in
# app/suppliers/breakthru/validator.py so both layers enforce the same rule.
_VALID_COMMA_NUMBER_RE: re.Pattern[str] = re.compile(
    r"^-?\d{1,3}(,\d{3})*(\.\d+)?$"
)


# ── Monetary validation ───────────────────────────────────────────────────────


def _monetary_edit_error(value: object) -> Optional[str]:
    """
    Return an error message if *value* is not a valid monetary edit, else None.

    Valid edits
    ───────────
    None
        The user intentionally cleared an optional monetary field.

    Finite decimal string
        Must be parseable as a finite decimal after stripping common currency
        notation ($, commas, accounting parentheses).

    Negative amounts are accepted.  Credits, adjustments, and discount rows
    may legitimately carry negative monetary values (e.g. "-12.50",
    "($1,234.56)").  The caller (or a future validation layer) may choose to
    warn the user, but the review edit validator does not block them.

    Comma grouping is validated before commas are stripped.  Any string that
    contains commas must match the standard thousands-separator pattern
    (groups of exactly three digits).  "12,34.56" and "1234,567.89" are
    therefore rejected, consistent with the pipeline validator.

    Recognised formats
    ──────────────────
      1234.56         → valid
      $1,234.56       → valid
      12,345,678.90   → valid
      (12.50)         → valid  (accounting negative notation)
      ($1,234.56)     → valid
      -120.00         → valid  (plain negative — credit/adjustment)
      12,34.56        → invalid  (bad comma grouping)
      1234,567.89     → invalid  (bad comma grouping)
      NaN             → invalid  (non-finite)
      Infinity        → invalid  (non-finite)
      ""  / "  "      → invalid  (blank)
      120.0  (float)  → invalid  (not a string)

    Returns a human-readable error string for any invalid value, None when valid.
    """
    if value is None:
        return None
    if not isinstance(value, str):
        return (
            f"Monetary field must be a string or None, "
            f"got {type(value).__name__!r}."
        )
    cleaned = value.strip()
    if not cleaned:
        return "Monetary field must not be blank."
    # Strip accounting-negative notation: (12.50) → 12.50
    if cleaned.startswith("(") and cleaned.endswith(")"):
        cleaned = cleaned[1:-1].strip()
    # Strip optional leading currency symbol
    if cleaned.startswith("$"):
        cleaned = cleaned[1:].strip()
    if not cleaned:
        return f"Cannot parse {value!r} as a decimal number."
    # Validate comma placement before stripping.  Any comma-containing string
    # must match the standard thousands-separator pattern (groups of exactly
    # three digits).  Strings without commas bypass this check and go straight
    # to Decimal() which will reject non-numeric characters.
    if "," in cleaned and not _VALID_COMMA_NUMBER_RE.match(cleaned):
        return f"Invalid comma grouping in {value!r}."
    # Strip validated thousands separators.
    cleaned = cleaned.replace(",", "")
    try:
        d = Decimal(cleaned)
    except InvalidOperation:
        return f"Cannot parse {value!r} as a decimal number."
    if not d.is_finite():
        return f"{value!r} is not a finite number (NaN or Infinity)."
    return None


# ── LineReviewStatus ──────────────────────────────────────────────────────────


class LineReviewStatus(str, Enum):
    """
    User review state for one invoice line item.

    PENDING
        The user has not yet reviewed this line.  An invoice with any PENDING
        line cannot be submitted.

    APPROVED
        The user has confirmed the line is correct.  For MATCHED lines the
        engine's matched_candidate is accepted (selected_candidate may remain
        None).  For all other original match statuses (REVIEW, AMBIGUOUS,
        CONFLICT, NO_MATCH) the user must have set selected_candidate before
        marking APPROVED.

    OVERRIDDEN
        The user has substituted a different catalog product from the one the
        engine suggested (or manually found a product for a NO_MATCH line).
        selected_candidate must be set.

    NO_MATCH
        The user has explicitly decided this line has no matching catalog
        product.  selected_candidate is None.  The line will not be linked
        to any catalog product in the final output.
    """

    PENDING    = "pending"
    APPROVED   = "approved"
    OVERRIDDEN = "overridden"
    NO_MATCH   = "no_match"


# ── LineReviewState ───────────────────────────────────────────────────────────


@dataclass
class LineReviewState:
    """
    User review decisions for one invoice line item.

    The original UniversalLineItem and MatchResult are accessed via
    get_effective_field() and get_effective_candidate() — they are never
    stored here and never modified.

    Fields
    ──────
    line_index
        Zero-based index into matched_invoice.results (and
        universal_invoice.line_items).  Identifies which line this state
        belongs to.

    original_match_status
        The MatchStatus the engine assigned to this line.  Stored here so
        that readiness logic can be evaluated without navigating back through
        the full ExtractionResult graph.

    review_status
        The current user decision for this line.  Starts as PENDING.

    selected_candidate
        The catalog product the user has explicitly chosen.  None when:
          - review_status is PENDING
          - review_status is APPROVED on a MATCHED line (engine candidate used)
          - review_status is NO_MATCH (intentionally unmatched)
        Must be set for APPROVED on any non-MATCHED original status and for
        OVERRIDDEN.

    edited_fields
        dict[field_name, value] — a key being present means the user has
        edited that field, regardless of the value.  Value may be None,
        representing an intentional edit to clear an optional field.
        Keys are attribute names on UniversalLineItem.

    field_errors
        dict[field_name, error_message] — populated automatically by
        set_field() when the user edits a monetary field to an invalid value.
        Any entry blocks submission.

    warnings_acknowledged
        True when the user has explicitly acknowledged all validation
        warnings associated with this line.  Lines that have warnings in
        the invoice's ValidationResult must have this set before the invoice
        can be submitted.
    """

    line_index: int
    original_match_status: MatchStatus

    review_status: LineReviewStatus = LineReviewStatus.PENDING
    selected_candidate: Optional[MatchCandidate] = None
    edited_fields: dict[str, Any] = field(default_factory=dict)
    field_errors: dict[str, str] = field(default_factory=dict)
    warnings_acknowledged: bool = False

    def set_field(self, field_name: str, value: Any) -> None:
        """
        Record a user edit for one line-item field.

        The key-presence convention is applied: even if value is None, the
        key is stored so that get_effective_field() can distinguish an
        intentional edit to None from an unedited field.

        For monetary fields (unit_price, unit_discount, net_unit_price,
        net_bottle_price, line_total) the value is validated immediately.
        A validation error is stored in field_errors under field_name and
        is cleared automatically when the user provides a valid value.

        Args:
            field_name:  Attribute name on UniversalLineItem.
            value:       The user-supplied replacement value.
        """
        self.edited_fields[field_name] = value

        if field_name in _MONETARY_LINE_ITEM_FIELDS:
            error = _monetary_edit_error(value)
            if error is not None:
                self.field_errors[field_name] = error
            else:
                self.field_errors.pop(field_name, None)


# ── Effective-value helpers ───────────────────────────────────────────────────


def get_effective_field(
    line_state: LineReviewState,
    line_item: UniversalLineItem,
    field_name: str,
) -> Any:
    """
    Return the effective value of one line-item field.

    If the user has edited the field (key present in line_state.edited_fields),
    return the edited value — even if it is None.  Otherwise return the
    original extracted value from line_item via getattr.

    The check is key-presence, not value truthiness, so an intentional edit
    to None is correctly returned rather than falling through to the original.

    Args:
        line_state:  Review state for the line.
        line_item:   The original UniversalLineItem (never mutated).
        field_name:  Attribute name on UniversalLineItem.

    Returns:
        Edited value if the field has been edited, else getattr(line_item, field_name).

    Raises:
        AttributeError:  If field_name is not an attribute on line_item.
    """
    if field_name in line_state.edited_fields:
        return line_state.edited_fields[field_name]
    return getattr(line_item, field_name)


def get_effective_candidate(
    match_result: MatchResult,
    line_state: LineReviewState,
) -> Optional[MatchCandidate]:
    """
    Return the effective catalog product candidate for a line.

    If the user has selected a candidate, return it.  Otherwise return the
    engine's matched_candidate (which is None for REVIEW, AMBIGUOUS, CONFLICT,
    and NO_MATCH statuses from the engine).

    Neither match_result nor line_state is mutated.

    Args:
        match_result:  The original MatchResult (never mutated).
        line_state:    Review state for the line.

    Returns:
        line_state.selected_candidate if set, else match_result.matched_candidate.
    """
    if line_state.selected_candidate is not None:
        return line_state.selected_candidate
    return match_result.matched_candidate


# ── InvoiceReviewSession internals ────────────────────────────────────────────


def _line_has_warnings(
    line_index: int,
    extraction_result: ExtractionResult,
) -> bool:
    """True when the validation result contains at least one WARNING for this row index."""
    vr = extraction_result.validation_result
    if vr is None:
        return False
    return any(
        issue.severity == ValidationSeverity.WARNING
        and issue.row_index == line_index
        for issue in vr.issues
    )


def _header_has_warnings(extraction_result: ExtractionResult) -> bool:
    """
    True when the validation result contains at least one header-level WARNING.

    Header-level issues have row_index=None (invoice_total, vendor_name, etc.).
    """
    vr = extraction_result.validation_result
    if vr is None:
        return False
    return any(
        issue.severity == ValidationSeverity.WARNING and issue.row_index is None
        for issue in vr.issues
    )


# ── InvoiceReviewSession ──────────────────────────────────────────────────────


@dataclass
class InvoiceReviewSession:
    """
    In-memory review session for one PROCESSED invoice.

    Wraps the original ExtractionResult (read-only) and maintains one
    LineReviewState per line item.  The session is the single source of
    truth for all user review decisions.

    Only PROCESSED results are eligible for review; build_review_session()
    enforces this.

    Fields
    ──────
    extraction_result
        The original pipeline output.  Never mutated.

    line_states
        One LineReviewState per line item, in the same order as
        matched_invoice.results (and universal_invoice.line_items).
        Populated by build_review_session().

    header_reviewed
        True when the user has explicitly confirmed the invoice header
        (supplier name, invoice number, invoice date, grand total) and
        acknowledged any header-level validation warnings.  Setting this
        to True covers both the header review and header warning acknowledgment
        in a single explicit action.

    Properties
    ──────────
    is_ready_to_submit
        Derived readiness check.  True only when all blocking conditions
        are resolved (see property docstring).
    """

    extraction_result: ExtractionResult
    line_states: list[LineReviewState] = field(default_factory=list)
    header_reviewed: bool = False

    @property
    def is_ready_to_submit(self) -> bool:
        """
        True when all blocking conditions are resolved.

        Blocking conditions (every one must be clear for True):

        1. header_reviewed must be True.
           Setting header_reviewed covers both the header field review
           and acknowledgment of any header-level validation warnings.

        2. No line is in PENDING state.
           Every line must have received an explicit user decision.

        3. No line has any field_errors.
           A monetary field edited to an invalid value blocks submission
           until the user provides a valid replacement.

        4. Lines with validation warnings must have warnings_acknowledged=True.
           Lines that the validator flagged with WARNING-severity issues
           require explicit user acknowledgment before submission.

        5. APPROVED on a non-MATCHED original status requires selected_candidate.
           The user must explicitly choose a catalog product for REVIEW,
           AMBIGUOUS, CONFLICT, and NO_MATCH lines before marking APPROVED.
           (For MATCHED lines the engine's candidate is accepted implicitly.)

        6. OVERRIDDEN requires selected_candidate.
           An override without a selected product is an incomplete action.
        """
        if not self.header_reviewed:
            return False

        # Defensive guard: PROCESSED guarantees matched_invoice is set,
        # but protect against future refactors.
        if self.extraction_result.matched_invoice is None:
            return False

        for state in self.line_states:
            # Condition 2: no PENDING lines
            if state.review_status == LineReviewStatus.PENDING:
                return False

            # Condition 3: no field validation errors
            if state.field_errors:
                return False

            # Condition 4: unacknowledged line-level warnings block submission
            if (
                not state.warnings_acknowledged
                and _line_has_warnings(state.line_index, self.extraction_result)
            ):
                return False

            # Condition 5: APPROVED non-MATCHED lines require selected_candidate
            if (
                state.review_status == LineReviewStatus.APPROVED
                and state.original_match_status != MatchStatus.MATCHED
                and state.selected_candidate is None
            ):
                return False

            # Condition 6: OVERRIDDEN requires selected_candidate
            if (
                state.review_status == LineReviewStatus.OVERRIDDEN
                and state.selected_candidate is None
            ):
                return False

        return True


# ── Factory ───────────────────────────────────────────────────────────────────


def build_review_session(extraction_result: ExtractionResult) -> InvoiceReviewSession:
    """
    Build an InvoiceReviewSession from a PROCESSED ExtractionResult.

    Only PROCESSED results are eligible for review.  All other statuses —
    UNSUPPORTED_SUPPLIER, EXTRACTION_FAILED, EMPTY_INVOICE, VALIDATION_FAILED —
    represent outcomes where the data is insufficient, structurally invalid,
    or was never matched.  Attempting to build a session for these statuses
    raises ValueError so that callers fail loudly rather than silently
    producing an unusable or partially-populated session.

    Every line is initialised to PENDING so that the user must explicitly
    review each line before the invoice can be submitted.

    Args:
        extraction_result:  Pipeline output.  Must have status=PROCESSED.

    Returns:
        InvoiceReviewSession with one LineReviewState per line item,
        all initialised to PENDING, header_reviewed=False.

    Raises:
        ValueError:  If extraction_result.status is not PROCESSED, or if
                     the PROCESSED result is internally inconsistent
                     (matched_invoice is None despite PROCESSED status).
    """
    if extraction_result.status != ExtractionStatus.PROCESSED:
        raise ValueError(
            f"Cannot build a review session for extraction status "
            f"{extraction_result.status.name!r}. "
            f"Only PROCESSED results are reviewable."
        )

    matched_invoice = extraction_result.matched_invoice
    if matched_invoice is None:
        raise ValueError(
            "ExtractionResult has status=PROCESSED but matched_invoice is None. "
            "This is an internal inconsistency in the pipeline output."
        )

    line_states = [
        LineReviewState(
            line_index=idx,
            original_match_status=result.match_result.status,
        )
        for idx, result in enumerate(matched_invoice.results)
    ]

    return InvoiceReviewSession(
        extraction_result=extraction_result,
        line_states=line_states,
    )
