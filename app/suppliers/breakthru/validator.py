"""
Breakthru Beverage invoice validator.

Inspects a BreakthruInvoice and returns a ValidationResult containing any
issues found.  Issues are classified as ERROR (data is structurally invalid)
or WARNING (data is suspicious but may be legitimate).

This module is a pure validation layer: no I/O, no AI calls, no database
access, no mutation of the input, and no automatic correction.  The caller
decides what to do with the result.

Validation rules
────────────────
ERROR conditions (data is unreliable):
  • product_name is empty or whitespace-only.
  • A monetary field (unit_price, unit_discount, net_unit_price,
    net_bottle_price, net_sales) is present but cannot be parsed as a
    finite number after stripping common currency formatting.
  • invoice_total is present but cannot be parsed as a finite number.
  • bottles_per_case is present and less than 1 (zero or negative).

WARNING conditions (suspicious but possibly legitimate):
  • A monetary field (including invoice_total) is present and negative.
    Credits and adjustments may produce negative amounts.
  • bottle_quantity is negative.  Returns and credit rows may carry
    negative bottle counts.
  • upc_or_barcode contains non-digit characters.  OCR may introduce
    hyphens, spaces, or other noise.
  • upc_or_barcode is present and all-digit but its length is outside
    the 8–14 digit range for standard barcode symbologies.
  • The same non-null item_number appears on more than one line item
    within the same invoice.
  • vendor_name is non-null but is not recognised by detect_supplier().

Intentionally NOT checked here:
  • net_unit_price = unit_price − unit_discount (pricing semantics unverified)
  • line_total = net_unit_price × case_quantity   (ditto)
  • grand_total = sum(line_total values)           (ditto)
  • bottle_quantity = case_quantity × bottles_per_case
  • Negative unit_discount (surcharges are legitimate)
  • BPC/Btls positional swap (indistinguishable from values alone)
  • Missing optional fields (absence is not an error)

Monetary string formats recognised
────────────────────────────────────
  1234.56      plain decimal
  $1,234.56    leading currency symbol + thousands comma
  1,234.56     thousands comma, no symbol
  (12.50)      accounting negative notation → −12.50

Non-finite strings such as "NaN", "Infinity", and "-Infinity" produce ERROR
issues even though Decimal() parses them, because they are not valid amounts.
"""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from typing import Optional

from app.models.validation import ValidationIssue, ValidationResult, ValidationSeverity
from app.supplier_detection import detect_supplier
from app.suppliers.breakthru.models import BreakthruInvoice, BreakthruLineItem

# Monetary field names as they appear on BreakthruLineItem.
_MONETARY_LINE_ITEM_FIELDS: tuple[str, ...] = (
    "unit_price",
    "unit_discount",
    "net_unit_price",
    "net_bottle_price",
    "net_sales",
)

# Valid UPC/barcode digit lengths (EAN-8 through ITF-14).
_UPC_MIN_DIGITS = 8
_UPC_MAX_DIGITS = 14

# Regex that matches a monetary amount whose commas (if any) are valid
# thousands separators: 1–3 leading digits, then zero or more groups of
# exactly three digits each, with an optional decimal suffix.
# Applied after stripping outer parens and the leading "$" so the pattern
# never needs to handle those wrappers.
# Examples that match:   1234.56  |  1,234.56  |  12,345,678.90  |  1,234
# Examples that reject:  12,34.56 |  1,23,456  |  1234,567.89    |  1,2345
_VALID_COMMA_NUMBER_RE = re.compile(
    r"^-?\d{1,3}(,\d{3})*(\.\d+)?$"
)


# ── Monetary helpers ──────────────────────────────────────────────────────────


def _parse_monetary(value: str) -> Optional[Decimal]:
    """
    Parse a monetary string to a finite Decimal.

    Returns None when:
      - the string is empty or whitespace-only after stripping
      - the string cannot be parsed as a decimal number
      - the parsed value is non-finite (NaN, Infinity)

    Recognised formats:
      1234.56         → Decimal('1234.56')
      $1,234.56       → Decimal('1234.56')
      1,234.56        → Decimal('1234.56')
      12,345,678.90   → Decimal('12345678.90')
      (12.50)         → Decimal('-12.50')   (accounting negative notation)
      ($1,234.56)     → Decimal('-1234.56') (parenthesized with currency)

    Returns None for malformed comma grouping such as "12,34.56".
    """
    cleaned = value.strip()
    if not cleaned:
        return None

    negative = False

    # Accounting negative notation: (12.50) → -12.50
    if cleaned.startswith("(") and cleaned.endswith(")"):
        cleaned = cleaned[1:-1].strip()
        negative = True

    # Optional leading currency symbol
    if cleaned.startswith("$"):
        cleaned = cleaned[1:].strip()

    if not cleaned:
        return None

    # Validate comma placement before stripping.  Any comma-containing string
    # must match the standard thousands-separator pattern (groups of exactly
    # three digits).  Plain strings without commas bypass this check and go
    # straight to Decimal() which will reject non-numeric characters.
    if "," in cleaned and not _VALID_COMMA_NUMBER_RE.match(cleaned):
        return None

    # Strip validated thousands separators.
    cleaned = cleaned.replace(",", "")

    try:
        d = Decimal(cleaned)
    except InvalidOperation:
        return None

    # Reject NaN, sNaN, Infinity, and -Infinity.
    if not d.is_finite():
        return None

    return -d if negative else d


def _add_monetary_issues(
    field_name: str,
    value: str,
    row_index: Optional[int],
    issues: list[ValidationIssue],
) -> None:
    """
    Validate one monetary string field and append any issue found.

    Non-parseable / non-finite → ERROR.
    Parseable but negative      → WARNING.
    """
    parsed = _parse_monetary(value)
    if parsed is None:
        issues.append(
            ValidationIssue(
                field=field_name,
                severity=ValidationSeverity.ERROR,
                message=(
                    f"{field_name} is not a valid finite number: {value!r}."
                ),
                row_index=row_index,
            )
        )
    elif parsed < 0:
        issues.append(
            ValidationIssue(
                field=field_name,
                severity=ValidationSeverity.WARNING,
                message=(
                    f"{field_name} is negative ({value!r}); "
                    f"may indicate a credit or adjustment."
                ),
                row_index=row_index,
            )
        )


# ── UPC helper ────────────────────────────────────────────────────────────────


def _add_upc_issues(
    value: str,
    row_index: int,
    issues: list[ValidationIssue],
) -> None:
    """
    Validate a UPC/barcode string and append any issue found.

    Non-digit characters → WARNING (skips the length check).
    Valid digits but unusual length → WARNING.

    "Digit" means strictly ASCII 0–9.  Unicode superscript digits (e.g. ²)
    are rejected; re.fullmatch is used instead of str.isdigit() for this
    reason.
    """
    if not re.fullmatch(r"[0-9]+", value):
        issues.append(
            ValidationIssue(
                field="upc_or_barcode",
                severity=ValidationSeverity.WARNING,
                message=(
                    f"UPC/barcode contains non-digit characters: {value!r}."
                ),
                row_index=row_index,
            )
        )
        # Length is not meaningful for a non-digit string.
        return

    length = len(value)
    if length < _UPC_MIN_DIGITS or length > _UPC_MAX_DIGITS:
        issues.append(
            ValidationIssue(
                field="upc_or_barcode",
                severity=ValidationSeverity.WARNING,
                message=(
                    f"UPC/barcode length {length} is outside the expected "
                    f"{_UPC_MIN_DIGITS}–{_UPC_MAX_DIGITS} digit range: {value!r}."
                ),
                row_index=row_index,
            )
        )


# ── Line-item helpers ─────────────────────────────────────────────────────────


def _validate_line_item(
    idx: int,
    item: BreakthruLineItem,
    issues: list[ValidationIssue],
) -> None:
    """Validate one line item and append any issues to the shared list."""

    # product_name: empty or whitespace-only → ERROR
    if not item.product_name.strip():
        issues.append(
            ValidationIssue(
                field="product_name",
                severity=ValidationSeverity.ERROR,
                message="Product name is empty or whitespace-only.",
                row_index=idx,
            )
        )

    # Monetary fields: non-numeric / non-finite → ERROR; negative → WARNING
    for field_name in _MONETARY_LINE_ITEM_FIELDS:
        value = getattr(item, field_name)
        if value is not None:
            _add_monetary_issues(field_name, value, idx, issues)

    # bottles_per_case < 1 → ERROR
    if item.bottles_per_case is not None and item.bottles_per_case < 1:
        issues.append(
            ValidationIssue(
                field="bottles_per_case",
                severity=ValidationSeverity.ERROR,
                message=(
                    f"bottles_per_case must be at least 1, "
                    f"got {item.bottles_per_case}."
                ),
                row_index=idx,
            )
        )

    # bottle_quantity negative → WARNING
    if item.bottle_quantity is not None and item.bottle_quantity < 0:
        issues.append(
            ValidationIssue(
                field="bottle_quantity",
                severity=ValidationSeverity.WARNING,
                message=(
                    f"bottle_quantity is negative ({item.bottle_quantity}); "
                    f"may indicate a return or credit row."
                ),
                row_index=idx,
            )
        )

    # UPC: non-digit chars → WARNING; unusual length → WARNING
    if item.upc_or_barcode is not None:
        _add_upc_issues(item.upc_or_barcode, idx, issues)


# ── Public API ────────────────────────────────────────────────────────────────


def validate_breakthru_invoice(invoice: BreakthruInvoice) -> ValidationResult:
    """
    Validate a BreakthruInvoice and return a ValidationResult.

    The invoice is never mutated.  All issues are accumulated into a single
    list in discovery order: header checks first, then line items in index
    order, then cross-row duplicate checks.

    Args:
        invoice: A BreakthruInvoice as returned by the AI extractor or
                 constructed from a fixture.  Never modified.

    Returns:
        ValidationResult with zero or more ValidationIssue entries.
        is_valid is True when no ERROR-level issues exist.
    """
    issues: list[ValidationIssue] = []

    # ── Header: invoice_total ─────────────────────────────────────────────────
    if invoice.invoice_total is not None:
        _add_monetary_issues("invoice_total", invoice.invoice_total, None, issues)

    # ── Header: vendor_name ───────────────────────────────────────────────────
    # Warn when a non-null vendor_name is not recognised by supplier detection.
    # A null vendor_name is not flagged — absence is distinct from an unknown value.
    if invoice.vendor_name is not None and detect_supplier(invoice.vendor_name) is None:
        issues.append(
            ValidationIssue(
                field="vendor_name",
                severity=ValidationSeverity.WARNING,
                message=(
                    f"vendor_name {invoice.vendor_name!r} is not recognised "
                    f"by supplier detection."
                ),
            )
        )

    # ── Line items ────────────────────────────────────────────────────────────
    seen_item_numbers: set[str] = set()
    duplicate_item_numbers: set[str] = set()

    for idx, item in enumerate(invoice.line_items):
        _validate_line_item(idx, item, issues)

        # Track item_number for duplicate detection (None values are skipped).
        if item.item_number is not None:
            if item.item_number in seen_item_numbers:
                duplicate_item_numbers.add(item.item_number)
            else:
                seen_item_numbers.add(item.item_number)

    # ── Cross-row: duplicate item_numbers ─────────────────────────────────────
    # One WARNING per duplicate item_number, not one per occurrence.
    # row_index is None because the issue spans multiple rows.
    for num in sorted(duplicate_item_numbers):
        issues.append(
            ValidationIssue(
                field="item_number",
                severity=ValidationSeverity.WARNING,
                message=(
                    f"Supplier item number {num!r} appears more than once "
                    f"in the same invoice."
                ),
            )
        )

    return ValidationResult(issues=issues)
