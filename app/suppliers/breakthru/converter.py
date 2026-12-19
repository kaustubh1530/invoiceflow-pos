"""
Breakthru Beverage invoice converter.

Converts a supplier-specific BreakthruInvoice into the supplier-independent
UniversalInvoice model required by the product-matching pipeline.

This module is a pure conversion layer: no I/O, no AI calls, no database
access, and no side effects.  Every field is mapped or explicitly set to
None — no values are invented.

Field mapping
─────────────
Invoice header
  BreakthruInvoice.vendor_name    → UniversalInvoice.supplier_name
  BreakthruInvoice.invoice_number → UniversalInvoice.invoice_number
  BreakthruInvoice.invoice_date   → UniversalInvoice.invoice_date
  BreakthruInvoice.invoice_total  → UniversalInvoice.grand_total
  (absent)                        → due_date, delivery_date,
                                    subtotal, discount, tax, currency = None

Line items
  BreakthruLineItem.item_number       → UniversalLineItem.supplier_item_number
  BreakthruLineItem.upc_or_barcode    → UniversalLineItem.upc_or_barcode
  BreakthruLineItem.product_name      → UniversalLineItem.product_name
  BreakthruLineItem.item_size         → UniversalLineItem.item_size
  BreakthruLineItem.case_quantity     → UniversalLineItem.case_quantity  (see below)
  BreakthruLineItem.bottles_per_case  → UniversalLineItem.bottles_per_case
  BreakthruLineItem.bottle_quantity   → UniversalLineItem.bottle_quantity
  BreakthruLineItem.unit_price        → UniversalLineItem.unit_price
  BreakthruLineItem.unit_discount     → UniversalLineItem.unit_discount
  BreakthruLineItem.net_unit_price    → UniversalLineItem.net_unit_price
  BreakthruLineItem.net_bottle_price  → UniversalLineItem.net_bottle_price
  BreakthruLineItem.net_sales         → UniversalLineItem.line_total
  (absent)                            → supplier_sku = None
  (never set here)                    → matched_pos_sku, matched_pos_product_id = None

case_quantity conversion
────────────────────────
BreakthruLineItem.case_quantity is Optional[str] because the AI extractor
may return strings such as "2", "2.0", "2.5", or "2 CS".
UniversalLineItem.case_quantity is Optional[int].

Conversion rules (safe Decimal-based parsing; never truncates or rounds):
  None          → None
  ""  / "  "    → None
  "2"           → 2        (plain integer string)
  "2.0"         → 2        (exact integer value, fractional part is zero)
  "2.5"         → None     (fractional part is non-zero — not an exact integer)
  "2 CS"        → None     (non-numeric — Decimal parse fails)
  "-1"          → None     (negative values are not valid quantities)
  "NaN"         → None     (non-finite — not a valid quantity)
  "Infinity"    → None     (non-finite — not a valid quantity)
  "-Infinity"   → None     (non-finite — not a valid quantity)
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
from typing import Optional

from app.models.invoice import UniversalInvoice
from app.models.line_item import UniversalLineItem
from app.suppliers.breakthru.models import BreakthruInvoice, BreakthruLineItem


def _parse_case_quantity(value: Optional[str]) -> Optional[int]:
    """
    Convert an Optional[str] case quantity to Optional[int].

    Uses Decimal arithmetic so that "2.0" is correctly identified as an
    exact integer (not truncated) while "2.5" is rejected.

    Returns None for:
      - None input
      - blank / whitespace-only strings
      - strings that cannot be parsed as a decimal number
      - values with a non-zero fractional part (e.g. "2.5")
      - negative values
    """
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        return None
    try:
        d = Decimal(stripped)
    except InvalidOperation:
        return None
    # NaN, sNaN, and Infinity are valid Decimal strings but are not valid
    # quantities.  is_finite() is False for all three.  Check before any
    # arithmetic or comparison to avoid InvalidOperation (NaN) or
    # OverflowError (Infinity) later in the function.
    if not d.is_finite():
        return None
    if d < 0:
        return None
    # to_integral_value() rounds to the nearest integer using the current
    # rounding mode.  Equality check confirms the original value had no
    # fractional component, so we are not silently rounding "2.5" to 2.
    if d != d.to_integral_value():
        return None
    return int(d)


def _convert_line_item(item: BreakthruLineItem) -> UniversalLineItem:
    """
    Map one BreakthruLineItem to one UniversalLineItem.

    The input is never mutated.
    """
    return UniversalLineItem(
        supplier_item_number=item.item_number,
        supplier_sku=None,
        upc_or_barcode=item.upc_or_barcode,
        product_name=item.product_name,
        item_size=item.item_size,
        case_quantity=_parse_case_quantity(item.case_quantity),
        bottles_per_case=item.bottles_per_case,
        bottle_quantity=item.bottle_quantity,
        unit_price=item.unit_price,
        unit_discount=item.unit_discount,
        net_unit_price=item.net_unit_price,
        net_bottle_price=item.net_bottle_price,
        line_total=item.net_sales,
        # Matching fields: populated downstream, never during extraction.
        matched_pos_sku=None,
        matched_pos_product_id=None,
    )


def breakthru_to_universal(invoice: BreakthruInvoice) -> UniversalInvoice:
    """
    Convert a BreakthruInvoice to a UniversalInvoice.

    The input invoice is never mutated.  Fields absent from the Breakthru
    model are set to None; no default values are invented.

    Args:
        invoice: A fully populated BreakthruInvoice returned by the extractor.

    Returns:
        UniversalInvoice with all extractable fields populated and all
        absent fields set to None.
    """
    return UniversalInvoice(
        # Header
        supplier_name=invoice.vendor_name,
        invoice_number=invoice.invoice_number,
        invoice_date=invoice.invoice_date,
        due_date=None,
        delivery_date=None,
        # Totals
        subtotal=None,
        discount=None,
        tax=None,
        grand_total=invoice.invoice_total,
        currency=None,
        # Line items
        line_items=[_convert_line_item(item) for item in invoice.line_items],
    )
