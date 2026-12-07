"""
Universal supplier-independent invoice header model.

Design rules:
- supplier_name and line_items are the only required fields with defaults
  (supplier_name has no default and must be supplied; line_items defaults
  to an empty list so partial construction is safe).
- All header monetary fields are Optional[str] for the same reason as
  UniversalLineItem pricing fields.
- invoice_number and invoice_date are Optional[str]; some invoice images
  do not include these in every section crop.
- currency defaults to None; callers may set it to "USD" after extraction
  if the invoice confirms the currency.
- No field defaults to zero or "UNKNOWN".
"""

from typing import Optional

from pydantic import BaseModel, Field

from app.models.line_item import UniversalLineItem


class UniversalInvoice(BaseModel):
    """
    Supplier-independent invoice representation.

    Intended as the canonical output of every supplier extractor.
    Supplier-specific models (e.g. BreakthruInvoice) must be mapped
    into this schema before any downstream processing.
    """

    # ── Header ────────────────────────────────────────────────────
    supplier_name: Optional[str] = Field(
        default=None,
        description="Name of the distributor or supplier.",
    )

    invoice_number: Optional[str] = Field(
        default=None,
        description="Invoice number as printed on the document.",
    )

    invoice_date: Optional[str] = Field(
        default=None,
        description="Invoice date as printed, e.g. '11/12/2026'.",
    )

    due_date: Optional[str] = Field(
        default=None,
        description="Payment due date as printed, if present.",
    )

    delivery_date: Optional[str] = Field(
        default=None,
        description="Delivery or receipt date as printed, if present.",
    )

    # ── Line items ────────────────────────────────────────────────
    line_items: list[UniversalLineItem] = Field(
        default_factory=list,
        description="All product rows extracted from the invoice.",
    )

    # ── Totals ────────────────────────────────────────────────────
    subtotal: Optional[str] = Field(
        default=None,
        description="Pre-discount subtotal as a decimal string, if printed.",
    )

    discount: Optional[str] = Field(
        default=None,
        description="Total invoice discount as a decimal string, if printed.",
    )

    tax: Optional[str] = Field(
        default=None,
        description="Tax amount as a decimal string, if printed.",
    )

    grand_total: Optional[str] = Field(
        default=None,
        description="Final invoice total as a decimal string.",
    )

    currency: Optional[str] = Field(
        default=None,
        description="ISO 4217 currency code, e.g. 'USD'. Null if not printed.",
    )
