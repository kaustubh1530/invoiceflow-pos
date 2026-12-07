"""
app.models package.

Exports:
  UniversalInvoice    — supplier-independent invoice header
  UniversalLineItem   — supplier-independent line item

Backward-compatible re-exports (from app.models.legacy):
  Invoice             — original generic invoice model
  InvoiceLineItem     — original generic line item model

Any code that previously imported from app.models continues to work:

    from app.models import Invoice, InvoiceLineItem          # legacy
    from app.models import UniversalInvoice, UniversalLineItem  # new
"""

from app.models.invoice import UniversalInvoice
from app.models.legacy import Invoice, InvoiceLineItem
from app.models.line_item import UniversalLineItem

__all__ = [
    "UniversalInvoice",
    "UniversalLineItem",
    "Invoice",
    "InvoiceLineItem",
]
