"""
Phase 3 – Stage E: Matched Invoice output model and match_invoice() workflow.

match_invoice() orchestrates the full matching pipeline for one UniversalInvoice:

  1. Resolve supplier_id from invoice.supplier_name via detect_supplier().
  2. Create a ProductMatcher bound to the provided session.
  3. Match every line item in invoice.line_items; collect LineItemMatchResults.
  4. Return a MatchedInvoice wrapping the original invoice and all results.

Immutability guarantee
──────────────────────
Neither the invoice nor any of its line items are mutated.  matched_pos_sku
and matched_pos_product_id on UniversalLineItem are intentionally NOT written
here — that is a downstream persistence concern (Stage F+).

Supplier resolution visibility
──────────────────────────────
MatchedInvoice carries a SupplierResolution enum value alongside supplier_id:

  RESOLVED  detect_supplier() found a known supplier_id.  Supplier-map
            strategy was available for all line items.

  UNKNOWN   detect_supplier() returned None.  Matching still ran via UPC and
            name strategies, but the supplier-map strategy was unavailable for
            every line item in this invoice.

This is a first-class field, not a boolean flag, so callers can branch on it
explicitly without inspecting supplier_id for None.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from sqlalchemy.orm import Session

from app.models.invoice import UniversalInvoice
from app.models.line_item import UniversalLineItem
from app.pos.matching.engine import ProductMatcher
from app.pos.matching.models import MatchResult, MatchStatus
from app.supplier_detection import detect_supplier


class SupplierResolution(str, Enum):
    """
    Whether the invoice's supplier was identified.

    RESOLVED  supplier_id was detected from invoice.supplier_name.
              The supplier-map matching strategy was available.

    UNKNOWN   supplier_name did not match any known supplier.
              The supplier-map strategy was skipped for all line items;
              matching proceeded via UPC and name strategies only.
    """

    RESOLVED = "resolved"
    UNKNOWN  = "unknown"


@dataclass
class LineItemMatchResult:
    """
    Pairs one original UniversalLineItem with its MatchResult.

    The line_item reference is the original object from the invoice; it is
    never copied or mutated by the matching workflow.
    """

    line_item: UniversalLineItem
    match_result: MatchResult


@dataclass
class MatchedInvoice:
    """
    A UniversalInvoice together with the matching result for every line item.

    Fields
    ──────
    invoice             The original UniversalInvoice. Never mutated.
    supplier_id         Normalised supplier identifier (e.g. "breakthru"),
                        or None when supplier_resolution is UNKNOWN.
    supplier_resolution Whether the supplier was identified (RESOLVED / UNKNOWN).
    results             One LineItemMatchResult per line item in invoice.line_items,
                        in the same order.  Empty when the invoice has no line items.

    Convenience methods
    ───────────────────
    matched()       → results with status MATCHED
    needs_review()  → results with status REVIEW or AMBIGUOUS
    conflicts()     → results with status CONFLICT
    unmatched()     → results with status NO_MATCH
    summary()       → {MatchStatus: count} for all statuses (zeros included)
    """

    invoice: UniversalInvoice
    supplier_id: Optional[str]
    supplier_resolution: SupplierResolution
    results: list[LineItemMatchResult] = field(default_factory=list)

    # ── Convenience filters ───────────────────────────────────────────────────

    def matched(self) -> list[LineItemMatchResult]:
        """Line items with a deterministic single-product match (MATCHED)."""
        return [r for r in self.results if r.match_result.status == MatchStatus.MATCHED]

    def needs_review(self) -> list[LineItemMatchResult]:
        """Line items requiring human confirmation (REVIEW or AMBIGUOUS)."""
        return [
            r for r in self.results
            if r.match_result.status in (MatchStatus.REVIEW, MatchStatus.AMBIGUOUS)
        ]

    def conflicts(self) -> list[LineItemMatchResult]:
        """Line items where two deterministic sources disagree (CONFLICT)."""
        return [r for r in self.results if r.match_result.status == MatchStatus.CONFLICT]

    def unmatched(self) -> list[LineItemMatchResult]:
        """Line items with no candidates found above the review threshold (NO_MATCH)."""
        return [r for r in self.results if r.match_result.status == MatchStatus.NO_MATCH]

    def summary(self) -> dict[MatchStatus, int]:
        """
        Count of results per MatchStatus.

        All five statuses are always present in the returned dict (zeros
        included), so callers can inspect any status without a KeyError.
        """
        counts: dict[MatchStatus, int] = {s: 0 for s in MatchStatus}
        for r in self.results:
            counts[r.match_result.status] += 1
        return counts


# ── Workflow function ─────────────────────────────────────────────────────────


def match_invoice(
    invoice: UniversalInvoice,
    session: Session,
) -> MatchedInvoice:
    """
    Match every line item in a UniversalInvoice against the catalog.

    Args:
        invoice:  The extracted invoice.  Never mutated.  matched_pos_sku and
                  matched_pos_product_id on its line items are NOT written.
        session:  Open read-only SQLAlchemy session.  Never committed or rolled
                  back internally.

    Returns:
        MatchedInvoice with one LineItemMatchResult per line item in
        invoice.line_items (same order), plus resolved supplier metadata.

    Supplier-map strategy availability
    ───────────────────────────────────
    detect_supplier() is called once on invoice.supplier_name.  If a known
    supplier_id is found, it is passed to ProductMatcher.match() for every
    line item, enabling the supplier-map strategy.  If the supplier is
    unrecognised (supplier_id=None), matching still runs via UPC and name
    strategies; the returned MatchedInvoice has supplier_resolution=UNKNOWN
    so callers are aware the map strategy was unavailable.
    """
    supplier_id = detect_supplier(invoice.supplier_name or "")
    resolution = (
        SupplierResolution.RESOLVED if supplier_id is not None
        else SupplierResolution.UNKNOWN
    )

    matcher = ProductMatcher(session)
    results: list[LineItemMatchResult] = [
        LineItemMatchResult(
            line_item=item,
            match_result=matcher.match(item, supplier_id=supplier_id),
        )
        for item in invoice.line_items
    ]

    return MatchedInvoice(
        invoice=invoice,
        supplier_id=supplier_id,
        supplier_resolution=resolution,
        results=results,
    )
