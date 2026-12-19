"""
Phase 3: Product matching engine package.

Matches extracted UniversalLineItem records against the AdvEntPOS catalog.

Public surface (by stage):
  Stage A — models, normalizer          (this commit)
  Stage B — supplier_map ORM + repo
  Stage C — matching strategies (upc, supplier_map, name)
  Stage D — ProductMatcher engine
  Stage E — match_invoice() workflow + MatchedInvoice output model
"""

from app.pos.matching.matched_invoice import (  # noqa: F401
    LineItemMatchResult,
    MatchedInvoice,
    SupplierResolution,
    match_invoice,
)
