"""
UPC-based product matching strategy.

Two-phase lookup:

  1. Exact match — normalize the invoice UPC (whitespace-strip only; leading
     zeros preserved) and query catalog_products.main_upc for an exact hit.
     Returns a single candidate with score=1.0 and strategy="upc_exact".
     Variants are not attempted if the exact match succeeds.

  2. Variant match — if no exact hit is found, generate validated UPC variants
     via generate_upc_variants() and try each against the catalog.  Any hit
     returns a candidate with score=SCORE_UPC_VARIANT (< 1.0) and
     strategy="upc_variant".  Callers MUST treat these as REVIEW, never MATCHED.

Invariants
──────────
- The original line_item.upc_or_barcode is never modified.
- Variants are only generated for numeric strings whose check digit is valid;
  alphanumeric values, blank values, and invalid check digits produce no variants.
- Leading zeros are preserved throughout.
"""

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.line_item import UniversalLineItem
from app.pos.catalog.models import CatalogProduct
from app.pos.matching.models import MatchCandidate
from app.pos.matching.normalizer import generate_upc_variants, normalize_upc

# Score constants
SCORE_UPC_EXACT: float = 1.0
SCORE_UPC_VARIANT: float = 0.85


def match_by_upc(
    session: Session,
    line_item: UniversalLineItem,
) -> list[MatchCandidate]:
    """
    Match a line item's UPC against catalog main_upc values.

    Args:
        session:    Open Session. Never committed or rolled back internally.
        line_item:  The invoice line item. upc_or_barcode is read; never mutated.

    Returns:
        A list of MatchCandidate objects:
        - [single exact candidate]  if an exact UPC match is found.
        - [one or more variant candidates]  if one or more variants match.
        - []  if no match is found, UPC is absent, or UPC is non-numeric.

    The list never contains both exact and variant candidates: exact match
    short-circuits variant generation.
    """
    normalized = normalize_upc(line_item.upc_or_barcode)
    if normalized is None:
        return []

    # ── Phase 1: exact match ──────────────────────────────────────────────────
    product = session.scalar(
        select(CatalogProduct).where(CatalogProduct.main_upc == normalized)
    )
    if product is not None:
        return [
            MatchCandidate(
                catalog_product_id=product.id,
                main_upc=product.main_upc,
                item_name=product.item_name,
                size_name=product.size_name,
                score=SCORE_UPC_EXACT,
                strategy="upc_exact",
                explanation=f"Exact catalog UPC match: '{normalized}'.",
            )
        ]

    # ── Phase 2: variant match ────────────────────────────────────────────────
    variants = generate_upc_variants(normalized)
    candidates: list[MatchCandidate] = []
    for variant in variants:
        vproduct = session.scalar(
            select(CatalogProduct).where(CatalogProduct.main_upc == variant)
        )
        if vproduct is not None:
            candidates.append(
                MatchCandidate(
                    catalog_product_id=vproduct.id,
                    main_upc=vproduct.main_upc,
                    item_name=vproduct.item_name,
                    size_name=vproduct.size_name,
                    score=SCORE_UPC_VARIANT,
                    strategy="upc_variant",
                    explanation=(
                        f"UPC variant match: invoice UPC '{normalized}' → "
                        f"catalog UPC '{variant}'. Human confirmation required."
                    ),
                )
            )
    return candidates
