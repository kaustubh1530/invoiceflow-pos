"""
Supplier-map product matching strategy.

Performs a read-only lookup of an existing verified supplier → catalog product
mapping using the repository's lookup() function.  No mappings are created,
updated, or deleted during matching.

A verified mapping returns a MatchCandidate with score=1.0 and
strategy="supplier_map", reflecting that a human already confirmed this
mapping at a prior point (verified_by / verified_at on the mapping row).

Safe handling of absent identifiers
─────────────────────────────────────
- None or blank supplier_id → returns None immediately.
- None or blank line_item.supplier_item_number → returns None immediately.

This avoids querying with empty strings, which would behave incorrectly
against the (supplier_id, supplier_item_num) unique index.
"""

from typing import Optional

from sqlalchemy.orm import Session

from app.models.line_item import UniversalLineItem
from app.pos.catalog.models import CatalogProduct
from app.pos.matching.models import MatchCandidate
from app.pos.matching.supplier_map.repository import lookup


def match_by_supplier_map(
    session: Session,
    line_item: UniversalLineItem,
    supplier_id: Optional[str],
) -> Optional[MatchCandidate]:
    """
    Look up a verified supplier mapping for this line item.

    Args:
        session:        Open Session. Never committed or rolled back internally.
        line_item:      The invoice line item. supplier_item_number is read;
                        never mutated.
        supplier_id:    Supplier identifier (e.g. "breakthru"). Must not be
                        blank.

    Returns:
        MatchCandidate(score=1.0, strategy="supplier_map") if a verified
        mapping exists for (supplier_id, line_item.supplier_item_number).
        None if no mapping exists or if either identifier is absent/blank.
    """
    if not supplier_id or not supplier_id.strip():
        return None
    item_num = line_item.supplier_item_number
    if not item_num or not item_num.strip():
        return None

    mapping = lookup(session, supplier_id.strip(), item_num.strip())
    if mapping is None:
        return None

    # Fetch the referenced catalog product to populate all candidate fields.
    # _require_catalog_product() in create_mapping() guarantees this product
    # exists; session.get() handles the lookup by PK.
    product = session.get(CatalogProduct, mapping.catalog_product_id)
    if product is None:
        # Defensive: should never happen unless the catalog row was deleted
        # out-of-band after the mapping was created.
        return None

    return MatchCandidate(
        catalog_product_id=product.id,
        main_upc=product.main_upc,
        item_name=product.item_name,
        size_name=product.size_name,
        score=1.0,
        strategy="supplier_map",
        explanation=(
            f"Verified supplier mapping: supplier_id={supplier_id!r}, "
            f"supplier_item_num={item_num.strip()!r} → "
            f"catalog product id={product.id} ({product.main_upc})."
        ),
    )
