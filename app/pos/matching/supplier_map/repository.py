"""
Repository functions for the supplier_product_map table.

All functions accept a caller-provided SQLAlchemy Session and never call
session.commit() or session.rollback(). The caller owns the transaction.

Exceptions
──────────
DuplicateMappingError
    Raised by create_mapping() when (supplier_id, supplier_item_num) already
    has an entry in supplier_product_map.

CatalogProductNotFoundError
    Raised by create_mapping() and update_mapping() when catalog_product_id
    does not correspond to any row in catalog_products.

Architecture notes
──────────────────
- PartNum from catalog_products is a supplier routing code (e.g. "NDC",
  "WWL"), not a product identifier, and is never read or written here.
- supplier_item_num stores the distributor's own product number as printed
  on their invoice (e.g. a Breakthru item_number). It has no relationship
  to PartNum.
- catalog_product_id references catalog_products.id, whose main_upc remains
  the AdvEntPOS product identifier. This table adds a supplier-to-catalog
  bridge; it never modifies catalog records.
"""

from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.pos.catalog.models import CatalogProduct
from app.pos.matching.supplier_map.models import SupplierProductMap


# ── Exceptions ────────────────────────────────────────────────────────────────


class DuplicateMappingError(Exception):
    """
    Raised when create_mapping() finds an existing entry for
    (supplier_id, supplier_item_num).
    """


class CatalogProductNotFoundError(Exception):
    """
    Raised when the provided catalog_product_id does not exist in
    catalog_products.
    """


# ── Internal helpers ──────────────────────────────────────────────────────────


def _require_catalog_product(session: Session, catalog_product_id: int) -> None:
    """
    Raise CatalogProductNotFoundError if catalog_product_id is absent.

    Uses a lightweight scalar select on the PK column so no full row is
    loaded. Never modifies catalog_products.
    """
    exists = session.scalar(
        select(CatalogProduct.id).where(CatalogProduct.id == catalog_product_id)
    )
    if exists is None:
        raise CatalogProductNotFoundError(
            f"catalog_product_id={catalog_product_id!r} does not exist "
            f"in catalog_products."
        )


# ── Public API ────────────────────────────────────────────────────────────────


def lookup(
    session: Session,
    supplier_id: str,
    supplier_item_num: str,
) -> Optional[SupplierProductMap]:
    """
    Return the mapping for (supplier_id, supplier_item_num), or None if absent.

    This is the hot path called on every invoice line item that has a
    supplier item number, so it uses a direct equality query on the
    (supplier_id, supplier_item_num) index.
    """
    return session.scalar(
        select(SupplierProductMap).where(
            SupplierProductMap.supplier_id == supplier_id,
            SupplierProductMap.supplier_item_num == supplier_item_num,
        )
    )


def list_for_supplier(
    session: Session,
    supplier_id: str,
) -> list[SupplierProductMap]:
    """
    Return all mappings for a given supplier, ordered by supplier_item_num.

    Useful for reviewing or auditing the full set of confirmed matches for
    one distributor.
    """
    return list(
        session.scalars(
            select(SupplierProductMap)
            .where(SupplierProductMap.supplier_id == supplier_id)
            .order_by(SupplierProductMap.supplier_item_num)
        ).all()
    )


def create_mapping(
    session: Session,
    *,
    supplier_id: str,
    supplier_item_num: str,
    catalog_product_id: int,
    verified_by: str,
    notes: Optional[str] = None,
) -> SupplierProductMap:
    """
    Create a new verified supplier → catalog product mapping.

    Validates that:
    - catalog_product_id exists in catalog_products.
    - No mapping for (supplier_id, supplier_item_num) already exists.

    Sets verified_at to the current UTC time.

    Args:
        session:            Open Session. Never committed internally.
        supplier_id:        Supplier identifier, e.g. "breakthru".
        supplier_item_num:  Supplier's item number from the invoice.
        catalog_product_id: PK of the target row in catalog_products.
        verified_by:        Name of the user or process confirming the match.
        notes:              Optional free-text annotation.

    Returns:
        The newly created SupplierProductMap instance (pending, not committed).

    Raises:
        CatalogProductNotFoundError: catalog_product_id is not in catalog_products.
        DuplicateMappingError:       (supplier_id, supplier_item_num) already mapped.
    """
    _require_catalog_product(session, catalog_product_id)

    existing = lookup(session, supplier_id, supplier_item_num)
    if existing is not None:
        raise DuplicateMappingError(
            f"A mapping already exists for supplier_id={supplier_id!r}, "
            f"supplier_item_num={supplier_item_num!r} "
            f"(currently → catalog_product_id={existing.catalog_product_id!r}). "
            f"Use update_mapping() to change an existing mapping."
        )

    mapping = SupplierProductMap(
        supplier_id=supplier_id,
        supplier_item_num=supplier_item_num,
        catalog_product_id=catalog_product_id,
        verified_by=verified_by,
        verified_at=datetime.now(timezone.utc),
        notes=notes,
    )
    session.add(mapping)
    return mapping


def update_mapping(
    session: Session,
    mapping: SupplierProductMap,
    *,
    catalog_product_id: Optional[int] = None,
    verified_by: Optional[str] = None,
    notes: Optional[str] = None,
) -> SupplierProductMap:
    """
    Update mutable fields on an existing mapping.

    Only non-None keyword arguments are applied. The natural key fields
    (supplier_id, supplier_item_num) are identity fields and cannot be
    changed; create a new mapping if the item number itself changes.

    verified_at is always refreshed to the current UTC time when this
    function is called, regardless of which fields are updated, so that
    the timestamp reflects when the mapping was last reviewed.

    Note: passing notes=None means "do not change notes". To clear notes
    entirely, set mapping.notes = None directly on the ORM instance before
    calling session.flush() or session.commit().

    Args:
        session:            Open Session. Never committed internally.
        mapping:            The SupplierProductMap instance to update.
        catalog_product_id: New catalog product reference, if changing.
        verified_by:        New verifier name, if changing.
        notes:              New annotation text, if changing.

    Returns:
        The updated mapping instance (pending, not committed).

    Raises:
        CatalogProductNotFoundError: new catalog_product_id is not valid.
    """
    if catalog_product_id is not None:
        _require_catalog_product(session, catalog_product_id)
        mapping.catalog_product_id = catalog_product_id

    if verified_by is not None:
        mapping.verified_by = verified_by

    if notes is not None:
        mapping.notes = notes

    # Always refresh the timestamp to track when this mapping was last touched.
    mapping.verified_at = datetime.now(timezone.utc)
    return mapping
