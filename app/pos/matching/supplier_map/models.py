"""
SQLAlchemy 2.0 ORM model for the supplier → catalog product mapping table.

Design rules:
- Uses the same Base as CatalogProduct (app.pos.catalog.models.Base) so that
  both tables share one metadata and are created by a single create_all() call.
- catalog_product_id is a foreign key to catalog_products.id. The referenced
  row's main_upc remains the AdvEntPOS product identifier; this table never
  stores or uses PartNum as a product identity.
- (supplier_id, supplier_item_num) is the natural key for a mapping.
  supplier_id distinguishes e.g. "breakthru" from "southern_glazers" so that
  the same item number string from two different distributors never collides.
- verified_by and verified_at record who confirmed the mapping and when
  (UTC). Both are nullable so that the model can represent unverified
  candidates in future, though the repository enforces verification at
  creation time.
- notes is free-text annotation, e.g. "confirmed against 2026-11 invoice".
- The table is append-only in normal operation: existing catalog_products
  rows are never modified when mappings are created or updated.
"""

from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import DateTime, ForeignKey, Index, Integer, String, TypeDecorator, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from app.pos.catalog.models import Base


class UTCDateTime(TypeDecorator):
    """
    A DateTime column type that always returns timezone-aware UTC datetimes.

    Why this is needed
    ──────────────────
    SQLite stores datetimes as plain strings without timezone information
    (e.g. "2026-12-12 06:00:00.123456"). SQLAlchemy's built-in
    `DateTime(timezone=True)` does not change this behaviour for the pysqlite
    dialect: the value is stored identically to `DateTime` and is returned as
    a naive `datetime` on read.

    This decorator fixes the roundtrip by attaching `timezone.utc` to any
    naive value returned by the driver.  For databases that do return
    timezone-aware values (e.g. PostgreSQL `TIMESTAMP WITH TIME ZONE`), the
    value is normalised to UTC with `astimezone()`.

    All values written to this column should already be UTC.  The decorator
    does not shift timestamps — it only tags or normalises the timezone label.

    Usage
    ─────
        verified_at: Mapped[Optional[datetime]] = mapped_column(UTCDateTime)

    cache_ok = True is set because UTCDateTime has no instance-level state
    that would change its behaviour, satisfying SQLAlchemy's caching contract.
    """

    impl = DateTime(timezone=True)
    cache_ok = True

    def process_result_value(
        self, value: Optional[datetime], dialect
    ) -> Optional[datetime]:
        """Attach UTC tzinfo to values returned by the database driver."""
        if value is None:
            return None
        if value.tzinfo is None:
            # SQLite returns naive datetimes; reattach UTC.
            return value.replace(tzinfo=timezone.utc)
        # PostgreSQL or other drivers that return tz-aware values:
        # normalise to UTC in case the stored offset differs.
        return value.astimezone(timezone.utc)


class SupplierProductMap(Base):
    """
    One verified mapping from a supplier's item number to an AdvEntPOS catalog product.

    Example:
        supplier_id      = "breakthru"
        supplier_item_num = "BV-98765"
        catalog_product_id = 4231        # catalog_products.id for GREY GOOSE VODKA 750ML
    """

    __tablename__ = "supplier_product_map"

    # ── Primary key ───────────────────────────────────────────────
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)

    # ── Natural key (supplier identity + their item number) ───────
    supplier_id: Mapped[str] = mapped_column(
        String,
        nullable=False,
        comment="Supplier identifier, e.g. 'breakthru', 'southern_glazers'.",
    )
    supplier_item_num: Mapped[str] = mapped_column(
        String,
        nullable=False,
        comment=(
            "The supplier's own product item number as printed on their invoice. "
            "Never confuse with PartNum from catalog_products, which is a "
            "routing/distribution code, not a product identifier."
        ),
    )

    # ── Catalog reference ─────────────────────────────────────────
    catalog_product_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("catalog_products.id"),
        nullable=False,
        comment="FK to catalog_products.id. main_upc on that row is the POS identifier.",
    )

    # ── Verification provenance ───────────────────────────────────
    verified_by: Mapped[Optional[str]] = mapped_column(
        String,
        nullable=True,
        comment="Username or process name that confirmed this mapping.",
    )
    verified_at: Mapped[Optional[datetime]] = mapped_column(
        UTCDateTime,
        nullable=True,
        comment="UTC timestamp when the mapping was last verified or updated.",
    )

    # ── Optional annotation ───────────────────────────────────────
    notes: Mapped[Optional[str]] = mapped_column(
        String,
        nullable=True,
        comment="Free-text annotation, e.g. 'confirmed against Nov 2026 invoice'.",
    )

    __table_args__ = (
        # Prevent duplicate mappings for the same supplier item number.
        UniqueConstraint(
            "supplier_id",
            "supplier_item_num",
            name="uq_supplier_product_map_supplier_item",
        ),
        # Fast lookup by (supplier_id, supplier_item_num) — the primary query path.
        Index("ix_supplier_map_supplier_item", "supplier_id", "supplier_item_num"),
        # Reverse lookup: which supplier items point to a given catalog product?
        Index("ix_supplier_map_catalog_product", "catalog_product_id"),
    )

    def __repr__(self) -> str:
        return (
            f"SupplierProductMap(id={self.id!r}, "
            f"supplier_id={self.supplier_id!r}, "
            f"supplier_item_num={self.supplier_item_num!r}, "
            f"catalog_product_id={self.catalog_product_id!r})"
        )
