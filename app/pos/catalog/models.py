"""
SQLAlchemy 2.0 ORM model for the local AdvEntPOS product catalog.

Design rules:
- main_upc is the primary product identifier. It is stored as a string
  and must never be cast to an integer. Leading zeros and non-numeric
  values (e.g. "HOUSE-001", "000000000001") are preserved exactly.
- part_num is a supplier routing code (e.g. "NDC", "WWL"). It is stored
  verbatim and must never be treated as a product SKU.
- Monetary fields (cost, item_price, sale_price) are stored as Optional[str]
  so that exact decimal values survive round-trips without floating-point
  error. Non-numeric source values are stored as None.
- total_qty_multi is current on-hand inventory. Negative values are valid
  (back-orders or adjustments) and must be preserved as-is.
- source_filename records the basename of the CSV that last updated each row.
- imported_at is set by the caller (importer.py) at import time, UTC.
"""

from datetime import datetime
from typing import Optional

from sqlalchemy import DateTime, Index, Integer, String
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class CatalogProduct(Base):
    """One product row from the AdvEntPOS catalog export."""

    __tablename__ = "catalog_products"

    # ── Internal primary key ──────────────────────────────────────
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)

    # ── Product identifier (unique; must stay a string) ───────────
    main_upc: Mapped[str] = mapped_column(String, nullable=False, unique=True)

    # ── Required fields ───────────────────────────────────────────
    item_name: Mapped[str] = mapped_column(String, nullable=False)

    # ── Optional descriptive fields ───────────────────────────────
    size_name: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    pack_name: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    vintage: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    item_type_desc: Mapped[Optional[str]] = mapped_column(String, nullable=True)

    # ── Supplier routing code (not a SKU) ────────────────────────
    part_num: Mapped[Optional[str]] = mapped_column(String, nullable=True)

    # ── Monetary fields (stored as strings; None if non-numeric) ─
    cost: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    item_price: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    sale_price: Mapped[Optional[str]] = mapped_column(String, nullable=True)

    # ── Inventory quantity (negative values are valid) ────────────
    total_qty_multi: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    # ── Import provenance ─────────────────────────────────────────
    source_filename: Mapped[str] = mapped_column(String, nullable=False)
    imported_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)

    __table_args__ = (
        Index("ix_catalog_products_main_upc", "main_upc"),
        Index("ix_catalog_products_part_num", "part_num"),
    )

    def __repr__(self) -> str:
        return (
            f"CatalogProduct(id={self.id!r}, main_upc={self.main_upc!r}, "
            f"item_name={self.item_name!r}, part_num={self.part_num!r})"
        )
