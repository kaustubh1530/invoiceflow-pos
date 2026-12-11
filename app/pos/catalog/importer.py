"""
CSV → catalog database importer.

Public API:
    import_catalog(csv_path: Path, session: Session) -> ImportResult

Contract:
- The original CSV is never modified.
- The session is never committed internally. The caller decides when to commit.
- Duplicate MainUPC values within the same CSV are detected before any
  database writes. The first occurrence is used; subsequent duplicates
  are reported as errors and skipped.
- Rows with blank or NA MainUPC, or blank or NA ItemName, are skipped
  and reported as errors.
- Existing products (matched by MainUPC) are updated (upsert). Products
  absent from the new CSV are left untouched.
- All string fields are read as text. MainUPC and PartNum are never cast
  to integers.
- Monetary fields are stored as strings. Non-numeric values → None.
- total_qty_multi negative values are preserved.

Expected CSV columns (order-independent, matched by header name):
    MainUPC, ItemName, SizeName, PackName, Cost, ItemPrice,
    TotalQty_Multi, PartNum, Vintage, ItemTypeDesc, SalePrice
"""

import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.pos.catalog.models import CatalogProduct
from app.pos.catalog.validator import (
    normalize_integer,
    normalize_monetary,
    normalize_string,
)


# ── Result types ─────────────────────────────────────────────────────────────


@dataclass
class ImportError:
    """Details of a single skipped row."""

    row_number: int
    main_upc: Optional[str]
    reason: str

    def __str__(self) -> str:
        upc_str = repr(self.main_upc) if self.main_upc else "(blank)"
        return f"row {self.row_number}: {upc_str} — {self.reason}"


@dataclass
class ImportResult:
    """Summary of a completed catalog import run."""

    rows_total: int = 0
    rows_inserted: int = 0
    rows_updated: int = 0
    rows_skipped: int = 0
    errors: list[ImportError] = field(default_factory=list)

    @property
    def rows_processed(self) -> int:
        return self.rows_inserted + self.rows_updated

    def __str__(self) -> str:
        lines = [
            f"Import complete: {self.rows_total} rows read",
            f"  Inserted : {self.rows_inserted}",
            f"  Updated  : {self.rows_updated}",
            f"  Skipped  : {self.rows_skipped}",
        ]
        if self.errors:
            lines.append(f"  Errors ({len(self.errors)}):")
            for err in self.errors:
                lines.append(f"    {err}")
        return "\n".join(lines)


# ── Internal helpers ─────────────────────────────────────────────────────────


def _parse_row(
    raw_row: dict,
    row_number: int,
    source_filename: str,
    imported_at: datetime,
) -> tuple[Optional[dict], Optional[ImportError]]:
    """
    Validate and normalize one CSV row.

    Returns (data_dict, None) on success, or (None, ImportError) on failure.
    Does not touch the database.
    """
    main_upc = normalize_string(raw_row.get("MainUPC", ""))
    if not main_upc:
        return None, ImportError(
            row_number=row_number,
            main_upc=None,
            reason="blank or missing MainUPC",
        )

    item_name = normalize_string(raw_row.get("ItemName", ""))
    if not item_name:
        return None, ImportError(
            row_number=row_number,
            main_upc=main_upc,
            reason="blank or missing ItemName",
        )

    return {
        "main_upc": main_upc,
        "item_name": item_name,
        "size_name": normalize_string(raw_row.get("SizeName")),
        "pack_name": normalize_string(raw_row.get("PackName")),
        "cost": normalize_monetary(raw_row.get("Cost")),
        "item_price": normalize_monetary(raw_row.get("ItemPrice")),
        "sale_price": normalize_monetary(raw_row.get("SalePrice")),
        "total_qty_multi": normalize_integer(raw_row.get("TotalQty_Multi")),
        "part_num": normalize_string(raw_row.get("PartNum")),
        "vintage": normalize_string(raw_row.get("Vintage")),
        "item_type_desc": normalize_string(raw_row.get("ItemTypeDesc")),
        "source_filename": source_filename,
        "imported_at": imported_at,
    }, None


# ── Public API ───────────────────────────────────────────────────────────────


def import_catalog(csv_path: Path, session: Session) -> ImportResult:
    """
    Import or update catalog products from a CSV file.

    Pass an open Session. This function never calls session.commit().
    Call session.commit() after inspecting the result if you want to persist.

    Args:
        csv_path: Path to the AdvEntPOS catalog CSV export.
        session:  Open SQLAlchemy Session against the catalog database.

    Returns:
        ImportResult with counts and per-row error details.
    """
    result = ImportResult()
    source_filename = csv_path.name
    imported_at = datetime.now(timezone.utc)

    # ── Pass 1: read and validate every row ──────────────────────
    # Open with utf-8-sig to handle optional BOM from Windows POS exports.
    parsed_rows: list[tuple[int, dict]] = []

    with csv_path.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        for row_number, raw_row in enumerate(reader, start=2):  # row 1 = header
            result.rows_total += 1
            data, error = _parse_row(raw_row, row_number, source_filename, imported_at)
            if error:
                result.rows_skipped += 1
                result.errors.append(error)
            else:
                parsed_rows.append((row_number, data))

    # ── Pass 2: detect within-CSV duplicate MainUPC values ───────
    # The first occurrence of a UPC proceeds; all subsequent occurrences
    # are reported as errors and excluded from database writes.
    seen_upcs: dict[str, int] = {}  # upc → first row_number
    deduped_rows: list[tuple[int, dict]] = []

    for row_number, data in parsed_rows:
        upc = data["main_upc"]
        if upc in seen_upcs:
            result.rows_skipped += 1
            result.errors.append(ImportError(
                row_number=row_number,
                main_upc=upc,
                reason=(
                    f"duplicate MainUPC in this CSV "
                    f"(first seen at row {seen_upcs[upc]})"
                ),
            ))
        else:
            seen_upcs[upc] = row_number
            deduped_rows.append((row_number, data))

    # ── Pass 3: upsert into the database ─────────────────────────
    for _row_number, data in deduped_rows:
        upc = data["main_upc"]
        existing = session.scalar(
            select(CatalogProduct).where(CatalogProduct.main_upc == upc)
        )
        if existing is not None:
            for key, value in data.items():
                setattr(existing, key, value)
            result.rows_updated += 1
        else:
            session.add(CatalogProduct(**data))
            result.rows_inserted += 1

    return result
