"""
Tests for SQLite foreign-key enforcement in create_catalog_engine().

Background
──────────
SQLite ignores FK constraints by default. create_catalog_engine() registers a
`connect` event listener that issues `PRAGMA foreign_keys=ON` for every new
SQLite connection. These tests confirm that:

  1. The pragma is active on connections returned by the engine.
  2. Inserting a mapping with a valid catalog_product_id succeeds.
  3. A direct INSERT with a nonexistent catalog_product_id raises IntegrityError,
     proving the DB-level constraint now fires even when the application-level
     _require_catalog_product() check is bypassed.
  4. Existing catalog rows are unaffected by FK-enforcement being enabled.

All tests use isolated in-memory SQLite engines created with
create_catalog_engine("sqlite:///:memory:") to avoid touching data/catalog.db.
"""

from datetime import datetime, timezone

import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.pos.catalog.database import create_catalog_engine
from app.pos.catalog.models import CatalogProduct
from app.pos.matching.supplier_map.models import SupplierProductMap


# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def engine():
    return create_catalog_engine("sqlite:///:memory:")


@pytest.fixture()
def session(engine):
    with Session(engine) as s:
        s.begin()
        try:
            yield s
        finally:
            s.rollback()


@pytest.fixture()
def catalog_product(session) -> CatalogProduct:
    p = CatalogProduct(
        main_upc="012345678905",
        item_name="GREY GOOSE VODKA",
        size_name="750 ML",
        part_num="NDC",
        source_filename="test_fixture",
        imported_at=datetime.now(timezone.utc),
    )
    session.add(p)
    session.flush()
    return p


# ── Test 1: PRAGMA foreign_keys is enabled ────────────────────────────────────


def test_pragma_foreign_keys_is_one(engine):
    """
    Every new connection from the engine must report PRAGMA foreign_keys = 1.
    """
    with engine.connect() as conn:
        result = conn.execute(text("PRAGMA foreign_keys")).scalar()
    assert result == 1, f"Expected PRAGMA foreign_keys=1 but got {result!r}"


# ── Test 2: Valid FK insert succeeds ──────────────────────────────────────────


def test_valid_catalog_product_id_accepted(session, catalog_product):
    """
    An ORM-level insert with a real catalog_product_id must succeed.
    """
    mapping = SupplierProductMap(
        supplier_id="probe",
        supplier_item_num="ITEM-VALID",
        catalog_product_id=catalog_product.id,
        verified_by="test",
        verified_at=datetime.now(timezone.utc),
    )
    session.add(mapping)
    session.flush()   # must not raise
    assert mapping.id is not None


# ── Test 3: Invalid FK insert raises IntegrityError ───────────────────────────


def test_invalid_catalog_product_id_raises_integrity_error(engine):
    """
    A raw INSERT with a nonexistent catalog_product_id must raise IntegrityError.

    This bypasses the application-level _require_catalog_product() check to
    confirm that the DB-level FK constraint is enforced by SQLite.
    """
    with engine.connect() as conn:
        # Insert a real catalog product so the table is not empty.
        conn.execute(text("""
            INSERT INTO catalog_products
                (main_upc, item_name, size_name, part_num, source_filename, imported_at)
            VALUES ('999999999999', 'FK PROBE', '750 ML', 'NDC', 'probe',
                    '2026-01-01 00:00:00')
        """))
        conn.commit()

    with engine.connect() as conn:
        with pytest.raises(IntegrityError, match="FOREIGN KEY"):
            conn.execute(text("""
                INSERT INTO supplier_product_map
                    (supplier_id, supplier_item_num, catalog_product_id,
                     verified_by, verified_at)
                VALUES ('probe', 'ITEM-BAD-FK', 99999, 'probe_user',
                        '2026-01-01 00:00:00')
            """))
            conn.commit()


# ── Test 4: Existing catalog records remain intact ────────────────────────────


def test_existing_catalog_records_intact_after_fk_enforcement(engine):
    """
    Enabling PRAGMA foreign_keys must not alter existing catalog_products rows.

    Inserts one product, re-opens the connection (triggering a new PRAGMA call),
    and verifies the product is still present and unmodified.
    """
    upc = "111111111117"
    with Session(engine) as s:
        s.add(CatalogProduct(
            main_upc=upc,
            item_name="PRAGMA SAFE PRODUCT",
            size_name="750 ML",
            part_num="NDC",
            source_filename="test_fixture",
            imported_at=datetime.now(timezone.utc),
        ))
        s.commit()

    # Open a fresh connection — PRAGMA fires again on this connection.
    with Session(engine) as s:
        from sqlalchemy import select
        product = s.scalar(
            select(CatalogProduct).where(CatalogProduct.main_upc == upc)
        )
        assert product is not None
        assert product.item_name == "PRAGMA SAFE PRODUCT"
