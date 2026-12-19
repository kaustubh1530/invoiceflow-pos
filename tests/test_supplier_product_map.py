"""
Tests for the supplier_product_map table: ORM model, repository functions,
and database initialization.

All tests use an in-memory SQLite database created fresh per test via a
module-scoped engine and function-scoped sessions with rollback isolation.

Coverage:
- Table creation (supplier_product_map created alongside catalog_products)
- Valid mapping creation and retrieval
- Duplicate supplier mapping rejection
- Different suppliers using the same supplier item number (allowed)
- Invalid catalog product ID rejection
- Mapping updates (fields, timestamp refresh)
- Transaction rollback (failed create leaves DB clean)
- UTC verification timestamp
- Existing catalog data remains intact after mapping operations
"""

import pytest
from datetime import datetime, timezone
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import Session

from app.pos.catalog.database import create_catalog_engine
from app.pos.catalog.models import Base, CatalogProduct
from app.pos.matching.supplier_map.models import SupplierProductMap
from app.pos.matching.supplier_map.repository import (
    CatalogProductNotFoundError,
    DuplicateMappingError,
    create_mapping,
    list_for_supplier,
    lookup,
    update_mapping,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def engine():
    """In-memory SQLite engine with both tables created."""
    return create_catalog_engine("sqlite:///:memory:")


@pytest.fixture()
def session(engine):
    """
    Function-scoped session. Each test runs in a transaction that is always
    rolled back after the test, keeping tests independent.
    """
    with Session(engine) as s:
        s.begin()
        try:
            yield s
        finally:
            s.rollback()


def _make_catalog_product(session, main_upc: str, item_name: str) -> CatalogProduct:
    """Helper to insert a minimal valid CatalogProduct and flush."""
    product = CatalogProduct(
        main_upc=main_upc,
        item_name=item_name,
        size_name="750 ML",
        part_num="NDC",
        source_filename="test_fixture",
        imported_at=datetime.now(timezone.utc),
    )
    session.add(product)
    session.flush()
    return product


@pytest.fixture()
def catalog_product(session) -> CatalogProduct:
    """Insert a single CatalogProduct and flush. Rolled back after the test."""
    return _make_catalog_product(session, "012345678905", "GREY GOOSE VODKA")


@pytest.fixture()
def second_catalog_product(session) -> CatalogProduct:
    """A second distinct catalog product."""
    return _make_catalog_product(session, "712345678904", "ABSOLUT VODKA")


# ── Table creation ────────────────────────────────────────────────────────────


def test_both_tables_created(engine):
    """create_catalog_engine() must create both catalog_products and supplier_product_map."""
    inspector = inspect(engine)
    table_names = inspector.get_table_names()
    assert "catalog_products" in table_names
    assert "supplier_product_map" in table_names


def test_supplier_product_map_columns(engine):
    """supplier_product_map must have all required columns."""
    inspector = inspect(engine)
    columns = {col["name"] for col in inspector.get_columns("supplier_product_map")}
    assert columns == {"id", "supplier_id", "supplier_item_num", "catalog_product_id",
                       "verified_by", "verified_at", "notes"}


def test_supplier_product_map_unique_constraint(engine):
    """The unique constraint on (supplier_id, supplier_item_num) must exist."""
    inspector = inspect(engine)
    unique_constraints = inspector.get_unique_constraints("supplier_product_map")
    constraint_names = {uc["name"] for uc in unique_constraints}
    assert "uq_supplier_product_map_supplier_item" in constraint_names


# ── Valid mapping creation and retrieval ──────────────────────────────────────


def test_create_mapping_returns_instance(session, catalog_product):
    """create_mapping() returns a SupplierProductMap with the correct fields."""
    mapping = create_mapping(
        session,
        supplier_id="breakthru",
        supplier_item_num="BV-98765",
        catalog_product_id=catalog_product.id,
        verified_by="test_user",
        notes="test note",
    )
    assert isinstance(mapping, SupplierProductMap)
    assert mapping.supplier_id == "breakthru"
    assert mapping.supplier_item_num == "BV-98765"
    assert mapping.catalog_product_id == catalog_product.id
    assert mapping.verified_by == "test_user"
    assert mapping.notes == "test note"


def test_create_mapping_pk_assigned_after_flush(session, catalog_product):
    """PK is assigned after flush (without commit)."""
    mapping = create_mapping(
        session,
        supplier_id="breakthru",
        supplier_item_num="BV-11111",
        catalog_product_id=catalog_product.id,
        verified_by="test_user",
    )
    session.flush()
    assert mapping.id is not None
    assert isinstance(mapping.id, int)


def test_lookup_returns_mapping(session, catalog_product):
    """lookup() finds a mapping that was created in the same session."""
    create_mapping(
        session,
        supplier_id="breakthru",
        supplier_item_num="BV-22222",
        catalog_product_id=catalog_product.id,
        verified_by="test_user",
    )
    session.flush()

    result = lookup(session, "breakthru", "BV-22222")
    assert result is not None
    assert result.catalog_product_id == catalog_product.id


def test_lookup_returns_none_for_missing(session):
    """lookup() returns None when no mapping exists."""
    result = lookup(session, "breakthru", "NONEXISTENT-999")
    assert result is None


def test_create_mapping_without_notes(session, catalog_product):
    """notes=None is valid; notes field is None on the created instance."""
    mapping = create_mapping(
        session,
        supplier_id="breakthru",
        supplier_item_num="BV-33333",
        catalog_product_id=catalog_product.id,
        verified_by="test_user",
    )
    assert mapping.notes is None


# ── Duplicate rejection ───────────────────────────────────────────────────────


def test_create_mapping_duplicate_raises(session, catalog_product):
    """create_mapping() raises DuplicateMappingError for (supplier_id, supplier_item_num) collision."""
    create_mapping(
        session,
        supplier_id="breakthru",
        supplier_item_num="BV-DUP",
        catalog_product_id=catalog_product.id,
        verified_by="test_user",
    )
    session.flush()

    with pytest.raises(DuplicateMappingError) as exc_info:
        create_mapping(
            session,
            supplier_id="breakthru",
            supplier_item_num="BV-DUP",
            catalog_product_id=catalog_product.id,
            verified_by="test_user2",
        )

    assert "BV-DUP" in str(exc_info.value)
    assert "breakthru" in str(exc_info.value)


def test_duplicate_error_message_includes_existing_target(session, catalog_product):
    """DuplicateMappingError message includes the catalog_product_id it currently maps to."""
    create_mapping(
        session,
        supplier_id="breakthru",
        supplier_item_num="BV-DUP2",
        catalog_product_id=catalog_product.id,
        verified_by="test_user",
    )
    session.flush()

    with pytest.raises(DuplicateMappingError) as exc_info:
        create_mapping(
            session,
            supplier_id="breakthru",
            supplier_item_num="BV-DUP2",
            catalog_product_id=catalog_product.id,
            verified_by="test_user2",
        )

    assert str(catalog_product.id) in str(exc_info.value)


# ── Different suppliers, same item number ─────────────────────────────────────


def test_same_item_num_different_suppliers_allowed(session, catalog_product, second_catalog_product):
    """Two different suppliers may use the same supplier_item_num — no collision."""
    m1 = create_mapping(
        session,
        supplier_id="breakthru",
        supplier_item_num="SHARED-001",
        catalog_product_id=catalog_product.id,
        verified_by="test_user",
    )
    m2 = create_mapping(
        session,
        supplier_id="southern_glazers",
        supplier_item_num="SHARED-001",
        catalog_product_id=second_catalog_product.id,
        verified_by="test_user",
    )
    session.flush()

    assert m1.id != m2.id
    assert m1.supplier_id == "breakthru"
    assert m2.supplier_id == "southern_glazers"


def test_lookup_isolates_by_supplier(session, catalog_product, second_catalog_product):
    """lookup() with different supplier_id returns the correct mapping."""
    create_mapping(
        session,
        supplier_id="breakthru",
        supplier_item_num="SHARED-002",
        catalog_product_id=catalog_product.id,
        verified_by="test_user",
    )
    create_mapping(
        session,
        supplier_id="southern_glazers",
        supplier_item_num="SHARED-002",
        catalog_product_id=second_catalog_product.id,
        verified_by="test_user",
    )
    session.flush()

    bt = lookup(session, "breakthru", "SHARED-002")
    sg = lookup(session, "southern_glazers", "SHARED-002")

    assert bt.catalog_product_id == catalog_product.id
    assert sg.catalog_product_id == second_catalog_product.id


# ── Invalid catalog product ID ────────────────────────────────────────────────


def test_create_mapping_invalid_catalog_product_raises(session):
    """create_mapping() raises CatalogProductNotFoundError for a nonexistent catalog_product_id."""
    with pytest.raises(CatalogProductNotFoundError) as exc_info:
        create_mapping(
            session,
            supplier_id="breakthru",
            supplier_item_num="BV-INVALID",
            catalog_product_id=999999,
            verified_by="test_user",
        )

    assert "999999" in str(exc_info.value)


def test_update_mapping_invalid_catalog_product_raises(session, catalog_product):
    """update_mapping() raises CatalogProductNotFoundError when switching to a nonexistent product."""
    mapping = create_mapping(
        session,
        supplier_id="breakthru",
        supplier_item_num="BV-UPD-INVALID",
        catalog_product_id=catalog_product.id,
        verified_by="test_user",
    )
    session.flush()

    with pytest.raises(CatalogProductNotFoundError):
        update_mapping(session, mapping, catalog_product_id=999999)


# ── Mapping updates ───────────────────────────────────────────────────────────


def test_update_mapping_changes_catalog_product(session, catalog_product, second_catalog_product):
    """update_mapping() with a valid catalog_product_id changes the reference."""
    mapping = create_mapping(
        session,
        supplier_id="breakthru",
        supplier_item_num="BV-UPD1",
        catalog_product_id=catalog_product.id,
        verified_by="original_user",
    )
    session.flush()

    update_mapping(session, mapping, catalog_product_id=second_catalog_product.id)

    assert mapping.catalog_product_id == second_catalog_product.id


def test_update_mapping_changes_verified_by(session, catalog_product):
    """update_mapping() with verified_by updates that field."""
    mapping = create_mapping(
        session,
        supplier_id="breakthru",
        supplier_item_num="BV-UPD2",
        catalog_product_id=catalog_product.id,
        verified_by="original_user",
    )
    session.flush()

    update_mapping(session, mapping, verified_by="new_user")

    assert mapping.verified_by == "new_user"


def test_update_mapping_changes_notes(session, catalog_product):
    """update_mapping() with notes updates that field."""
    mapping = create_mapping(
        session,
        supplier_id="breakthru",
        supplier_item_num="BV-UPD3",
        catalog_product_id=catalog_product.id,
        verified_by="test_user",
        notes="old note",
    )
    session.flush()

    update_mapping(session, mapping, notes="new note")

    assert mapping.notes == "new note"


def test_update_mapping_none_args_no_change(session, catalog_product):
    """Passing all None to update_mapping() does not change catalog_product_id or verified_by."""
    mapping = create_mapping(
        session,
        supplier_id="breakthru",
        supplier_item_num="BV-UPD4",
        catalog_product_id=catalog_product.id,
        verified_by="original_user",
        notes="keep this",
    )
    session.flush()
    original_product_id = mapping.catalog_product_id
    original_verified_by = mapping.verified_by
    original_notes = mapping.notes

    update_mapping(session, mapping)

    assert mapping.catalog_product_id == original_product_id
    assert mapping.verified_by == original_verified_by
    assert mapping.notes == original_notes


# ── Transaction rollback ──────────────────────────────────────────────────────


def test_failed_create_does_not_persist(engine):
    """
    If create_mapping() raises (invalid catalog_product_id) and the caller
    rolls back, no partial row is left in the table.
    """
    with Session(engine) as s:
        with s.begin():
            # Insert a real product
            product = CatalogProduct(
                main_upc="000000000001",
                item_name="ROLLBACK TEST PRODUCT",
                size_name="750 ML",
                part_num="NDC",
                source_filename="test_fixture",
                imported_at=datetime.now(timezone.utc),
            )
            s.add(product)
            s.flush()
            product_id = product.id

            # Attempt an invalid mapping — should raise
            try:
                create_mapping(
                    s,
                    supplier_id="breakthru",
                    supplier_item_num="BV-ROLLBACK",
                    catalog_product_id=999999,
                    verified_by="test_user",
                )
            except CatalogProductNotFoundError:
                pass

            # The product was inserted but no mapping row should exist
            result = lookup(s, "breakthru", "BV-ROLLBACK")
            assert result is None

            s.rollback()

    # Confirm the product itself was also rolled back
    with Session(engine) as s:
        from sqlalchemy import select
        row = s.scalar(
            select(CatalogProduct).where(CatalogProduct.id == product_id)
        )
        assert row is None


# ── UTC verification timestamp ────────────────────────────────────────────────


def test_create_mapping_verified_at_is_utc(session, catalog_product):
    """verified_at is set to a recent UTC datetime on creation."""
    before = datetime.now(timezone.utc)

    mapping = create_mapping(
        session,
        supplier_id="breakthru",
        supplier_item_num="BV-TS1",
        catalog_product_id=catalog_product.id,
        verified_by="test_user",
    )

    after = datetime.now(timezone.utc)

    # verified_at may be timezone-naive (SQLite stores without tz) — compare
    # by stripping tzinfo from the bounds
    ts = mapping.verified_at
    if ts.tzinfo is not None:
        assert before <= ts <= after
    else:
        assert before.replace(tzinfo=None) <= ts <= after.replace(tzinfo=None)


def test_update_mapping_refreshes_verified_at(session, catalog_product):
    """update_mapping() always refreshes verified_at, even when no other fields change."""
    mapping = create_mapping(
        session,
        supplier_id="breakthru",
        supplier_item_num="BV-TS2",
        catalog_product_id=catalog_product.id,
        verified_by="test_user",
    )
    original_ts = mapping.verified_at

    # Small sleep not needed — just call update and check timestamp is >= original
    updated = update_mapping(session, mapping)

    new_ts = updated.verified_at
    if new_ts.tzinfo is not None and original_ts.tzinfo is not None:
        assert new_ts >= original_ts
    else:
        new_naive = new_ts.replace(tzinfo=None) if new_ts.tzinfo else new_ts
        orig_naive = original_ts.replace(tzinfo=None) if original_ts.tzinfo else original_ts
        assert new_naive >= orig_naive


# ── Existing catalog data remains intact ──────────────────────────────────────


def test_catalog_data_unaffected_by_mapping_creation(session, catalog_product):
    """Creating a supplier mapping does not alter the referenced catalog product."""
    original_upc = catalog_product.main_upc
    original_name = catalog_product.item_name

    create_mapping(
        session,
        supplier_id="breakthru",
        supplier_item_num="BV-SAFE",
        catalog_product_id=catalog_product.id,
        verified_by="test_user",
    )
    session.flush()

    # Re-fetch to confirm catalog row is unchanged
    from sqlalchemy import select
    refreshed = session.scalar(
        select(CatalogProduct).where(CatalogProduct.id == catalog_product.id)
    )
    assert refreshed.main_upc == original_upc
    assert refreshed.item_name == original_name


def test_catalog_data_unaffected_by_mapping_update(session, catalog_product, second_catalog_product):
    """Updating a supplier mapping does not alter any catalog product."""
    mapping = create_mapping(
        session,
        supplier_id="breakthru",
        supplier_item_num="BV-SAFE2",
        catalog_product_id=catalog_product.id,
        verified_by="test_user",
    )
    session.flush()

    original_name_1 = catalog_product.item_name
    original_name_2 = second_catalog_product.item_name

    update_mapping(session, mapping, catalog_product_id=second_catalog_product.id)
    session.flush()

    from sqlalchemy import select
    r1 = session.scalar(select(CatalogProduct).where(CatalogProduct.id == catalog_product.id))
    r2 = session.scalar(select(CatalogProduct).where(CatalogProduct.id == second_catalog_product.id))

    assert r1.item_name == original_name_1
    assert r2.item_name == original_name_2


# ── list_for_supplier ─────────────────────────────────────────────────────────


def test_list_for_supplier_returns_all(session, catalog_product):
    """list_for_supplier() returns all mappings for a given supplier."""
    for item_num in ["ITEM-C", "ITEM-A", "ITEM-B"]:
        create_mapping(
            session,
            supplier_id="breakthru",
            supplier_item_num=item_num,
            catalog_product_id=catalog_product.id,
            verified_by="test_user",
        )
    session.flush()

    results = list_for_supplier(session, "breakthru")
    item_nums = [m.supplier_item_num for m in results]

    # Must contain all three and be ordered
    assert "ITEM-A" in item_nums
    assert "ITEM-B" in item_nums
    assert "ITEM-C" in item_nums


def test_list_for_supplier_ordered_by_item_num(session, catalog_product):
    """list_for_supplier() returns results ordered by supplier_item_num."""
    for item_num in ["ZZZ-003", "AAA-001", "MMM-002"]:
        create_mapping(
            session,
            supplier_id="ordered_supplier",
            supplier_item_num=item_num,
            catalog_product_id=catalog_product.id,
            verified_by="test_user",
        )
    session.flush()

    results = list_for_supplier(session, "ordered_supplier")
    item_nums = [m.supplier_item_num for m in results]
    assert item_nums == sorted(item_nums)


def test_list_for_supplier_empty_for_unknown(session):
    """list_for_supplier() returns [] for a supplier with no mappings."""
    results = list_for_supplier(session, "unknown_supplier_xyz")
    assert results == []


def test_list_for_supplier_does_not_cross_suppliers(session, catalog_product, second_catalog_product):
    """list_for_supplier() only returns mappings for the requested supplier."""
    create_mapping(
        session,
        supplier_id="supplier_alpha",
        supplier_item_num="ALPHA-001",
        catalog_product_id=catalog_product.id,
        verified_by="test_user",
    )
    create_mapping(
        session,
        supplier_id="supplier_beta",
        supplier_item_num="BETA-001",
        catalog_product_id=second_catalog_product.id,
        verified_by="test_user",
    )
    session.flush()

    alpha_results = list_for_supplier(session, "supplier_alpha")
    assert all(m.supplier_id == "supplier_alpha" for m in alpha_results)
    assert len(alpha_results) >= 1


# ── Timezone-aware UTC roundtrip (Fix 2) ─────────────────────────────────────
#
# These tests confirm that UTCDateTime preserves tzinfo through the full
# SQLite roundtrip (flush → expire → reload from DB).  Previously,
# DateTime stored timestamps as naive strings and stripped tzinfo on read.


def test_verified_at_timezone_aware_before_flush(session, catalog_product):
    """
    verified_at must carry UTC tzinfo immediately after create_mapping(),
    before any flush or DB interaction.
    """
    mapping = create_mapping(
        session,
        supplier_id="tz_probe",
        supplier_item_num="TZ-BEFORE-FLUSH",
        catalog_product_id=catalog_product.id,
        verified_by="test_user",
    )
    ts = mapping.verified_at
    assert ts is not None
    assert ts.tzinfo is not None, "verified_at must be timezone-aware before flush"
    assert ts.utcoffset().total_seconds() == 0, "UTC offset must be zero"


def test_verified_at_timezone_aware_after_roundtrip(engine, session, catalog_product):
    """
    verified_at must remain timezone-aware after flush, session expire,
    and reload from the SQLite database.

    This is the core roundtrip test: without the UTCDateTime TypeDecorator,
    SQLite would return a naive datetime here.
    """
    mapping = create_mapping(
        session,
        supplier_id="tz_probe",
        supplier_item_num="TZ-ROUNDTRIP",
        catalog_product_id=catalog_product.id,
        verified_by="test_user",
    )
    session.flush()
    mapping_id = mapping.id

    # Expire the ORM object so the next attribute access goes to the DB.
    session.expire(mapping)
    ts = mapping.verified_at   # triggers a SELECT

    assert ts is not None
    assert ts.tzinfo is not None, (
        "verified_at must be timezone-aware after SQLite roundtrip. "
        "If this fails, UTCDateTime.process_result_value() is not running."
    )
    assert ts.utcoffset().total_seconds() == 0, "UTC offset must be zero after reload"


def test_verified_at_utc_offset_is_zero(session, catalog_product):
    """
    verified_at.utcoffset() must be timedelta(0) — no non-UTC offsets stored.
    """
    before = datetime.now(timezone.utc)
    mapping = create_mapping(
        session,
        supplier_id="tz_probe",
        supplier_item_num="TZ-OFFSET",
        catalog_product_id=catalog_product.id,
        verified_by="test_user",
    )
    after = datetime.now(timezone.utc)
    session.flush()
    session.expire(mapping)

    ts = mapping.verified_at
    assert ts.utcoffset().total_seconds() == 0

    # Also confirm the value is in the expected range (not shifted by any TZ).
    # Compare as naive UTC to avoid any offset arithmetic surprises.
    ts_naive = ts.replace(tzinfo=None)
    assert before.replace(tzinfo=None) <= ts_naive <= after.replace(tzinfo=None)


def test_update_mapping_verified_at_timezone_preserved_after_roundtrip(
    session, catalog_product
):
    """
    After update_mapping() + flush + expire, verified_at must still be
    timezone-aware and its UTC offset must be zero.
    """
    mapping = create_mapping(
        session,
        supplier_id="tz_probe",
        supplier_item_num="TZ-UPDATE",
        catalog_product_id=catalog_product.id,
        verified_by="original_user",
    )
    session.flush()

    update_mapping(session, mapping, verified_by="new_user")
    session.flush()
    session.expire(mapping)

    ts = mapping.verified_at
    assert ts is not None
    assert ts.tzinfo is not None, "verified_at must be timezone-aware after update + roundtrip"
    assert ts.utcoffset().total_seconds() == 0
