"""
Tests for app/pos/matching/strategies/supplier_map.py.

Coverage
────────
- Found mapping returns MatchCandidate(score=1.0, strategy="supplier_map")
- All candidate fields populated from the catalog product
- Missing supplier mapping returns None
- None or blank supplier_id returns None immediately
- None or blank supplier_item_number returns None immediately
- Different suppliers using the same item number are independent
- Strategy is read-only: no mappings created or modified
- Original line_item is never mutated
"""

from datetime import datetime, timezone

import pytest
from sqlalchemy.orm import Session

from app.models.line_item import UniversalLineItem
from app.pos.catalog.database import create_catalog_engine
from app.pos.catalog.models import CatalogProduct
from app.pos.matching.supplier_map.repository import create_mapping
from app.pos.matching.strategies.supplier_map import match_by_supplier_map


# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def engine():
    return create_catalog_engine("sqlite:///:memory:")


@pytest.fixture(scope="module")
def _populate(engine):
    """
    Commit two catalog products and two supplier mappings into the module
    engine so all function-scoped sessions can read them.
    """
    with Session(engine) as s:
        p1 = CatalogProduct(
            main_upc="SM-UPC-0001",
            item_name="GREY GOOSE VODKA",
            size_name="750 ML",
            part_num="NDC",
            source_filename="test",
            imported_at=datetime.now(timezone.utc),
        )
        p2 = CatalogProduct(
            main_upc="SM-UPC-0002",
            item_name="ABSOLUT VODKA",
            size_name="1.75 L",
            part_num="WWL",
            source_filename="test",
            imported_at=datetime.now(timezone.utc),
        )
        s.add_all([p1, p2])
        s.flush()

        # breakthru BV-11111 → p1
        create_mapping(
            s,
            supplier_id="breakthru",
            supplier_item_num="BV-11111",
            catalog_product_id=p1.id,
            verified_by="test_setup",
        )
        # southern_glazers SG-22222 → p2 (same item_num as a different test mapping)
        create_mapping(
            s,
            supplier_id="southern_glazers",
            supplier_item_num="SG-22222",
            catalog_product_id=p2.id,
            verified_by="test_setup",
        )
        # Same item_num "SHARED-999" for both suppliers, pointing to different products
        create_mapping(
            s,
            supplier_id="breakthru",
            supplier_item_num="SHARED-999",
            catalog_product_id=p1.id,
            verified_by="test_setup",
        )
        create_mapping(
            s,
            supplier_id="southern_glazers",
            supplier_item_num="SHARED-999",
            catalog_product_id=p2.id,
            verified_by="test_setup",
        )
        s.commit()


@pytest.fixture()
def session(engine, _populate):
    with Session(engine) as s:
        s.begin()
        try:
            yield s
        finally:
            s.rollback()


def _item(supplier_item_number=None, product_name="TEST PRODUCT") -> UniversalLineItem:
    return UniversalLineItem(
        product_name=product_name,
        supplier_item_number=supplier_item_number,
    )


# ── Found mapping ─────────────────────────────────────────────────────────────


def test_found_mapping_returns_candidate(session):
    item = _item("BV-11111")
    result = match_by_supplier_map(session, item, "breakthru")
    assert result is not None


def test_found_mapping_score_is_1(session):
    item = _item("BV-11111")
    result = match_by_supplier_map(session, item, "breakthru")
    assert result.score == 1.0


def test_found_mapping_strategy(session):
    item = _item("BV-11111")
    result = match_by_supplier_map(session, item, "breakthru")
    assert result.strategy == "supplier_map"


def test_found_mapping_catalog_fields_match(session):
    """All MatchCandidate fields must reflect the referenced catalog product."""
    item = _item("BV-11111")
    result = match_by_supplier_map(session, item, "breakthru")
    assert result.main_upc == "SM-UPC-0001"
    assert result.item_name == "GREY GOOSE VODKA"
    assert result.size_name == "750 ML"
    assert isinstance(result.catalog_product_id, int)


def test_found_mapping_southern_glazers(session):
    item = _item("SG-22222")
    result = match_by_supplier_map(session, item, "southern_glazers")
    assert result is not None
    assert result.main_upc == "SM-UPC-0002"
    assert result.item_name == "ABSOLUT VODKA"


# ── Supplier isolation with shared item number ────────────────────────────────


def test_same_item_num_different_suppliers_isolated(session):
    """
    "SHARED-999" maps to different products for breakthru and southern_glazers.
    Each supplier lookup must return only its own product.
    """
    bt = match_by_supplier_map(session, _item("SHARED-999"), "breakthru")
    sg = match_by_supplier_map(session, _item("SHARED-999"), "southern_glazers")
    assert bt is not None and sg is not None
    assert bt.main_upc == "SM-UPC-0001"
    assert sg.main_upc == "SM-UPC-0002"
    assert bt.catalog_product_id != sg.catalog_product_id


# ── Missing mapping ───────────────────────────────────────────────────────────


def test_missing_mapping_returns_none(session):
    item = _item("BV-NONEXISTENT")
    result = match_by_supplier_map(session, item, "breakthru")
    assert result is None


def test_unknown_supplier_returns_none(session):
    item = _item("BV-11111")
    result = match_by_supplier_map(session, item, "unknown_distributor")
    assert result is None


# ── Absent/blank identifiers ──────────────────────────────────────────────────


def test_none_supplier_id_returns_none(session):
    item = _item("BV-11111")
    result = match_by_supplier_map(session, item, None)
    assert result is None


def test_blank_supplier_id_returns_none(session):
    result = match_by_supplier_map(session, _item("BV-11111"), "")
    assert result is None


def test_whitespace_supplier_id_returns_none(session):
    result = match_by_supplier_map(session, _item("BV-11111"), "   ")
    assert result is None


def test_none_supplier_item_number_returns_none(session):
    item = _item(None)
    result = match_by_supplier_map(session, item, "breakthru")
    assert result is None


def test_blank_supplier_item_number_returns_none(session):
    item = _item("")
    result = match_by_supplier_map(session, item, "breakthru")
    assert result is None


def test_whitespace_supplier_item_number_returns_none(session):
    item = _item("   ")
    result = match_by_supplier_map(session, item, "breakthru")
    assert result is None


# ── Immutability ──────────────────────────────────────────────────────────────


def test_line_item_not_mutated(session):
    original_num = "BV-11111"
    original_name = "GREY GOOSE VODKA"
    item = _item(original_num, product_name=original_name)
    match_by_supplier_map(session, item, "breakthru")
    assert item.supplier_item_number == original_num
    assert item.product_name == original_name


# ── Read-only ─────────────────────────────────────────────────────────────────


def test_strategy_does_not_create_new_mappings(session):
    """
    Calling match_by_supplier_map must not create any new supplier mappings.
    Count the supplier_product_map rows before and after.
    """
    from sqlalchemy import func, select
    from app.pos.matching.supplier_map.models import SupplierProductMap

    count_before = session.scalar(
        select(func.count()).select_from(SupplierProductMap)
    )
    match_by_supplier_map(session, _item("BV-11111"), "breakthru")
    match_by_supplier_map(session, _item("BV-MISSING"), "breakthru")
    count_after = session.scalar(
        select(func.count()).select_from(SupplierProductMap)
    )
    assert count_before == count_after


def test_strategy_does_not_modify_catalog(session):
    """match_by_supplier_map must not alter any catalog product rows."""
    from sqlalchemy import select
    before = session.scalar(
        select(CatalogProduct).where(CatalogProduct.main_upc == "SM-UPC-0001")
    )
    name_before = before.item_name
    match_by_supplier_map(session, _item("BV-11111"), "breakthru")
    after = session.scalar(
        select(CatalogProduct).where(CatalogProduct.main_upc == "SM-UPC-0001")
    )
    assert after.item_name == name_before
