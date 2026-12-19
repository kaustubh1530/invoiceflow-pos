"""
Tests for app/pos/matching/strategies/upc.py.

All tests use an in-memory SQLite database populated with a small set of
catalog products whose UPCs cover the cases under test.

UPCs used
─────────
"012345678905"  12-digit, valid check digit, starts with '0'
                variants → ["01234567890", "1234567890"]
"712345678904"  12-digit, valid check digit, starts with '7'
                variants → ["71234567890"]
"01234567890"   11-digit (the 11-digit form of "012345678905")
"1234567890"    10-digit (the 10-digit form of "012345678905")
"71234567890"   11-digit (the 11-digit form of "712345678904")
"HOUSE-001"     non-numeric alphanumeric UPC

Coverage
────────
- Exact UPC match (score=1.0, strategy="upc_exact")
- Leading zeros preserved on exact match
- UPC variant match (score<1.0, strategy="upc_variant")
- Multiple variant matches returned
- Exact match short-circuits variant lookup
- Invalid check digit → no variants → no match
- Alphanumeric UPC → no variants → no match
- None UPC → empty list
- Blank/whitespace UPC → empty list
- Original line_item.upc_or_barcode never mutated
- Read-only: no catalog rows created or modified
"""

from datetime import datetime, timezone

import pytest
from sqlalchemy.orm import Session

from app.models.line_item import UniversalLineItem
from app.pos.catalog.database import create_catalog_engine
from app.pos.catalog.models import CatalogProduct
from app.pos.matching.strategies.upc import (
    SCORE_UPC_EXACT,
    SCORE_UPC_VARIANT,
    match_by_upc,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def engine():
    return create_catalog_engine("sqlite:///:memory:")


@pytest.fixture(scope="module")
def _populate(engine):
    """
    Insert catalog products into the module-scoped in-memory DB.
    Uses a committed transaction so all function-scoped sessions can read them.
    """
    products = [
        # Exact-match targets
        CatalogProduct(
            main_upc="012345678905",
            item_name="GREY GOOSE VODKA",
            size_name="750 ML",
            part_num="NDC",
            source_filename="test",
            imported_at=datetime.now(timezone.utc),
        ),
        CatalogProduct(
            main_upc="712345678904",
            item_name="ABSOLUT VODKA",
            size_name="750 ML",
            part_num="NDC",
            source_filename="test",
            imported_at=datetime.now(timezone.utc),
        ),
        # 11-digit variant of "012345678905"
        CatalogProduct(
            main_upc="01234567890",
            item_name="GREY GOOSE VODKA 11",
            size_name="750 ML",
            part_num="NDC",
            source_filename="test",
            imported_at=datetime.now(timezone.utc),
        ),
        # 10-digit variant of "012345678905"
        CatalogProduct(
            main_upc="1234567890",
            item_name="GREY GOOSE VODKA 10",
            size_name="750 ML",
            part_num="NDC",
            source_filename="test",
            imported_at=datetime.now(timezone.utc),
        ),
        # 11-digit variant of "712345678904"
        CatalogProduct(
            main_upc="71234567890",
            item_name="ABSOLUT VODKA 11",
            size_name="750 ML",
            part_num="NDC",
            source_filename="test",
            imported_at=datetime.now(timezone.utc),
        ),
        # Non-numeric catalog UPC (alphanumeric house product)
        CatalogProduct(
            main_upc="HOUSE-001",
            item_name="HOUSE WINE RED",
            size_name=None,
            part_num=None,
            source_filename="test",
            imported_at=datetime.now(timezone.utc),
        ),
    ]
    with Session(engine) as s:
        s.add_all(products)
        s.commit()


@pytest.fixture()
def session(engine, _populate):
    with Session(engine) as s:
        s.begin()
        try:
            yield s
        finally:
            s.rollback()


def _item(upc=None) -> UniversalLineItem:
    return UniversalLineItem(product_name="TEST PRODUCT", upc_or_barcode=upc)


# ── Exact UPC match ───────────────────────────────────────────────────────────


def test_exact_upc_match_returns_one_candidate(session):
    candidates = match_by_upc(session, _item("012345678905"))
    assert len(candidates) == 1


def test_exact_upc_match_score_is_1(session):
    candidates = match_by_upc(session, _item("012345678905"))
    assert candidates[0].score == SCORE_UPC_EXACT == 1.0


def test_exact_upc_match_strategy(session):
    candidates = match_by_upc(session, _item("012345678905"))
    assert candidates[0].strategy == "upc_exact"


def test_exact_upc_match_catalog_fields(session):
    candidates = match_by_upc(session, _item("012345678905"))
    c = candidates[0]
    assert c.main_upc == "012345678905"
    assert c.item_name == "GREY GOOSE VODKA"
    assert c.size_name == "750 ML"
    assert isinstance(c.catalog_product_id, int)


def test_exact_upc_leading_zeros_preserved(session):
    """The strategy must not strip leading zeros during comparison."""
    # "012345678905" starts with '0'; the catalog has it verbatim.
    candidates = match_by_upc(session, _item("012345678905"))
    assert candidates[0].main_upc == "012345678905"


def test_exact_upc_whitespace_stripped(session):
    """normalize_upc strips surrounding whitespace before comparison."""
    candidates = match_by_upc(session, _item("  012345678905  "))
    assert len(candidates) == 1
    assert candidates[0].strategy == "upc_exact"


def test_exact_upc_match_different_product(session):
    candidates = match_by_upc(session, _item("712345678904"))
    assert len(candidates) == 1
    assert candidates[0].main_upc == "712345678904"
    assert candidates[0].item_name == "ABSOLUT VODKA"


# ── Exact match suppresses variant lookup ─────────────────────────────────────


def test_exact_match_does_not_return_variants(session):
    """
    When "012345678905" is in the catalog, variants "01234567890" and
    "1234567890" are also in the catalog, but only the exact match is returned.
    """
    candidates = match_by_upc(session, _item("012345678905"))
    assert len(candidates) == 1
    assert candidates[0].strategy == "upc_exact"


# ── UPC variant match ─────────────────────────────────────────────────────────


def test_variant_match_when_12digit_not_in_catalog(session):
    """
    "099999999994" has a valid check digit but no exact match in catalog.
    Its 11-digit variant "09999999999" is not in catalog either, so no match.
    """
    candidates = match_by_upc(session, _item("099999999994"))
    assert candidates == []


def test_exact_match_11digit_upc_in_catalog(session):
    """
    "71234567890" (11-digit) is in the module-scoped catalog as a direct entry.
    Invoice sends "71234567890" → Phase 1 exact match, strategy="upc_exact".
    This is NOT a variant test — it confirms exact matching works for non-12-digit UPCs.
    """
    candidates = match_by_upc(session, _item("71234567890"))
    assert len(candidates) == 1
    assert candidates[0].strategy == "upc_exact"
    assert candidates[0].main_upc == "71234567890"


def test_variant_match_12digit_invoice_finds_11digit_catalog():
    """
    End-to-end variant test: invoice sends valid 12-digit "712345678904";
    catalog contains only "71234567890" (11-digit variant), not the 12-digit form.
    Phase 1 (exact) fails; Phase 2 (variant) finds "71234567890".
    Result must have strategy="upc_variant" and score=SCORE_UPC_VARIANT (0.85).
    """
    fresh_engine = create_catalog_engine("sqlite:///:memory:")
    with Session(fresh_engine) as s:
        s.add(CatalogProduct(
            main_upc="71234567890",
            item_name="ABSOLUT VODKA",
            size_name="750 ML",
            part_num="NDC",
            source_filename="test",
            imported_at=datetime.now(timezone.utc),
        ))
        s.commit()

    with Session(fresh_engine) as s:
        candidates = match_by_upc(s, _item("712345678904"))

    assert len(candidates) == 1
    assert candidates[0].strategy == "upc_variant"
    assert candidates[0].score == SCORE_UPC_VARIANT
    assert candidates[0].score < 1.0
    assert candidates[0].main_upc == "71234567890"


def test_variant_match_multiple_variants(session):
    """
    "099999012345" is not in catalog.
    If both its 11-digit and 10-digit forms were in the catalog, both would
    be returned.  Test with "012345678905" removed from search:
    use a fresh UPC whose only catalog presence is its variants.

    "012345678905" (exact) is in catalog → variants not tried.
    Use a valid 12-digit UPC that is NOT in the catalog but whose variants ARE:
    We can't delete from module-scoped engine, so instead we directly verify
    that match_by_upc returns all matching variants when exact is absent.

    Approach: create a fresh in-memory engine for this one test.
    """
    from app.pos.catalog.database import create_catalog_engine
    fresh_engine = create_catalog_engine("sqlite:///:memory:")
    with Session(fresh_engine) as s:
        # Only insert the two variant forms, not the 12-digit exact.
        s.add_all([
            CatalogProduct(
                main_upc="01234567890",   # 11-digit
                item_name="VODKA 11",
                size_name="750 ML",
                part_num="NDC",
                source_filename="test",
                imported_at=datetime.now(timezone.utc),
            ),
            CatalogProduct(
                main_upc="1234567890",    # 10-digit
                item_name="VODKA 10",
                size_name="750 ML",
                part_num="NDC",
                source_filename="test",
                imported_at=datetime.now(timezone.utc),
            ),
        ])
        s.commit()

    with Session(fresh_engine) as s:
        # Invoice has "012345678905" (valid 12-digit, starts with 0).
        # Exact "012345678905" not in catalog → try variants "01234567890", "1234567890".
        # Both are in catalog → 2 variant candidates.
        candidates = match_by_upc(s, _item("012345678905"))

    assert len(candidates) == 2
    strategies = {c.strategy for c in candidates}
    assert strategies == {"upc_variant"}
    upcs = {c.main_upc for c in candidates}
    assert upcs == {"01234567890", "1234567890"}


def test_variant_score_below_1(session):
    """All variant candidates must have score < 1.0."""
    from app.pos.catalog.database import create_catalog_engine
    fresh_engine = create_catalog_engine("sqlite:///:memory:")
    with Session(fresh_engine) as s:
        s.add(CatalogProduct(
            main_upc="01234567890",
            item_name="VODKA",
            size_name="750 ML",
            part_num="NDC",
            source_filename="test",
            imported_at=datetime.now(timezone.utc),
        ))
        s.commit()

    with Session(fresh_engine) as s:
        candidates = match_by_upc(s, _item("012345678905"))

    assert len(candidates) == 1
    assert candidates[0].score < 1.0
    assert candidates[0].score == SCORE_UPC_VARIANT


def test_variant_strategy_name(session):
    from app.pos.catalog.database import create_catalog_engine
    fresh_engine = create_catalog_engine("sqlite:///:memory:")
    with Session(fresh_engine) as s:
        s.add(CatalogProduct(
            main_upc="01234567890",
            item_name="VODKA",
            size_name="750 ML",
            part_num="NDC",
            source_filename="test",
            imported_at=datetime.now(timezone.utc),
        ))
        s.commit()

    with Session(fresh_engine) as s:
        candidates = match_by_upc(s, _item("012345678905"))

    assert candidates[0].strategy == "upc_variant"


# ── No-match cases ────────────────────────────────────────────────────────────


def test_upc_not_in_catalog_returns_empty(session):
    """UPC not in catalog and no variants in catalog → []."""
    candidates = match_by_upc(session, _item("099999999994"))
    assert candidates == []


def test_none_upc_returns_empty(session):
    candidates = match_by_upc(session, _item(None))
    assert candidates == []


def test_blank_upc_returns_empty(session):
    candidates = match_by_upc(session, _item("   "))
    assert candidates == []


def test_invalid_check_digit_returns_empty(session):
    """
    "012345678904" has an invalid check digit (should end in 5).
    generate_upc_variants returns [] → no variant candidates.
    Exact match also fails → [].
    """
    candidates = match_by_upc(session, _item("012345678904"))
    assert candidates == []


def test_alphanumeric_upc_no_variants(session):
    """Non-numeric UPC → generate_upc_variants returns [] → no candidates."""
    candidates = match_by_upc(session, _item("BV-99999"))
    assert candidates == []


def test_alphanumeric_upc_in_catalog_exact_match(session):
    """
    Non-numeric "HOUSE-001" is in the catalog. normalize_upc just strips
    whitespace, so it should match exactly.
    """
    candidates = match_by_upc(session, _item("HOUSE-001"))
    assert len(candidates) == 1
    assert candidates[0].strategy == "upc_exact"
    assert candidates[0].main_upc == "HOUSE-001"


# ── Immutability ──────────────────────────────────────────────────────────────


def test_line_item_upc_not_mutated(session):
    """The strategy must not alter the original upc_or_barcode value."""
    original = "  012345678905  "
    item = _item(original)
    match_by_upc(session, item)
    assert item.upc_or_barcode == original


def test_line_item_product_name_not_mutated(session):
    item = UniversalLineItem(product_name="SOME PRODUCT", upc_or_barcode="012345678905")
    match_by_upc(session, item)
    assert item.product_name == "SOME PRODUCT"


# ── Read-only ─────────────────────────────────────────────────────────────────


def test_no_catalog_rows_created_by_upc_strategy(session):
    """match_by_upc must not INSERT any catalog rows."""
    from sqlalchemy import func, select
    count_before = session.scalar(select(func.count()).select_from(CatalogProduct))
    match_by_upc(session, _item("012345678905"))
    count_after = session.scalar(select(func.count()).select_from(CatalogProduct))
    assert count_before == count_after
