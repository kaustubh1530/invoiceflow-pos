"""
Integration tests for app/pos/matching/matched_invoice.py.

Covers the full match_invoice() workflow and the MatchedInvoice output model.

Catalog products
────────────────
prod_upc     main_upc="012345678905"  "GREYSTONE CHARDONNAY"    750 ML
             → invoice UPC exact hits always land here

prod_map     main_upc="MAPONLY-001"   "ABSOLUT CITRON VODKA"     1 L
             → supplier-map-only product; never matched by UPC in these tests

prod_name    main_upc="NAMEONLY-001"  "MACALLAN TWELVE SCOTCH"  750 ML
             → name-strategy target; distinctive tokens, no UPC in test invoices

prod_variant main_upc="71234567890"   "CASAMIGOS REPOSADO TEQUILA" 750 ML
             → 11-digit UPC; matched as variant of invoice "712345678904"

Supplier mappings (breakthru)
─────────────────────────────
"BV-MAP"       → prod_map    (map only: MATCHED via supplier_map)
"BV-BOTH"      → prod_upc    (map+UPC agree: MATCHED via supplier_map+upc_exact)
"BV-CONFLICT"  → prod_map    (map→prod_map, invoice UPC→prod_upc: CONFLICT)

Coverage
────────
- Supplier resolution: RESOLVED / UNKNOWN
- Five match statuses: MATCHED, REVIEW, AMBIGUOUS, CONFLICT, NO_MATCH
- MATCHED paths: upc_exact, supplier_map, supplier_map+upc_exact
- REVIEW paths: upc_variant, name_size
- AMBIGUOUS: injected via mock.patch (equal-score name candidates)
- Multi-line invoice: each line item gets its own result
- Empty invoice: empty results, no error
- Immutability: invoice and line items never mutated; matched_pos_* stay None
- Identity: LineItemMatchResult.line_item is the same object as in invoice.line_items
- Result aggregation: matched(), needs_review(), conflicts(), unmatched(), summary()
- Read-only: no catalog rows created by match_invoice()
- Unknown supplier still matches by UPC
"""

from datetime import datetime, timezone
from unittest.mock import patch

import pytest
from sqlalchemy.orm import Session

from app.models.invoice import UniversalInvoice
from app.models.line_item import UniversalLineItem
from app.pos.catalog.database import create_catalog_engine
from app.pos.catalog.models import CatalogProduct
from app.pos.matching import (
    LineItemMatchResult,
    MatchedInvoice,
    SupplierResolution,
    match_invoice,
)
from app.pos.matching.matched_invoice import SupplierResolution  # noqa: F811
from app.pos.matching.models import MatchCandidate, MatchStatus
from app.pos.matching.supplier_map.repository import create_mapping


# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def engine():
    return create_catalog_engine("sqlite:///:memory:")


@pytest.fixture(scope="module")
def _populate(engine):
    """
    Commit four catalog products and three supplier mappings once so that
    all function-scoped sessions can read them.
    """
    with Session(engine) as s:
        prod_upc = CatalogProduct(
            main_upc="012345678905",
            item_name="GREYSTONE CHARDONNAY",
            size_name="750 ML",
            part_num="NDC",
            source_filename="test",
            imported_at=datetime.now(timezone.utc),
        )
        prod_map = CatalogProduct(
            main_upc="MAPONLY-001",
            item_name="ABSOLUT CITRON VODKA",
            size_name="1 L",
            part_num="NDC",
            source_filename="test",
            imported_at=datetime.now(timezone.utc),
        )
        prod_name = CatalogProduct(
            main_upc="NAMEONLY-001",
            item_name="MACALLAN TWELVE SCOTCH",
            size_name="750 ML",
            part_num="NDC",
            source_filename="test",
            imported_at=datetime.now(timezone.utc),
        )
        prod_variant = CatalogProduct(
            main_upc="71234567890",
            item_name="CASAMIGOS REPOSADO TEQUILA",
            size_name="750 ML",
            part_num="NDC",
            source_filename="test",
            imported_at=datetime.now(timezone.utc),
        )
        s.add_all([prod_upc, prod_map, prod_name, prod_variant])
        s.flush()

        # BV-MAP → prod_map (supplier-map only)
        create_mapping(s, supplier_id="breakthru", supplier_item_num="BV-MAP",
                       catalog_product_id=prod_map.id, verified_by="test")
        # BV-BOTH → prod_upc (map + UPC agree)
        create_mapping(s, supplier_id="breakthru", supplier_item_num="BV-BOTH",
                       catalog_product_id=prod_upc.id, verified_by="test")
        # BV-CONFLICT → prod_map (while invoice UPC hits prod_upc → CONFLICT)
        create_mapping(s, supplier_id="breakthru", supplier_item_num="BV-CONFLICT",
                       catalog_product_id=prod_map.id, verified_by="test")

        s.commit()


@pytest.fixture()
def session(engine, _populate):
    with Session(engine) as s:
        s.begin()
        try:
            yield s
        finally:
            s.rollback()


# ── Helpers ───────────────────────────────────────────────────────────────────


def _item(
    name: str,
    upc: str | None = None,
    item_num: str | None = None,
    size: str | None = None,
) -> UniversalLineItem:
    return UniversalLineItem(
        product_name=name,
        upc_or_barcode=upc,
        supplier_item_number=item_num,
        item_size=size,
    )


def _invoice(
    supplier_name: str,
    line_items: list[UniversalLineItem] | None = None,
) -> UniversalInvoice:
    return UniversalInvoice(
        supplier_name=supplier_name,
        line_items=line_items or [],
    )


def _mock_candidate(catalog_product_id: int, score: float) -> MatchCandidate:
    return MatchCandidate(
        catalog_product_id=catalog_product_id,
        main_upc=f"MOCK-{catalog_product_id:03d}",
        item_name=f"MOCK PRODUCT {catalog_product_id}",
        size_name="750 ML",
        score=score,
        strategy="name_size",
        explanation="injected by test mock",
    )


# ── Supplier resolution ───────────────────────────────────────────────────────


def test_known_supplier_resolved(session):
    """'Breakthru Beverage' is a known keyword → supplier_resolution=RESOLVED."""
    result = match_invoice(_invoice("Breakthru Beverage"), session)
    assert result.supplier_resolution == SupplierResolution.RESOLVED


def test_known_supplier_id_stored(session):
    result = match_invoice(_invoice("Breakthru Beverage"), session)
    assert result.supplier_id == "breakthru"


def test_unknown_supplier_resolution(session):
    """Unrecognised supplier_name → supplier_resolution=UNKNOWN, supplier_id=None."""
    result = match_invoice(_invoice("Unknown Distributor Inc"), session)
    assert result.supplier_resolution == SupplierResolution.UNKNOWN


def test_unknown_supplier_id_is_none(session):
    result = match_invoice(_invoice("Unknown Distributor Inc"), session)
    assert result.supplier_id is None


def test_none_supplier_name_is_unknown(session):
    """None supplier_name falls through to UNKNOWN (detect_supplier receives '')."""
    result = match_invoice(_invoice(None), session)
    assert result.supplier_resolution == SupplierResolution.UNKNOWN
    assert result.supplier_id is None


def test_southern_glazers_resolved(session):
    result = match_invoice(_invoice("Southern Glazer's Wine and Spirits"), session)
    assert result.supplier_resolution == SupplierResolution.RESOLVED
    assert result.supplier_id == "southern_glazers"


# ── MATCHED paths ─────────────────────────────────────────────────────────────


def test_matched_via_upc_exact(session):
    """UPC exact match → MATCHED."""
    item = _item("SOME PRODUCT", upc="012345678905")
    result = match_invoice(_invoice("Unknown Distributor", [item]), session)
    assert result.results[0].match_result.status == MatchStatus.MATCHED


def test_matched_via_upc_exact_strategy(session):
    item = _item("SOME PRODUCT", upc="012345678905")
    result = match_invoice(_invoice("Unknown Distributor", [item]), session)
    assert result.results[0].match_result.strategy_used == "upc_exact"


def test_matched_via_supplier_map_only(session):
    """Supplier-map hit, no UPC → MATCHED via supplier_map."""
    item = _item("SOME PRODUCT", item_num="BV-MAP")
    result = match_invoice(_invoice("Breakthru Beverage", [item]), session)
    assert result.results[0].match_result.status == MatchStatus.MATCHED
    assert result.results[0].match_result.strategy_used == "supplier_map"


def test_matched_via_both_agree(session):
    """
    Supplier map and UPC both found, same product → MATCHED supplier_map+upc_exact.
    BV-BOTH maps to prod_upc, and the invoice also carries prod_upc's UPC.
    """
    item = _item("SOME PRODUCT", upc="012345678905", item_num="BV-BOTH")
    result = match_invoice(_invoice("Breakthru Beverage", [item]), session)
    mr = result.results[0].match_result
    assert mr.status == MatchStatus.MATCHED
    assert mr.strategy_used == "supplier_map+upc_exact"


def test_matched_candidate_populated(session):
    """MATCHED result carries a matched_candidate with catalog data."""
    item = _item("SOME PRODUCT", upc="012345678905")
    result = match_invoice(_invoice("Unknown Distributor", [item]), session)
    mr = result.results[0].match_result
    assert mr.matched_candidate is not None
    assert mr.matched_candidate.main_upc == "012345678905"


# ── CONFLICT ──────────────────────────────────────────────────────────────────


def test_conflict_upc_and_map_disagree(session):
    """
    BV-CONFLICT maps to prod_map, but invoice UPC '012345678905' hits prod_upc.
    Two deterministic sources disagree → CONFLICT.
    """
    item = _item("SOME PRODUCT", upc="012345678905", item_num="BV-CONFLICT")
    result = match_invoice(_invoice("Breakthru Beverage", [item]), session)
    assert result.results[0].match_result.status == MatchStatus.CONFLICT


def test_conflict_has_two_candidates(session):
    item = _item("SOME PRODUCT", upc="012345678905", item_num="BV-CONFLICT")
    result = match_invoice(_invoice("Breakthru Beverage", [item]), session)
    mr = result.results[0].match_result
    assert len(mr.conflict_candidates) == 2


def test_conflict_strategy_used(session):
    item = _item("SOME PRODUCT", upc="012345678905", item_num="BV-CONFLICT")
    result = match_invoice(_invoice("Breakthru Beverage", [item]), session)
    assert result.results[0].match_result.strategy_used == "conflict"


# ── REVIEW paths ──────────────────────────────────────────────────────────────


def test_review_via_upc_variant(session):
    """
    '712345678904' (12-digit, valid check digit) has no exact catalog entry.
    Its 11-digit variant '71234567890' is in the catalog → REVIEW upc_variant.
    """
    item = _item("SOME PRODUCT", upc="712345678904")
    result = match_invoice(_invoice("Unknown Distributor", [item]), session)
    mr = result.results[0].match_result
    assert mr.status == MatchStatus.REVIEW
    assert mr.strategy_used == "upc_variant"


def test_review_via_upc_variant_candidate_upc(session):
    item = _item("SOME PRODUCT", upc="712345678904")
    result = match_invoice(_invoice("Unknown Distributor", [item]), session)
    mr = result.results[0].match_result
    assert any(c.main_upc == "71234567890" for c in mr.review_candidates)


def test_review_via_name(session):
    """
    No UPC, no item number; product_name exactly matches catalog 'MACALLAN TWELVE SCOTCH'.
    Name strategy finds it → REVIEW name_size.
    """
    item = _item("MACALLAN TWELVE SCOTCH")
    result = match_invoice(_invoice("Unknown Distributor", [item]), session)
    mr = result.results[0].match_result
    assert mr.status == MatchStatus.REVIEW
    assert mr.strategy_used == "name_size"


def test_review_via_name_candidate_present(session):
    item = _item("MACALLAN TWELVE SCOTCH")
    result = match_invoice(_invoice("Unknown Distributor", [item]), session)
    mr = result.results[0].match_result
    assert len(mr.review_candidates) >= 1
    assert any(c.main_upc == "NAMEONLY-001" for c in mr.review_candidates)


# ── AMBIGUOUS ─────────────────────────────────────────────────────────────────


def test_ambiguous_via_equal_score_name_candidates(session):
    """
    Two injected name candidates with identical scores (gap=0.0 ≤ 0.05) → AMBIGUOUS.
    Uses mock.patch to inject controlled candidates into the engine's name call.
    """
    item = _item("NO MATCH PRODUCT ZZZZZ")
    invoice = _invoice("Unknown Distributor", [item])

    twin1 = _mock_candidate(1, 0.65)
    twin2 = _mock_candidate(2, 0.65)

    with patch("app.pos.matching.engine.match_by_name", return_value=[twin1, twin2]):
        result = match_invoice(invoice, session)

    assert result.results[0].match_result.status == MatchStatus.AMBIGUOUS


def test_ambiguous_strategy_used(session):
    item = _item("NO MATCH PRODUCT ZZZZZ")
    invoice = _invoice("Unknown Distributor", [item])
    twin1 = _mock_candidate(1, 0.65)
    twin2 = _mock_candidate(2, 0.65)

    with patch("app.pos.matching.engine.match_by_name", return_value=[twin1, twin2]):
        result = match_invoice(invoice, session)

    assert result.results[0].match_result.strategy_used == "name_size"


# ── NO_MATCH ──────────────────────────────────────────────────────────────────


def test_no_match_unrecognised_product(session):
    """
    No UPC, no item number, product name has no catalog tokens → NO_MATCH.
    'ZXQV NONEXISTENT PRODUCT 99999' is designed to score below SCORE_REVIEW_MINIMUM.
    """
    item = _item("ZXQV NONEXISTENT PRODUCT 99999")
    result = match_invoice(_invoice("Unknown Distributor", [item]), session)
    assert result.results[0].match_result.status == MatchStatus.NO_MATCH


def test_no_match_strategy_is_none(session):
    item = _item("ZXQV NONEXISTENT PRODUCT 99999")
    result = match_invoice(_invoice("Unknown Distributor", [item]), session)
    assert result.results[0].match_result.strategy_used is None


# ── Multi-line invoice ────────────────────────────────────────────────────────


def test_multi_line_invoice_all_results_returned(session):
    """Every line item in the invoice gets exactly one LineItemMatchResult."""
    items = [
        _item("ITEM ONE", upc="012345678905"),
        _item("ITEM TWO", item_num="BV-MAP"),
        _item("ZXQV NONEXISTENT PRODUCT 99999"),
    ]
    result = match_invoice(_invoice("Breakthru Beverage", items), session)
    assert len(result.results) == 3


def test_multi_line_invoice_order_preserved(session):
    """Results are returned in the same order as invoice.line_items."""
    items = [
        _item("FIRST ITEM", upc="012345678905"),
        _item("SECOND ITEM", item_num="BV-MAP"),
    ]
    result = match_invoice(_invoice("Breakthru Beverage", items), session)
    assert result.results[0].line_item.product_name == "FIRST ITEM"
    assert result.results[1].line_item.product_name == "SECOND ITEM"


def test_multi_line_invoice_independent_results(session):
    """Each line item is matched independently; results don't contaminate each other."""
    items = [
        _item("UPC ITEM", upc="012345678905"),
        _item("ZXQV NONEXISTENT PRODUCT 99999"),
    ]
    result = match_invoice(_invoice("Unknown Distributor", items), session)
    statuses = [r.match_result.status for r in result.results]
    assert MatchStatus.MATCHED in statuses
    assert MatchStatus.NO_MATCH in statuses


def test_empty_invoice_returns_empty_results(session):
    """An invoice with no line items produces an empty results list, no error."""
    result = match_invoice(_invoice("Breakthru Beverage", []), session)
    assert result.results == []


def test_empty_invoice_has_correct_supplier(session):
    result = match_invoice(_invoice("Breakthru Beverage", []), session)
    assert result.supplier_id == "breakthru"
    assert result.supplier_resolution == SupplierResolution.RESOLVED


# ── Immutability ──────────────────────────────────────────────────────────────


def test_invoice_supplier_name_not_mutated(session):
    """match_invoice must not alter invoice.supplier_name."""
    original_name = "Breakthru Beverage"
    invoice = _invoice(original_name, [_item("SOME PRODUCT", upc="012345678905")])
    match_invoice(invoice, session)
    assert invoice.supplier_name == original_name


def test_line_item_product_name_not_mutated(session):
    original_name = "SOME PRODUCT"
    item = _item(original_name, upc="012345678905")
    invoice = _invoice("Breakthru Beverage", [item])
    match_invoice(invoice, session)
    assert item.product_name == original_name


def test_line_item_matched_pos_sku_not_written(session):
    """
    match_invoice must not write matched_pos_sku into the original line item.
    That is a downstream persistence concern.
    """
    item = _item("SOME PRODUCT", upc="012345678905")
    invoice = _invoice("Breakthru Beverage", [item])
    match_invoice(invoice, session)
    assert item.matched_pos_sku is None


def test_line_item_matched_pos_product_id_not_written(session):
    """match_invoice must not write matched_pos_product_id into the original line item."""
    item = _item("SOME PRODUCT", upc="012345678905")
    invoice = _invoice("Breakthru Beverage", [item])
    match_invoice(invoice, session)
    assert item.matched_pos_product_id is None


def test_line_item_identity_preserved(session):
    """
    LineItemMatchResult.line_item must be the same object as in invoice.line_items,
    not a copy.  This guarantees downstream callers modify the original if needed.
    """
    item = _item("SOME PRODUCT", upc="012345678905")
    invoice = _invoice("Breakthru Beverage", [item])
    result = match_invoice(invoice, session)
    assert result.results[0].line_item is invoice.line_items[0]


def test_original_invoice_reference_preserved(session):
    """MatchedInvoice.invoice must be the same object that was passed in."""
    invoice = _invoice("Breakthru Beverage", [_item("SOME PRODUCT", upc="012345678905")])
    result = match_invoice(invoice, session)
    assert result.invoice is invoice


# ── Unknown supplier still matches by UPC ────────────────────────────────────


def test_unknown_supplier_still_matches_by_upc(session):
    """
    When supplier is UNKNOWN, the supplier-map strategy is skipped but UPC
    matching still runs.  An exact UPC hit should still return MATCHED.
    """
    item = _item("SOME PRODUCT", upc="012345678905")
    result = match_invoice(_invoice("Unknown Distributor Inc", [item]), session)
    assert result.supplier_resolution == SupplierResolution.UNKNOWN
    mr = result.results[0].match_result
    assert mr.status == MatchStatus.MATCHED
    assert mr.strategy_used == "upc_exact"


def test_unknown_supplier_does_not_use_supplier_map(session):
    """
    BV-MAP exists in the breakthru supplier map, but an unknown supplier
    should not benefit from it → returns NO_MATCH (name scan also fails).
    """
    item = _item("ZXQV ITEM NO UPC", item_num="BV-MAP")
    result = match_invoice(_invoice("Unknown Distributor Inc", [item]), session)
    # Supplier map not invoked; no UPC; name scan fails
    assert result.results[0].match_result.status == MatchStatus.NO_MATCH


# ── Result aggregation ────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def _mixed_result(engine, _populate):
    """
    A MatchedInvoice with exactly one result of each of the five statuses:
    MATCHED, REVIEW, CONFLICT, NO_MATCH, AMBIGUOUS.

    Built in two passes to avoid the mock intercepting the NO_MATCH item:
      Pass 1 (no mock): items that resolve via UPC/map strategies + a no-match item.
      Pass 2 (mock):    one item that falls through to the name scan → AMBIGUOUS.
    Both passes' results are merged into a single MatchedInvoice.
    """
    items_base = [
        _item("MATCHED ITEM",   upc="012345678905"),                        # → MATCHED
        _item("VARIANT ITEM",   upc="712345678904"),                        # → REVIEW upc_variant
        _item("CONFLICT ITEM",  upc="012345678905", item_num="BV-CONFLICT"), # → CONFLICT
        _item("ZXQV NONEXISTENT PRODUCT 99999"),                            # → NO_MATCH
    ]
    with Session(engine) as s:
        result_base = match_invoice(_invoice("Breakthru Beverage", items_base), s)

    item_amb = _item("AMBIGUOUS ITEM")
    twin1 = _mock_candidate(901, 0.65)
    twin2 = _mock_candidate(902, 0.65)
    with Session(engine) as s:
        with patch("app.pos.matching.engine.match_by_name", return_value=[twin1, twin2]):
            result_amb = match_invoice(_invoice("Unknown Distributor", [item_amb]), s)

    combined_invoice = UniversalInvoice(
        supplier_name="Breakthru Beverage",
        line_items=items_base + [item_amb],
    )
    return MatchedInvoice(
        invoice=combined_invoice,
        supplier_id="breakthru",
        supplier_resolution=SupplierResolution.RESOLVED,
        results=result_base.results + result_amb.results,
    )


def test_matched_filter(session, _mixed_result):
    matched = _mixed_result.matched()
    assert all(r.match_result.status == MatchStatus.MATCHED for r in matched)
    assert len(matched) == 1


def test_needs_review_filter(session, _mixed_result):
    review = _mixed_result.needs_review()
    assert all(
        r.match_result.status in (MatchStatus.REVIEW, MatchStatus.AMBIGUOUS)
        for r in review
    )
    assert len(review) == 2  # one REVIEW (upc_variant) + one AMBIGUOUS


def test_conflicts_filter(session, _mixed_result):
    conflicts = _mixed_result.conflicts()
    assert all(r.match_result.status == MatchStatus.CONFLICT for r in conflicts)
    assert len(conflicts) == 1


def test_unmatched_filter(session, _mixed_result):
    unmatched = _mixed_result.unmatched()
    assert all(r.match_result.status == MatchStatus.NO_MATCH for r in unmatched)
    assert len(unmatched) == 1


def test_summary_contains_all_statuses(session, _mixed_result):
    """summary() always returns a dict with all five MatchStatus keys."""
    s = _mixed_result.summary()
    assert set(s.keys()) == set(MatchStatus)


def test_summary_counts_correct(session, _mixed_result):
    s = _mixed_result.summary()
    assert s[MatchStatus.MATCHED]   == 1
    assert s[MatchStatus.REVIEW]    == 1
    assert s[MatchStatus.AMBIGUOUS] == 1
    assert s[MatchStatus.CONFLICT]  == 1
    assert s[MatchStatus.NO_MATCH]  == 1


def test_summary_all_zeros_for_empty_invoice(session):
    result = match_invoice(_invoice("Breakthru Beverage", []), session)
    s = result.summary()
    assert set(s.keys()) == set(MatchStatus)
    assert all(v == 0 for v in s.values())


def test_summary_total_equals_result_count(session):
    items = [
        _item("ITEM A", upc="012345678905"),
        _item("ITEM B", item_num="BV-MAP"),
    ]
    result = match_invoice(_invoice("Breakthru Beverage", items), session)
    assert sum(result.summary().values()) == len(result.results)


# ── Read-only ─────────────────────────────────────────────────────────────────


def test_no_catalog_rows_created(session):
    """match_invoice must not INSERT any catalog rows."""
    from sqlalchemy import func, select

    count_before = session.scalar(select(func.count()).select_from(CatalogProduct))
    items = [
        _item("ITEM A", upc="012345678905"),
        _item("ITEM B", item_num="BV-MAP"),
        _item("ITEM C"),
    ]
    match_invoice(_invoice("Breakthru Beverage", items), session)
    count_after = session.scalar(select(func.count()).select_from(CatalogProduct))
    assert count_before == count_after
