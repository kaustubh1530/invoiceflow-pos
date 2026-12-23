"""
Stage F Step 4: End-to-end integration tests for the complete Breakthru
invoice workflow.

Exercises the full extract_and_match() pipeline with a populated in-memory
catalog, covering all six workflow layers in a single call chain:

  1. extract_invoice_text        — always mocked (requires real file/OCR)
  2. detect_supplier             — real (keyword scan of OCR text)
  3. extract_breakthru_invoice   — always mocked (requires OpenAI API key)
  4. validate_breakthru_invoice  — real (pure in-memory validation)
  5. breakthru_to_universal      — real (pure conversion)
  6. match_invoice               — real (populated in-memory SQLite catalog)

No real invoice files, real OCR output, or OpenAI API calls are made.
No production database is accessed.  All catalog products, supplier
mappings, prices, and quantities are entirely fabricated.

Catalog products (all synthetic, in-memory SQLite only)
────────────────────────────────────────────────────────
  prod_exact     main_upc="012000000001"      ROW0 UPC exact match target
  prod_map       main_upc="MAPONLY-E2E-001"   ROW1 supplier-map-only target
  prod_conflict  main_upc="012345678905"      CONFLICT: UPC-exact target (valid check digit)
  prod_variant   main_upc="71234567890"       UPC-variant target (11-digit)
  prod_name      main_upc="NAMEONLY-E2E-001"  ROW4 name-based REVIEW target

All non-name products use Z-prefixed item names ("ZALPHAXX …") that share
no tokens with any invoice product name, isolating name-strategy results.

Supplier mappings (supplier_id="breakthru", all synthetic)
───────────────────────────────────────────────────────────
  "1000001"         → prod_exact    ROW0: map + UPC agree → supplier_map+upc_exact
  "1000002"         → prod_map      ROW1: map only → supplier_map
  "BV-CONFLICT-E2E" → prod_map      CONFLICT: map→prod_map, UPC→prod_conflict

Synthetic invoice fixture rows (from tests/fixtures/breakthru_synthetic_invoice.py)
────────────────────────────────────────────────────────────────────────────────────
  ROW0: item_number="1000001", upc="012000000001" → MATCHED supplier_map+upc_exact
  ROW1: item_number="1000002", no UPC            → MATCHED supplier_map
  ROW2: item_number="1000003", no UPC, unrelated name → NO_MATCH
  ROW3: item_number="1000004", upc="024000000004" (invalid check digit) → NO_MATCH
  ROW4: no item_number, no UPC, name="SYNTHETIC ITEM E" → REVIEW name_size

Coverage (14 scenarios)
────────────────────────
  1.  Full pipeline PROCESSED with populated catalog
  2.  UPC exact match without map → MATCHED upc_exact
  3.  Supplier-map + UPC agreement → MATCHED supplier_map+upc_exact
  4.  Supplier-map only → MATCHED supplier_map
  5.  Name-based REVIEW through full pipeline
  6.  CONFLICT (map and UPC identify different products)
  7.  UPC-variant REVIEW through full pipeline
  8.  WARNING-only invoice → PROCESSED, matching runs, warnings preserved
  9.  VALIDATION_FAILED prevents matching
  10. EMPTY_INVOICE (zero line items)
  11. UNSUPPORTED_SUPPLIER (unknown OCR text)
  12. supplier_resolution=RESOLVED verified through full pipeline
  13. Catalog product count unchanged after pipeline call
  14. Supplier mapping count unchanged; existing records unmodified
"""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import patch

import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.extraction_pipeline import ExtractionStatus, extract_and_match
from app.models.validation import ValidationResult, ValidationSeverity
from app.pos.catalog.database import create_catalog_engine
from app.pos.catalog.models import CatalogProduct
from app.pos.matching.matched_invoice import SupplierResolution
from app.pos.matching.models import MatchStatus
from app.pos.matching.supplier_map.models import SupplierProductMap
from app.pos.matching.supplier_map.repository import create_mapping
from app.suppliers.breakthru.models import BreakthruInvoice, BreakthruLineItem
from tests.fixtures.breakthru_synthetic_invoice import (
    ROW0_ITEM_NUMBER,
    ROW0_UPC,
    ROW1_ITEM_NUMBER,
    make_synthetic_invoice,
)

# ── OCR text constants ────────────────────────────────────────────────────────
# detect_supplier() runs on these strings unmocked.

_BREAKTHRU_OCR = "Invoice from Breakthru Beverage Illinois"
_UNKNOWN_OCR   = "Invoice from Unknown Distributor LLC"
_FAKE_PATH     = "invoices/e2e_test.pdf"

# UPC used for CONFLICT and pure UPC-exact tests: 12-digit, valid check digit.
# validate_upc_a_check_digit("012345678905") → True (from test_match_invoice.py).
_UPC_VALID_12  = "012345678905"

# UPC used for variant test: 12-digit, valid check digit, no leading zero.
# Its 11-digit variant "71234567890" is used as a catalog main_upc.
# validate_upc_a_check_digit("712345678904") → True (from test_match_invoice.py).
_UPC_VARIANT_12 = "712345678904"
_UPC_VARIANT_11 = "71234567890"


# ── Invoice helpers ───────────────────────────────────────────────────────────


def _single_item(
    product_name: str,
    *,
    upc: str | None = None,
    item_number: str | None = None,
    item_size: str | None = None,
    bottle_quantity: int | None = None,
    invoice_number: str = "E2E-001",
) -> BreakthruInvoice:
    """
    Return a fresh single-line BreakthruInvoice.  All values are synthetic.
    Call once per test; never share the returned object across tests.
    """
    return BreakthruInvoice(
        vendor_name="Breakthru Beverage",
        invoice_number=invoice_number,
        invoice_date="12/22/2026",
        line_items=[
            BreakthruLineItem(
                product_name=product_name,
                upc_or_barcode=upc,
                item_number=item_number,
                item_size=item_size,
                bottle_quantity=bottle_quantity,
            )
        ],
        invoice_total="100.00",
    )


def _run(
    invoice: BreakthruInvoice,
    engine,
    *,
    ocr: str = _BREAKTHRU_OCR,
):
    """
    Call extract_and_match() with mocked text extraction and AI extraction.

    Both extract_invoice_text and extract_breakthru_invoice are always
    patched so that no file I/O or OpenAI API calls occur.  detect_supplier,
    validate_breakthru_invoice, breakthru_to_universal, and match_invoice
    all run real (unmocked) code.
    """
    with Session(engine) as s:
        with patch(
            "app.extraction_pipeline.extract_invoice_text",
            return_value=ocr,
        ):
            with patch(
                "app.extraction_pipeline.extract_breakthru_invoice",
                return_value=invoice,
            ):
                return extract_and_match(_FAKE_PATH, s)


# ── Module-scoped fixtures ────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def engine():
    """Module-scoped in-memory SQLite catalog.  Never touches data/catalog.db."""
    return create_catalog_engine("sqlite:///:memory:")


@pytest.fixture(scope="module")
def _populate(engine):
    """
    Commit 5 synthetic catalog products and 3 supplier mappings exactly once.

    Returns a dict of catalog product IDs so individual tests can verify
    matched candidate IDs without re-querying.

    Data is committed so all function-scoped sessions can read it.
    No data is ever written to the real catalog database.
    """
    with Session(engine) as s:
        prod_exact = CatalogProduct(
            main_upc="012000000001",
            item_name="ZALPHAXX ZSPIRIT ZVODKA",
            size_name="750 ML",
            part_num="NDC",
            source_filename="e2e_test",
            imported_at=datetime.now(timezone.utc),
        )
        prod_map = CatalogProduct(
            main_upc="MAPONLY-E2E-001",
            item_name="ZBETAXX ZWINE ZCHARDONNAY",
            size_name="750 ML",
            part_num="NDC",
            source_filename="e2e_test",
            imported_at=datetime.now(timezone.utc),
        )
        prod_conflict = CatalogProduct(
            # Valid UPC-A check digit; used by CONFLICT and upc_exact tests.
            main_upc=_UPC_VALID_12,
            item_name="ZGAMMAXX ZCHARDONNAY ZCAB",
            size_name="750 ML",
            part_num="NDC",
            source_filename="e2e_test",
            imported_at=datetime.now(timezone.utc),
        )
        prod_variant = CatalogProduct(
            # 11-digit main_upc: variant target for "712345678904" invoice UPC.
            main_upc=_UPC_VARIANT_11,
            item_name="ZDELTAXX ZTEQUILA ZREPOSADO",
            size_name="750 ML",
            part_num="NDC",
            source_filename="e2e_test",
            imported_at=datetime.now(timezone.utc),
        )
        prod_name = CatalogProduct(
            # Name target for ROW4: "SYNTHETIC ITEM E" (tokens: SYNTHETIC, ITEM)
            # fully contained in tokens {SYNTHETIC, ITEM, EPSILON}.
            main_upc="NAMEONLY-E2E-001",
            item_name="SYNTHETIC ITEM EPSILON",
            size_name="750 ML",
            part_num="NDC",
            source_filename="e2e_test",
            imported_at=datetime.now(timezone.utc),
        )
        s.add_all([prod_exact, prod_map, prod_conflict, prod_variant, prod_name])
        s.flush()  # assigns primary-key IDs before commit

        # Capture IDs while objects are still tracked in this session.
        ids = {
            "prod_exact_id":    prod_exact.id,
            "prod_map_id":      prod_map.id,
            "prod_conflict_id": prod_conflict.id,
            "prod_variant_id":  prod_variant.id,
            "prod_name_id":     prod_name.id,
        }

        # ROW0 "1000001" → prod_exact  (map + UPC agree → supplier_map+upc_exact)
        create_mapping(
            s,
            supplier_id="breakthru",
            supplier_item_num=ROW0_ITEM_NUMBER,
            catalog_product_id=ids["prod_exact_id"],
            verified_by="e2e_test",
        )
        # ROW1 "1000002" → prod_map  (map only, ROW1 carries no UPC)
        create_mapping(
            s,
            supplier_id="breakthru",
            supplier_item_num=ROW1_ITEM_NUMBER,
            catalog_product_id=ids["prod_map_id"],
            verified_by="e2e_test",
        )
        # CONFLICT: "BV-CONFLICT-E2E" → prod_map  (while invoice UPC → prod_conflict)
        create_mapping(
            s,
            supplier_id="breakthru",
            supplier_item_num="BV-CONFLICT-E2E",
            catalog_product_id=ids["prod_map_id"],
            verified_by="e2e_test",
        )

        s.commit()

    return ids


@pytest.fixture(scope="module")
def full_result(engine, _populate):
    """
    Run the 5-row synthetic invoice through the full extract_and_match()
    pipeline once per test module.  Reused by all full-pipeline tests.

    The session is closed after the call returns.  All result fields
    (ExtractionResult, MatchedInvoice, MatchResult, MatchCandidate) are
    plain Python dataclasses — no detached ORM state.
    """
    with Session(engine) as s:
        with patch(
            "app.extraction_pipeline.extract_invoice_text",
            return_value=_BREAKTHRU_OCR,
        ):
            with patch(
                "app.extraction_pipeline.extract_breakthru_invoice",
                return_value=make_synthetic_invoice(),
            ):
                return extract_and_match(_FAKE_PATH, s)


# ── Scenario 1: Full pipeline PROCESSED ──────────────────────────────────────


def test_full_pipeline_returns_processed(full_result):
    """The 5-row synthetic invoice reaches PROCESSED end-to-end."""
    assert full_result.status == ExtractionStatus.PROCESSED


def test_full_pipeline_error_field_is_none(full_result):
    assert full_result.error is None


def test_full_pipeline_supplier_id(full_result):
    """detect_supplier() recognises 'Breakthru Beverage' in the OCR text."""
    assert full_result.supplier_id == "breakthru"


# ── Scenario 12: supplier_resolution=RESOLVED through full pipeline ───────────


def test_full_pipeline_supplier_resolution_resolved(full_result):
    """
    'Breakthru Beverage' in the universal_invoice propagates through
    match_invoice() → detect_supplier() → SupplierResolution.RESOLVED.
    """
    assert full_result.matched_invoice.supplier_resolution == SupplierResolution.RESOLVED
    assert full_result.matched_invoice.supplier_id == "breakthru"


# ── Validation clean through full pipeline ───────────────────────────────────


def test_full_pipeline_validation_result_set(full_result):
    assert isinstance(full_result.validation_result, ValidationResult)


def test_full_pipeline_validation_is_valid(full_result):
    assert full_result.validation_result.is_valid is True


def test_full_pipeline_validation_no_issues(full_result):
    assert full_result.validation_result.issues == []


# ── Multi-line result count ───────────────────────────────────────────────────


def test_full_pipeline_line_item_count(full_result):
    """One LineItemMatchResult per line item in the invoice."""
    assert len(full_result.matched_invoice.results) == 5


# ── Scenario 3: ROW0 — supplier_map + upc_exact agreement ────────────────────


def test_row0_matched_via_supplier_map_and_upc(full_result):
    """
    ROW0 carries both UPC '012000000001' (→ prod_exact) and
    item_number '1000001' (mapped to prod_exact).  Both deterministic
    sources agree → MATCHED supplier_map+upc_exact.
    """
    mr = full_result.matched_invoice.results[0].match_result
    assert mr.status == MatchStatus.MATCHED
    assert mr.strategy_used == "supplier_map+upc_exact"


def test_row0_matched_candidate_product_id(_populate, full_result):
    """The matched candidate's catalog_product_id is prod_exact's ID."""
    mr = full_result.matched_invoice.results[0].match_result
    assert mr.matched_candidate is not None
    assert mr.matched_candidate.catalog_product_id == _populate["prod_exact_id"]


def test_row0_matched_candidate_upc(full_result):
    mr = full_result.matched_invoice.results[0].match_result
    assert mr.matched_candidate.main_upc == ROW0_UPC


# ── Scenario 4: ROW1 — supplier_map only ─────────────────────────────────────


def test_row1_matched_via_supplier_map_only(full_result):
    """
    ROW1 has item_number '1000002' (→ prod_map) and no UPC.
    Only the supplier-map strategy fires → MATCHED supplier_map.
    """
    mr = full_result.matched_invoice.results[1].match_result
    assert mr.status == MatchStatus.MATCHED
    assert mr.strategy_used == "supplier_map"


def test_row1_matched_candidate_product_id(_populate, full_result):
    mr = full_result.matched_invoice.results[1].match_result
    assert mr.matched_candidate is not None
    assert mr.matched_candidate.catalog_product_id == _populate["prod_map_id"]


# ── ROW2 — NO_MATCH (unrelated name, no UPC, no map entry) ───────────────────


def test_row2_no_match(full_result):
    """
    ROW2 'SYNTHETIC PROMO C' has no UPC, item_number '1000003' is not in
    the supplier map, and 'SYNTHETIC PROMO' tokens share only 1/2 overlap
    with any catalog product (below the 70% threshold) → NO_MATCH.
    """
    mr = full_result.matched_invoice.results[2].match_result
    assert mr.status == MatchStatus.NO_MATCH
    assert mr.strategy_used is None


# ── ROW3 — NO_MATCH (UPC invalid check digit, not in catalog) ────────────────


def test_row3_no_match(full_result):
    """
    ROW3 UPC '024000000004' has an invalid check digit → no variants generated.
    The UPC is not in the catalog exactly.  item_number '1000004' is not in
    the supplier map → NO_MATCH.
    """
    mr = full_result.matched_invoice.results[3].match_result
    assert mr.status == MatchStatus.NO_MATCH
    assert mr.strategy_used is None


# ── Scenario 5: ROW4 — name-based REVIEW ─────────────────────────────────────


def test_row4_review_via_name(full_result):
    """
    ROW4 'SYNTHETIC ITEM E' (tokens: SYNTHETIC, ITEM) has no UPC and no
    item_number.  The name strategy finds prod_name 'SYNTHETIC ITEM EPSILON'
    (tokens: SYNTHETIC, ITEM, EPSILON): all invoice tokens are present in
    the catalog tokens → score=0.40 → single candidate → REVIEW name_size.
    """
    mr = full_result.matched_invoice.results[4].match_result
    assert mr.status == MatchStatus.REVIEW
    assert mr.strategy_used == "name_size"


def test_row4_name_candidate_product_id(_populate, full_result):
    """The REVIEW candidate resolves to prod_name."""
    mr = full_result.matched_invoice.results[4].match_result
    assert len(mr.review_candidates) == 1
    assert mr.review_candidates[0].catalog_product_id == _populate["prod_name_id"]


def test_row4_name_candidate_upc(full_result):
    mr = full_result.matched_invoice.results[4].match_result
    assert mr.review_candidates[0].main_upc == "NAMEONLY-E2E-001"


# ── Scenario 2: Pure UPC exact match (no supplier map) ───────────────────────


def test_upc_exact_match_status(engine, _populate):
    """
    Single-item invoice with UPC '012345678905' and no item_number.
    match_by_supplier_map skips (no item_number); match_by_upc finds
    prod_conflict by exact UPC → MATCHED upc_exact.
    """
    invoice = _single_item(
        "UPC EXACT ITEM",
        upc=_UPC_VALID_12,
        invoice_number="E2E-UPC-EXACT-001",
    )
    result = _run(invoice, engine)
    mr = result.matched_invoice.results[0].match_result
    assert result.status == ExtractionStatus.PROCESSED
    assert mr.status == MatchStatus.MATCHED
    assert mr.strategy_used == "upc_exact"


def test_upc_exact_match_candidate_id(engine, _populate):
    invoice = _single_item(
        "UPC EXACT ITEM",
        upc=_UPC_VALID_12,
        invoice_number="E2E-UPC-EXACT-002",
    )
    result = _run(invoice, engine)
    mr = result.matched_invoice.results[0].match_result
    assert mr.matched_candidate is not None
    assert mr.matched_candidate.catalog_product_id == _populate["prod_conflict_id"]
    assert mr.matched_candidate.main_upc == _UPC_VALID_12


# ── Scenario 6: CONFLICT (map and UPC identify different products) ────────────


def test_conflict_status(engine, _populate):
    """
    Item with UPC '012345678905' → prod_conflict AND
    item_number 'BV-CONFLICT-E2E' mapped to prod_map.
    Two deterministic sources disagree → CONFLICT.
    """
    invoice = _single_item(
        "CONFLICT ITEM",
        upc=_UPC_VALID_12,
        item_number="BV-CONFLICT-E2E",
        invoice_number="E2E-CONFLICT-001",
    )
    result = _run(invoice, engine)
    assert result.status == ExtractionStatus.PROCESSED
    mr = result.matched_invoice.results[0].match_result
    assert mr.status == MatchStatus.CONFLICT
    assert mr.strategy_used == "conflict"


def test_conflict_has_two_candidates(engine, _populate):
    """CONFLICT result always carries exactly two candidates."""
    invoice = _single_item(
        "CONFLICT ITEM",
        upc=_UPC_VALID_12,
        item_number="BV-CONFLICT-E2E",
        invoice_number="E2E-CONFLICT-002",
    )
    result = _run(invoice, engine)
    mr = result.matched_invoice.results[0].match_result
    assert len(mr.conflict_candidates) == 2


def test_conflict_candidate_product_ids(engine, _populate):
    """
    The two CONFLICT candidates must reference prod_map (map hit) and
    prod_conflict (UPC hit) — both different catalog products.
    """
    invoice = _single_item(
        "CONFLICT ITEM",
        upc=_UPC_VALID_12,
        item_number="BV-CONFLICT-E2E",
        invoice_number="E2E-CONFLICT-003",
    )
    result = _run(invoice, engine)
    mr = result.matched_invoice.results[0].match_result
    candidate_ids = {c.catalog_product_id for c in mr.conflict_candidates}
    assert _populate["prod_map_id"] in candidate_ids
    assert _populate["prod_conflict_id"] in candidate_ids
    assert len(candidate_ids) == 2


# ── Scenario 7: UPC variant REVIEW ───────────────────────────────────────────


def test_upc_variant_review_status(engine, _populate):
    """
    Invoice UPC '712345678904' (valid 12-digit check digit) has no exact
    catalog entry.  Its 11-digit variant '71234567890' is in the catalog
    as prod_variant → REVIEW upc_variant.
    """
    invoice = _single_item(
        "VARIANT ITEM",
        upc=_UPC_VARIANT_12,
        invoice_number="E2E-VARIANT-001",
    )
    result = _run(invoice, engine)
    assert result.status == ExtractionStatus.PROCESSED
    mr = result.matched_invoice.results[0].match_result
    assert mr.status == MatchStatus.REVIEW
    assert mr.strategy_used == "upc_variant"


def test_upc_variant_review_candidate_upc(engine, _populate):
    """The variant candidate's main_upc is the 11-digit catalog entry."""
    invoice = _single_item(
        "VARIANT ITEM",
        upc=_UPC_VARIANT_12,
        invoice_number="E2E-VARIANT-002",
    )
    result = _run(invoice, engine)
    mr = result.matched_invoice.results[0].match_result
    assert any(c.main_upc == _UPC_VARIANT_11 for c in mr.review_candidates)


def test_upc_variant_review_candidate_id(engine, _populate):
    """The variant candidate resolves to prod_variant."""
    invoice = _single_item(
        "VARIANT ITEM",
        upc=_UPC_VARIANT_12,
        invoice_number="E2E-VARIANT-003",
    )
    result = _run(invoice, engine)
    mr = result.matched_invoice.results[0].match_result
    assert any(
        c.catalog_product_id == _populate["prod_variant_id"]
        for c in mr.review_candidates
    )


# ── Scenario 8: WARNING-only invoice → PROCESSED, matching runs ───────────────


def test_warning_invoice_returns_processed(engine, _populate):
    """
    bottle_quantity=-1 is a WARNING (not ERROR) in the Breakthru validator.
    is_valid remains True → pipeline does not gate on VALIDATION_FAILED →
    matching runs → status=PROCESSED.
    """
    invoice = _single_item(
        "WARNING ITEM",
        upc=ROW0_UPC,              # exact UPC match so matching succeeds
        bottle_quantity=-1,        # triggers WARNING
        invoice_number="E2E-WARN-001",
    )
    result = _run(invoice, engine)
    assert result.status == ExtractionStatus.PROCESSED


def test_warning_invoice_matching_runs(engine, _populate):
    invoice = _single_item(
        "WARNING ITEM",
        upc=ROW0_UPC,
        bottle_quantity=-1,
        invoice_number="E2E-WARN-002",
    )
    result = _run(invoice, engine)
    assert result.matched_invoice is not None
    assert len(result.matched_invoice.results) == 1


def test_warning_invoice_validation_result_is_valid(engine, _populate):
    invoice = _single_item(
        "WARNING ITEM",
        upc=ROW0_UPC,
        bottle_quantity=-1,
        invoice_number="E2E-WARN-003",
    )
    result = _run(invoice, engine)
    assert isinstance(result.validation_result, ValidationResult)
    assert result.validation_result.is_valid is True


def test_warning_invoice_warnings_preserved(engine, _populate):
    """The WARNING issue from bottle_quantity=-1 is present in the result."""
    invoice = _single_item(
        "WARNING ITEM",
        upc=ROW0_UPC,
        bottle_quantity=-1,
        invoice_number="E2E-WARN-004",
    )
    result = _run(invoice, engine)
    assert len(result.validation_result.issues) >= 1
    assert all(
        i.severity == ValidationSeverity.WARNING
        for i in result.validation_result.issues
    )


# ── Scenario 9: VALIDATION_FAILED prevents matching ──────────────────────────


def test_validation_failed_status(engine, _populate):
    """
    An empty product_name is an ERROR in the Breakthru validator.
    is_valid=False → pipeline returns VALIDATION_FAILED immediately.
    """
    invoice = _single_item("", invoice_number="E2E-INVALID-001")
    result = _run(invoice, engine)
    assert result.status == ExtractionStatus.VALIDATION_FAILED


def test_validation_failed_matched_invoice_is_none(engine, _populate):
    """match_invoice must not be called when validation has ERROR issues."""
    invoice = _single_item("", invoice_number="E2E-INVALID-002")
    result = _run(invoice, engine)
    assert result.matched_invoice is None


def test_validation_failed_validation_result_is_invalid(engine, _populate):
    invoice = _single_item("", invoice_number="E2E-INVALID-003")
    result = _run(invoice, engine)
    assert isinstance(result.validation_result, ValidationResult)
    assert result.validation_result.is_valid is False


def test_validation_failed_raw_invoice_preserved(engine, _populate):
    """raw_invoice and universal_invoice are both present for debugging."""
    invoice = _single_item("", invoice_number="E2E-INVALID-004")
    result = _run(invoice, engine)
    assert result.raw_invoice is not None
    assert result.universal_invoice is not None


def test_validation_failed_error_field_is_none(engine, _populate):
    """The error field is for exceptions only; validation failures must not set it."""
    invoice = _single_item("", invoice_number="E2E-INVALID-005")
    result = _run(invoice, engine)
    assert result.error is None


# ── Scenario 10: EMPTY_INVOICE ────────────────────────────────────────────────


def test_empty_invoice_status(engine, _populate):
    """Zero line items → EMPTY_INVOICE after validation passes."""
    empty = BreakthruInvoice(
        vendor_name="Breakthru Beverage",
        invoice_number="E2E-EMPTY-001",
        invoice_date="12/22/2026",
        line_items=[],
        invoice_total="0.00",
    )
    result = _run(empty, engine)
    assert result.status == ExtractionStatus.EMPTY_INVOICE


def test_empty_invoice_matched_invoice_is_none(engine, _populate):
    empty = BreakthruInvoice(
        vendor_name="Breakthru Beverage",
        invoice_number="E2E-EMPTY-002",
        invoice_date="12/22/2026",
        line_items=[],
        invoice_total="0.00",
    )
    result = _run(empty, engine)
    assert result.matched_invoice is None


def test_empty_invoice_validation_result_is_set(engine, _populate):
    """Validation still runs for empty invoices; validation_result must be set."""
    empty = BreakthruInvoice(
        vendor_name="Breakthru Beverage",
        invoice_number="E2E-EMPTY-003",
        invoice_date="12/22/2026",
        line_items=[],
        invoice_total="0.00",
    )
    result = _run(empty, engine)
    assert isinstance(result.validation_result, ValidationResult)
    assert result.validation_result.is_valid is True


# ── Scenario 11: UNSUPPORTED_SUPPLIER ────────────────────────────────────────


def test_unsupported_supplier_status(engine, _populate):
    """
    OCR text without Breakthru keywords → detect_supplier() returns None →
    UNSUPPORTED_SUPPLIER.  extract_breakthru_invoice is never called.
    """
    invoice = _single_item("ANY PRODUCT", invoice_number="E2E-UNK-001")
    result = _run(invoice, engine, ocr=_UNKNOWN_OCR)
    assert result.status == ExtractionStatus.UNSUPPORTED_SUPPLIER


def test_unsupported_supplier_id_is_none(engine, _populate):
    invoice = _single_item("ANY PRODUCT", invoice_number="E2E-UNK-002")
    result = _run(invoice, engine, ocr=_UNKNOWN_OCR)
    assert result.supplier_id is None


def test_unsupported_supplier_validation_result_is_none(engine, _populate):
    """Validation never runs for unsupported suppliers."""
    invoice = _single_item("ANY PRODUCT", invoice_number="E2E-UNK-003")
    result = _run(invoice, engine, ocr=_UNKNOWN_OCR)
    assert result.validation_result is None


def test_unsupported_supplier_matched_invoice_is_none(engine, _populate):
    invoice = _single_item("ANY PRODUCT", invoice_number="E2E-UNK-004")
    result = _run(invoice, engine, ocr=_UNKNOWN_OCR)
    assert result.matched_invoice is None


# ── Scenarios 13 & 14: Database read-only verification ───────────────────────


def test_catalog_product_count_unchanged(engine, _populate):
    """
    Running the full pipeline must not INSERT any rows into catalog_products.
    Count is verified before and after the call in separate sessions.
    """
    with Session(engine) as s:
        count_before = s.scalar(
            select(func.count()).select_from(CatalogProduct)
        )

    _run(make_synthetic_invoice(), engine)

    with Session(engine) as s:
        count_after = s.scalar(
            select(func.count()).select_from(CatalogProduct)
        )

    assert count_before == count_after


def test_supplier_mapping_count_unchanged(engine, _populate):
    """
    Running the full pipeline must not INSERT any rows into supplier_product_map.
    _populate committed exactly 3 mappings; count must remain 3.
    """
    with Session(engine) as s:
        count_before = s.scalar(
            select(func.count()).select_from(SupplierProductMap)
        )

    _run(make_synthetic_invoice(), engine)

    with Session(engine) as s:
        count_after = s.scalar(
            select(func.count()).select_from(SupplierProductMap)
        )

    assert count_before == count_after
    assert count_after == 3  # exactly the 3 mappings created in _populate


def test_existing_catalog_product_unmodified(engine, _populate):
    """
    The pipeline must not UPDATE or DELETE existing catalog records.
    Verify prod_exact's item_name and main_upc are identical before and
    after a pipeline call.
    """
    prod_exact_id = _populate["prod_exact_id"]

    with Session(engine) as s:
        prod = s.get(CatalogProduct, prod_exact_id)
        name_before = prod.item_name
        upc_before  = prod.main_upc

    _run(make_synthetic_invoice(), engine)

    with Session(engine) as s:
        prod = s.get(CatalogProduct, prod_exact_id)
        assert prod.item_name == name_before
        assert prod.main_upc  == upc_before


def test_no_new_supplier_mappings_created(engine, _populate):
    """
    The pipeline is read-only with respect to supplier mappings.
    After processing an invoice whose line items all have item_numbers
    not in the supplier map, no new mappings must be created.
    """
    # ROW2 and ROW3 from make_synthetic_invoice() have item_numbers
    # ("1000003", "1000004") not in the supplier map.  If the pipeline
    # incorrectly called create_mapping(), the count would increase.
    with Session(engine) as s:
        count_before = s.scalar(
            select(func.count()).select_from(SupplierProductMap)
        )

    _run(make_synthetic_invoice(), engine)

    with Session(engine) as s:
        count_after = s.scalar(
            select(func.count()).select_from(SupplierProductMap)
        )

    assert count_after == count_before


# ── R12: MatchedInvoice convenience methods through full pipeline ─────────────


def test_matched_invoice_convenience_methods(full_result):
    """
    Verify that MatchedInvoice.matched(), needs_review(), unmatched(), and
    summary() return correct results when accessed through the object produced
    by extract_and_match() (not via match_invoice() directly).

    Expected from the five-row synthetic invoice:
      matched()      → ROW0 (supplier_map+upc_exact) + ROW1 (supplier_map) = 2
      needs_review() → ROW4 (name_size REVIEW)                             = 1
      unmatched()    → ROW2 (NO_MATCH) + ROW3 (NO_MATCH)                   = 2
      summary()      → non-empty string containing the word "MATCHED"
    """
    mi = full_result.matched_invoice
    assert mi is not None, "matched_invoice must be set for a PROCESSED result"

    matched      = mi.matched()
    needs_review = mi.needs_review()
    unmatched    = mi.unmatched()
    summary      = mi.summary()

    assert len(matched)      == 2, f"expected 2 MATCHED items, got {len(matched)}"
    assert len(needs_review) == 1, f"expected 1 REVIEW item, got {len(needs_review)}"
    assert len(unmatched)    == 2, f"expected 2 NO_MATCH items, got {len(unmatched)}"

    # summary() returns dict[MatchStatus, int] with all five statuses present.
    assert isinstance(summary, dict), "summary() must return a dict"
    assert MatchStatus.MATCHED in summary, "summary() must contain MATCHED key"
    assert summary[MatchStatus.MATCHED]      == 2, f"expected 2 MATCHED in summary, got {summary[MatchStatus.MATCHED]}"
    assert summary[MatchStatus.REVIEW]       == 1, f"expected 1 REVIEW in summary, got {summary[MatchStatus.REVIEW]}"
    assert summary[MatchStatus.NO_MATCH]     == 2, f"expected 2 NO_MATCH in summary, got {summary[MatchStatus.NO_MATCH]}"
    assert summary[MatchStatus.CONFLICT]     == 0, f"expected 0 CONFLICT in summary, got {summary[MatchStatus.CONFLICT]}"
    assert summary[MatchStatus.AMBIGUOUS]    == 0, f"expected 0 AMBIGUOUS in summary, got {summary[MatchStatus.AMBIGUOUS]}"
