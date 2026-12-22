"""
Integration tests for app/extraction_pipeline.py.

All tests use:
- unittest.mock.patch to avoid real OCR, AI extraction, and file I/O.
- An in-memory SQLite catalog (empty — no products added).
- Synthetic BreakthruInvoice and BreakthruLineItem objects.

No real invoice files, real OCR output, or API credentials are used.

Patch targets
─────────────
All patches target the names as imported inside app.extraction_pipeline:
  app.extraction_pipeline.extract_invoice_text
  app.extraction_pipeline.extract_breakthru_invoice
  app.extraction_pipeline.match_invoice

Coverage
────────
- Successful Breakthru extraction → PROCESSED
- All ExtractionResult fields populated correctly on success
- Unknown supplier → UNSUPPORTED_SUPPLIER
- Southern Glazer's (detected but no extractor) → UNSUPPORTED_SUPPLIER
- Parser failure (ValueError) → EXTRACTION_FAILED
- Extractor failure (ValueError) → EXTRACTION_FAILED
- Empty invoice (0 line items) → EMPTY_INVOICE
- FileNotFoundError propagates to caller (not caught)
- match_invoice not called for UNSUPPORTED_SUPPLIER
- match_invoice not called for EMPTY_INVOICE
- Session not committed during the pipeline call
- PROCESSED result can contain products that are unmatched (NO_MATCH)
- Original BreakthruInvoice not mutated by the pipeline
- Southern Glazer's supplier_id is preserved in the result
- UNSUPPORTED_SUPPLIER: raw_invoice and universal_invoice are None
- EMPTY_INVOICE: raw_invoice and universal_invoice are populated
- Supplier detection integration: vendor_name from AI is re-detected correctly
- Clean invoice: validation_result populated with no issues
- Warning-only invoice → PROCESSED, warnings preserved, matching runs
- ERROR invoice → VALIDATION_FAILED, matching skipped
- VALIDATION_FAILED: raw_invoice and universal_invoice both preserved
- VALIDATION_FAILED: session.commit() never called
- UNSUPPORTED_SUPPLIER / EXTRACTION_FAILED: validation_result is None
- EMPTY_INVOICE: validation_result is set and is_valid is True
"""

from unittest.mock import MagicMock, call, patch

import pytest
from sqlalchemy.orm import Session

from app.extraction_pipeline import (
    ExtractionResult,
    ExtractionStatus,
    extract_and_match,
)
from app.models.invoice import UniversalInvoice
from app.models.validation import ValidationResult, ValidationSeverity
from app.pos.catalog.database import create_catalog_engine
from app.pos.matching import MatchedInvoice
from app.pos.matching.matched_invoice import SupplierResolution
from app.pos.matching.models import MatchStatus
from app.suppliers.breakthru.models import BreakthruInvoice, BreakthruLineItem


# ── OCR text constants ────────────────────────────────────────────────────────
# Each string contains the keyword detect_supplier needs to identify the supplier.

_BREAKTHRU_OCR = "Invoice from Breakthru Beverage Illinois"
_UNKNOWN_OCR   = "Invoice from Unknown Distributor LLC"
_SG_OCR        = "Invoice from Southern Glazer's Wine and Spirits"

_FAKE_PATH = "invoices/test_invoice.pdf"


# ── Helpers ───────────────────────────────────────────────────────────────────


def _make_bt_invoice(n_items: int = 1) -> BreakthruInvoice:
    """Synthetic BreakthruInvoice with n_items product rows."""
    return BreakthruInvoice(
        vendor_name="Breakthru Beverage",
        invoice_number="INV-TEST-001",
        invoice_date="12/01/2026",
        line_items=[
            BreakthruLineItem(product_name=f"PRODUCT {i}")
            for i in range(n_items)
        ],
        invoice_total="100.00",
    )


def _make_bt_invoice_empty() -> BreakthruInvoice:
    """Synthetic BreakthruInvoice with no line items."""
    return _make_bt_invoice(n_items=0)


def _make_bt_invoice_invalid() -> BreakthruInvoice:
    """
    Synthetic invoice with one line item whose product_name is empty.

    An empty product_name is an ERROR in the Breakthru validator, so
    validate_breakthru_invoice() will return is_valid=False.
    """
    return BreakthruInvoice(
        vendor_name="Breakthru Beverage",
        invoice_number="INV-INVALID-001",
        invoice_date="12/01/2026",
        line_items=[BreakthruLineItem(product_name="")],
        invoice_total="100.00",
    )


def _make_bt_invoice_with_warning() -> BreakthruInvoice:
    """
    Synthetic invoice with one item whose bottle_quantity is negative.

    A negative bottle_quantity is a WARNING (not ERROR) in the Breakthru
    validator, so validate_breakthru_invoice() returns is_valid=True.
    """
    return BreakthruInvoice(
        vendor_name="Breakthru Beverage",
        invoice_number="INV-WARN-001",
        invoice_date="12/01/2026",
        line_items=[BreakthruLineItem(product_name="PRODUCT 0", bottle_quantity=-1)],
        invoice_total="100.00",
    )


# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def engine():
    """Module-scoped empty in-memory catalog.  No products are added."""
    return create_catalog_engine("sqlite:///:memory:")


@pytest.fixture()
def session(engine):
    with Session(engine) as s:
        s.begin()
        try:
            yield s
        finally:
            s.rollback()


# ── Successful Breakthru path ─────────────────────────────────────────────────


def test_breakthru_successful_returns_processed(session):
    with patch("app.extraction_pipeline.extract_invoice_text", return_value=_BREAKTHRU_OCR):
        with patch("app.extraction_pipeline.extract_breakthru_invoice", return_value=_make_bt_invoice()):
            result = extract_and_match(_FAKE_PATH, session)
    assert result.status == ExtractionStatus.PROCESSED


def test_result_supplier_id_is_breakthru(session):
    with patch("app.extraction_pipeline.extract_invoice_text", return_value=_BREAKTHRU_OCR):
        with patch("app.extraction_pipeline.extract_breakthru_invoice", return_value=_make_bt_invoice()):
            result = extract_and_match(_FAKE_PATH, session)
    assert result.supplier_id == "breakthru"


def test_result_file_path_preserved(session):
    with patch("app.extraction_pipeline.extract_invoice_text", return_value=_BREAKTHRU_OCR):
        with patch("app.extraction_pipeline.extract_breakthru_invoice", return_value=_make_bt_invoice()):
            result = extract_and_match(_FAKE_PATH, session)
    assert result.file_path == _FAKE_PATH


def test_result_raw_text_preserved(session):
    with patch("app.extraction_pipeline.extract_invoice_text", return_value=_BREAKTHRU_OCR):
        with patch("app.extraction_pipeline.extract_breakthru_invoice", return_value=_make_bt_invoice()):
            result = extract_and_match(_FAKE_PATH, session)
    assert result.raw_text == _BREAKTHRU_OCR


def test_result_raw_invoice_is_breakthru_invoice(session):
    bt = _make_bt_invoice()
    with patch("app.extraction_pipeline.extract_invoice_text", return_value=_BREAKTHRU_OCR):
        with patch("app.extraction_pipeline.extract_breakthru_invoice", return_value=bt):
            result = extract_and_match(_FAKE_PATH, session)
    assert isinstance(result.raw_invoice, BreakthruInvoice)


def test_result_universal_invoice_is_universal_invoice(session):
    with patch("app.extraction_pipeline.extract_invoice_text", return_value=_BREAKTHRU_OCR):
        with patch("app.extraction_pipeline.extract_breakthru_invoice", return_value=_make_bt_invoice()):
            result = extract_and_match(_FAKE_PATH, session)
    assert isinstance(result.universal_invoice, UniversalInvoice)


def test_result_matched_invoice_is_matched_invoice(session):
    with patch("app.extraction_pipeline.extract_invoice_text", return_value=_BREAKTHRU_OCR):
        with patch("app.extraction_pipeline.extract_breakthru_invoice", return_value=_make_bt_invoice()):
            result = extract_and_match(_FAKE_PATH, session)
    assert isinstance(result.matched_invoice, MatchedInvoice)


def test_result_error_is_none_on_success(session):
    with patch("app.extraction_pipeline.extract_invoice_text", return_value=_BREAKTHRU_OCR):
        with patch("app.extraction_pipeline.extract_breakthru_invoice", return_value=_make_bt_invoice()):
            result = extract_and_match(_FAKE_PATH, session)
    assert result.error is None


def test_result_line_item_count_matches_invoice(session):
    """
    universal_invoice.line_items count must equal the number of items
    the AI extractor returned.
    """
    with patch("app.extraction_pipeline.extract_invoice_text", return_value=_BREAKTHRU_OCR):
        with patch("app.extraction_pipeline.extract_breakthru_invoice", return_value=_make_bt_invoice(3)):
            result = extract_and_match(_FAKE_PATH, session)
    assert len(result.universal_invoice.line_items) == 3
    assert len(result.matched_invoice.results) == 3


def test_supplier_detection_integration_vendor_name(session):
    """
    match_invoice() re-detects the supplier from universal_invoice.supplier_name.
    'Breakthru Beverage' (the AI default) must resolve to supplier_resolution=RESOLVED.
    """
    with patch("app.extraction_pipeline.extract_invoice_text", return_value=_BREAKTHRU_OCR):
        with patch("app.extraction_pipeline.extract_breakthru_invoice", return_value=_make_bt_invoice()):
            result = extract_and_match(_FAKE_PATH, session)
    assert result.matched_invoice.supplier_resolution == SupplierResolution.RESOLVED
    assert result.matched_invoice.supplier_id == "breakthru"


# ── PROCESSED with unmatched products ────────────────────────────────────────


def test_processed_even_when_all_products_unmatched(session):
    """
    PROCESSED is returned when extraction and matching complete, regardless
    of individual product match outcomes.  With an empty catalog every item
    gets NO_MATCH — the pipeline status must still be PROCESSED.
    """
    with patch("app.extraction_pipeline.extract_invoice_text", return_value=_BREAKTHRU_OCR):
        with patch("app.extraction_pipeline.extract_breakthru_invoice", return_value=_make_bt_invoice(2)):
            result = extract_and_match(_FAKE_PATH, session)
    assert result.status == ExtractionStatus.PROCESSED
    # Catalog is empty → all items are NO_MATCH
    assert all(
        r.match_result.status == MatchStatus.NO_MATCH
        for r in result.matched_invoice.results
    )


# ── UNSUPPORTED_SUPPLIER ──────────────────────────────────────────────────────


def test_unknown_supplier_returns_unsupported(session):
    with patch("app.extraction_pipeline.extract_invoice_text", return_value=_UNKNOWN_OCR):
        result = extract_and_match(_FAKE_PATH, session)
    assert result.status == ExtractionStatus.UNSUPPORTED_SUPPLIER


def test_unknown_supplier_id_is_none(session):
    with patch("app.extraction_pipeline.extract_invoice_text", return_value=_UNKNOWN_OCR):
        result = extract_and_match(_FAKE_PATH, session)
    assert result.supplier_id is None


def test_southern_glazers_returns_unsupported(session):
    """Southern Glazer's is detected but has no extractor → UNSUPPORTED_SUPPLIER."""
    with patch("app.extraction_pipeline.extract_invoice_text", return_value=_SG_OCR):
        result = extract_and_match(_FAKE_PATH, session)
    assert result.status == ExtractionStatus.UNSUPPORTED_SUPPLIER


def test_southern_glazers_supplier_id_preserved(session):
    """The detected supplier_id is preserved even for unsupported suppliers."""
    with patch("app.extraction_pipeline.extract_invoice_text", return_value=_SG_OCR):
        result = extract_and_match(_FAKE_PATH, session)
    assert result.supplier_id == "southern_glazers"


def test_unsupported_supplier_raw_invoice_is_none(session):
    with patch("app.extraction_pipeline.extract_invoice_text", return_value=_UNKNOWN_OCR):
        result = extract_and_match(_FAKE_PATH, session)
    assert result.raw_invoice is None


def test_unsupported_supplier_universal_invoice_is_none(session):
    with patch("app.extraction_pipeline.extract_invoice_text", return_value=_UNKNOWN_OCR):
        result = extract_and_match(_FAKE_PATH, session)
    assert result.universal_invoice is None


def test_unsupported_supplier_matched_invoice_is_none(session):
    with patch("app.extraction_pipeline.extract_invoice_text", return_value=_UNKNOWN_OCR):
        result = extract_and_match(_FAKE_PATH, session)
    assert result.matched_invoice is None


def test_unsupported_supplier_raw_text_preserved(session):
    """raw_text is still available for debugging even when supplier is unsupported."""
    with patch("app.extraction_pipeline.extract_invoice_text", return_value=_UNKNOWN_OCR):
        result = extract_and_match(_FAKE_PATH, session)
    assert result.raw_text == _UNKNOWN_OCR


def test_matching_not_called_for_unsupported_supplier(session):
    """match_invoice must not be called when the supplier is unsupported."""
    with patch("app.extraction_pipeline.extract_invoice_text", return_value=_UNKNOWN_OCR):
        with patch("app.extraction_pipeline.match_invoice") as mock_match:
            extract_and_match(_FAKE_PATH, session)
    mock_match.assert_not_called()


# ── EXTRACTION_FAILED: parser error ──────────────────────────────────────────


def test_parser_failure_returns_extraction_failed(session):
    with patch("app.extraction_pipeline.extract_invoice_text",
               side_effect=ValueError("No text could be extracted from this invoice.")):
        result = extract_and_match(_FAKE_PATH, session)
    assert result.status == ExtractionStatus.EXTRACTION_FAILED


def test_parser_failure_error_message_populated(session):
    with patch("app.extraction_pipeline.extract_invoice_text",
               side_effect=ValueError("No text could be extracted from this invoice.")):
        result = extract_and_match(_FAKE_PATH, session)
    assert result.error is not None
    assert len(result.error) > 0


def test_parser_failure_includes_exception_detail(session):
    """The error field must contain the original exception message."""
    with patch("app.extraction_pipeline.extract_invoice_text",
               side_effect=ValueError("Unsupported file type: .tiff")):
        result = extract_and_match(_FAKE_PATH, session)
    assert "Unsupported file type" in result.error


def test_parser_failure_supplier_id_is_none(session):
    """When parsing fails, no supplier detection ran."""
    with patch("app.extraction_pipeline.extract_invoice_text",
               side_effect=ValueError("No text")):
        result = extract_and_match(_FAKE_PATH, session)
    assert result.supplier_id is None


def test_parser_failure_raw_text_is_none(session):
    with patch("app.extraction_pipeline.extract_invoice_text",
               side_effect=ValueError("No text")):
        result = extract_and_match(_FAKE_PATH, session)
    assert result.raw_text is None


# ── EXTRACTION_FAILED: extractor error ───────────────────────────────────────


def test_extractor_failure_returns_extraction_failed(session):
    with patch("app.extraction_pipeline.extract_invoice_text", return_value=_BREAKTHRU_OCR):
        with patch("app.extraction_pipeline.extract_breakthru_invoice",
                   side_effect=ValueError("OpenAI could not return a valid Breakthru invoice.")):
            result = extract_and_match(_FAKE_PATH, session)
    assert result.status == ExtractionStatus.EXTRACTION_FAILED


def test_extractor_failure_error_message_populated(session):
    with patch("app.extraction_pipeline.extract_invoice_text", return_value=_BREAKTHRU_OCR):
        with patch("app.extraction_pipeline.extract_breakthru_invoice",
                   side_effect=ValueError("OpenAI could not return a valid Breakthru invoice.")):
            result = extract_and_match(_FAKE_PATH, session)
    assert result.error is not None


def test_extractor_failure_includes_exception_detail(session):
    with patch("app.extraction_pipeline.extract_invoice_text", return_value=_BREAKTHRU_OCR):
        with patch("app.extraction_pipeline.extract_breakthru_invoice",
                   side_effect=ValueError("OpenAI could not return a valid Breakthru invoice.")):
            result = extract_and_match(_FAKE_PATH, session)
    assert "OpenAI" in result.error or "extraction failed" in result.error.lower()


def test_extractor_failure_supplier_id_preserved(session):
    """supplier_id is populated even when extraction fails — we knew the supplier."""
    with patch("app.extraction_pipeline.extract_invoice_text", return_value=_BREAKTHRU_OCR):
        with patch("app.extraction_pipeline.extract_breakthru_invoice",
                   side_effect=ValueError("API error")):
            result = extract_and_match(_FAKE_PATH, session)
    assert result.supplier_id == "breakthru"


def test_extractor_failure_raw_text_preserved(session):
    with patch("app.extraction_pipeline.extract_invoice_text", return_value=_BREAKTHRU_OCR):
        with patch("app.extraction_pipeline.extract_breakthru_invoice",
                   side_effect=ValueError("API error")):
            result = extract_and_match(_FAKE_PATH, session)
    assert result.raw_text == _BREAKTHRU_OCR


def test_extractor_failure_raw_invoice_is_none(session):
    with patch("app.extraction_pipeline.extract_invoice_text", return_value=_BREAKTHRU_OCR):
        with patch("app.extraction_pipeline.extract_breakthru_invoice",
                   side_effect=ValueError("API error")):
            result = extract_and_match(_FAKE_PATH, session)
    assert result.raw_invoice is None


# ── EMPTY_INVOICE ─────────────────────────────────────────────────────────────


def test_empty_invoice_returns_empty_invoice_status(session):
    with patch("app.extraction_pipeline.extract_invoice_text", return_value=_BREAKTHRU_OCR):
        with patch("app.extraction_pipeline.extract_breakthru_invoice",
                   return_value=_make_bt_invoice_empty()):
            result = extract_and_match(_FAKE_PATH, session)
    assert result.status == ExtractionStatus.EMPTY_INVOICE


def test_empty_invoice_matched_invoice_is_none(session):
    """Matching must not be called when there are no line items."""
    with patch("app.extraction_pipeline.extract_invoice_text", return_value=_BREAKTHRU_OCR):
        with patch("app.extraction_pipeline.extract_breakthru_invoice",
                   return_value=_make_bt_invoice_empty()):
            result = extract_and_match(_FAKE_PATH, session)
    assert result.matched_invoice is None


def test_empty_invoice_raw_invoice_preserved(session):
    """The empty BreakthruInvoice is still present in the result for debugging."""
    with patch("app.extraction_pipeline.extract_invoice_text", return_value=_BREAKTHRU_OCR):
        with patch("app.extraction_pipeline.extract_breakthru_invoice",
                   return_value=_make_bt_invoice_empty()):
            result = extract_and_match(_FAKE_PATH, session)
    assert isinstance(result.raw_invoice, BreakthruInvoice)


def test_empty_invoice_universal_invoice_preserved(session):
    """The converted empty UniversalInvoice is present in the result for debugging."""
    with patch("app.extraction_pipeline.extract_invoice_text", return_value=_BREAKTHRU_OCR):
        with patch("app.extraction_pipeline.extract_breakthru_invoice",
                   return_value=_make_bt_invoice_empty()):
            result = extract_and_match(_FAKE_PATH, session)
    assert isinstance(result.universal_invoice, UniversalInvoice)
    assert result.universal_invoice.line_items == []


def test_matching_not_called_for_empty_invoice(session):
    """match_invoice must not be called when the invoice has no line items."""
    with patch("app.extraction_pipeline.extract_invoice_text", return_value=_BREAKTHRU_OCR):
        with patch("app.extraction_pipeline.extract_breakthru_invoice",
                   return_value=_make_bt_invoice_empty()):
            with patch("app.extraction_pipeline.match_invoice") as mock_match:
                extract_and_match(_FAKE_PATH, session)
    mock_match.assert_not_called()


# ── FileNotFoundError propagation ────────────────────────────────────────────


def test_missing_file_propagates(session):
    """FileNotFoundError from the parser must propagate, not become EXTRACTION_FAILED."""
    with patch("app.extraction_pipeline.extract_invoice_text",
               side_effect=FileNotFoundError("Invoice not found: missing.pdf")):
        with pytest.raises(FileNotFoundError):
            extract_and_match("missing.pdf", session)


# ── Session not committed ─────────────────────────────────────────────────────


def test_session_not_committed(engine):
    """
    The pipeline must never call session.commit().
    Verified by wrapping the session's commit method and asserting no call occurred.
    """
    with Session(engine) as s:
        commit_calls = []
        original_commit = s.commit

        def _tracking_commit():
            commit_calls.append(True)
            return original_commit()

        s.commit = _tracking_commit

        with patch("app.extraction_pipeline.extract_invoice_text", return_value=_BREAKTHRU_OCR):
            with patch("app.extraction_pipeline.extract_breakthru_invoice",
                       return_value=_make_bt_invoice()):
                extract_and_match(_FAKE_PATH, s)

        assert commit_calls == [], "session.commit() must not be called by the pipeline"


# ── Immutability ──────────────────────────────────────────────────────────────


def test_original_breakthru_invoice_not_mutated(session):
    """The BreakthruInvoice returned by the extractor must not be altered."""
    bt = _make_bt_invoice()
    original_vendor = bt.vendor_name
    original_number = bt.invoice_number
    original_item_count = len(bt.line_items)

    with patch("app.extraction_pipeline.extract_invoice_text", return_value=_BREAKTHRU_OCR):
        with patch("app.extraction_pipeline.extract_breakthru_invoice", return_value=bt):
            extract_and_match(_FAKE_PATH, session)

    assert bt.vendor_name == original_vendor
    assert bt.invoice_number == original_number
    assert len(bt.line_items) == original_item_count


def test_original_universal_invoice_not_mutated(session):
    """
    The UniversalInvoice produced by the converter must not be mutated.
    matched_pos_sku and matched_pos_product_id on its line items must remain None.
    """
    with patch("app.extraction_pipeline.extract_invoice_text", return_value=_BREAKTHRU_OCR):
        with patch("app.extraction_pipeline.extract_breakthru_invoice",
                   return_value=_make_bt_invoice()):
            result = extract_and_match(_FAKE_PATH, session)

    for item in result.universal_invoice.line_items:
        assert item.matched_pos_sku is None
        assert item.matched_pos_product_id is None


# ── Validation — clean invoice ────────────────────────────────────────────────


def test_clean_invoice_validation_result_is_set(session):
    """A clean invoice must carry a ValidationResult (not None)."""
    with patch("app.extraction_pipeline.extract_invoice_text", return_value=_BREAKTHRU_OCR):
        with patch("app.extraction_pipeline.extract_breakthru_invoice",
                   return_value=_make_bt_invoice()):
            result = extract_and_match(_FAKE_PATH, session)
    assert isinstance(result.validation_result, ValidationResult)


def test_clean_invoice_no_validation_issues(session):
    with patch("app.extraction_pipeline.extract_invoice_text", return_value=_BREAKTHRU_OCR):
        with patch("app.extraction_pipeline.extract_breakthru_invoice",
                   return_value=_make_bt_invoice()):
            result = extract_and_match(_FAKE_PATH, session)
    assert result.validation_result.issues == []


def test_clean_invoice_validation_result_is_valid(session):
    with patch("app.extraction_pipeline.extract_invoice_text", return_value=_BREAKTHRU_OCR):
        with patch("app.extraction_pipeline.extract_breakthru_invoice",
                   return_value=_make_bt_invoice()):
            result = extract_and_match(_FAKE_PATH, session)
    assert result.validation_result.is_valid is True


# ── Validation — WARNING-only invoice ────────────────────────────────────────


def test_warning_invoice_returns_processed(session):
    """Warnings alone must not block matching; status must be PROCESSED."""
    with patch("app.extraction_pipeline.extract_invoice_text", return_value=_BREAKTHRU_OCR):
        with patch("app.extraction_pipeline.extract_breakthru_invoice",
                   return_value=_make_bt_invoice_with_warning()):
            result = extract_and_match(_FAKE_PATH, session)
    assert result.status == ExtractionStatus.PROCESSED


def test_warning_invoice_matching_runs(session):
    """match_invoice must be called even when there are validation warnings."""
    with patch("app.extraction_pipeline.extract_invoice_text", return_value=_BREAKTHRU_OCR):
        with patch("app.extraction_pipeline.extract_breakthru_invoice",
                   return_value=_make_bt_invoice_with_warning()):
            result = extract_and_match(_FAKE_PATH, session)
    assert result.matched_invoice is not None


def test_warning_invoice_validation_result_preserved(session):
    with patch("app.extraction_pipeline.extract_invoice_text", return_value=_BREAKTHRU_OCR):
        with patch("app.extraction_pipeline.extract_breakthru_invoice",
                   return_value=_make_bt_invoice_with_warning()):
            result = extract_and_match(_FAKE_PATH, session)
    assert isinstance(result.validation_result, ValidationResult)


def test_warning_invoice_is_valid_despite_warnings(session):
    """is_valid must be True when there are only WARNINGs."""
    with patch("app.extraction_pipeline.extract_invoice_text", return_value=_BREAKTHRU_OCR):
        with patch("app.extraction_pipeline.extract_breakthru_invoice",
                   return_value=_make_bt_invoice_with_warning()):
            result = extract_and_match(_FAKE_PATH, session)
    assert result.validation_result.is_valid is True


def test_warning_invoice_warnings_present_in_result(session):
    """The WARNING issues must be preserved on the result even though matching ran."""
    with patch("app.extraction_pipeline.extract_invoice_text", return_value=_BREAKTHRU_OCR):
        with patch("app.extraction_pipeline.extract_breakthru_invoice",
                   return_value=_make_bt_invoice_with_warning()):
            result = extract_and_match(_FAKE_PATH, session)
    assert len(result.validation_result.issues) >= 1
    assert all(
        i.severity == ValidationSeverity.WARNING
        for i in result.validation_result.issues
    )


# ── Validation — ERROR invoice → VALIDATION_FAILED ───────────────────────────


def test_error_invoice_returns_validation_failed(session):
    with patch("app.extraction_pipeline.extract_invoice_text", return_value=_BREAKTHRU_OCR):
        with patch("app.extraction_pipeline.extract_breakthru_invoice",
                   return_value=_make_bt_invoice_invalid()):
            result = extract_and_match(_FAKE_PATH, session)
    assert result.status == ExtractionStatus.VALIDATION_FAILED


def test_error_invoice_matching_not_called(session):
    """match_invoice must not be called when validation has ERROR issues."""
    with patch("app.extraction_pipeline.extract_invoice_text", return_value=_BREAKTHRU_OCR):
        with patch("app.extraction_pipeline.extract_breakthru_invoice",
                   return_value=_make_bt_invoice_invalid()):
            with patch("app.extraction_pipeline.match_invoice") as mock_match:
                extract_and_match(_FAKE_PATH, session)
    mock_match.assert_not_called()


def test_error_invoice_raw_invoice_preserved(session):
    """raw_invoice must be populated even when validation fails."""
    with patch("app.extraction_pipeline.extract_invoice_text", return_value=_BREAKTHRU_OCR):
        with patch("app.extraction_pipeline.extract_breakthru_invoice",
                   return_value=_make_bt_invoice_invalid()):
            result = extract_and_match(_FAKE_PATH, session)
    assert isinstance(result.raw_invoice, BreakthruInvoice)


def test_error_invoice_universal_invoice_preserved(session):
    """universal_invoice must be populated even when validation fails."""
    with patch("app.extraction_pipeline.extract_invoice_text", return_value=_BREAKTHRU_OCR):
        with patch("app.extraction_pipeline.extract_breakthru_invoice",
                   return_value=_make_bt_invoice_invalid()):
            result = extract_and_match(_FAKE_PATH, session)
    assert isinstance(result.universal_invoice, UniversalInvoice)


def test_error_invoice_matched_invoice_is_none(session):
    with patch("app.extraction_pipeline.extract_invoice_text", return_value=_BREAKTHRU_OCR):
        with patch("app.extraction_pipeline.extract_breakthru_invoice",
                   return_value=_make_bt_invoice_invalid()):
            result = extract_and_match(_FAKE_PATH, session)
    assert result.matched_invoice is None


def test_error_invoice_error_field_is_none(session):
    """The error field is for exceptions only; validation failures must not set it."""
    with patch("app.extraction_pipeline.extract_invoice_text", return_value=_BREAKTHRU_OCR):
        with patch("app.extraction_pipeline.extract_breakthru_invoice",
                   return_value=_make_bt_invoice_invalid()):
            result = extract_and_match(_FAKE_PATH, session)
    assert result.error is None


def test_error_invoice_validation_result_is_invalid(session):
    with patch("app.extraction_pipeline.extract_invoice_text", return_value=_BREAKTHRU_OCR):
        with patch("app.extraction_pipeline.extract_breakthru_invoice",
                   return_value=_make_bt_invoice_invalid()):
            result = extract_and_match(_FAKE_PATH, session)
    assert result.validation_result.is_valid is False


def test_error_invoice_validation_issues_present(session):
    with patch("app.extraction_pipeline.extract_invoice_text", return_value=_BREAKTHRU_OCR):
        with patch("app.extraction_pipeline.extract_breakthru_invoice",
                   return_value=_make_bt_invoice_invalid()):
            result = extract_and_match(_FAKE_PATH, session)
    assert len(result.validation_result.issues) >= 1


def test_error_invoice_supplier_id_preserved(session):
    with patch("app.extraction_pipeline.extract_invoice_text", return_value=_BREAKTHRU_OCR):
        with patch("app.extraction_pipeline.extract_breakthru_invoice",
                   return_value=_make_bt_invoice_invalid()):
            result = extract_and_match(_FAKE_PATH, session)
    assert result.supplier_id == "breakthru"


def test_error_invoice_raw_text_preserved(session):
    with patch("app.extraction_pipeline.extract_invoice_text", return_value=_BREAKTHRU_OCR):
        with patch("app.extraction_pipeline.extract_breakthru_invoice",
                   return_value=_make_bt_invoice_invalid()):
            result = extract_and_match(_FAKE_PATH, session)
    assert result.raw_text == _BREAKTHRU_OCR


def test_validation_failed_session_not_committed(engine):
    """session.commit() must not be called even on the VALIDATION_FAILED path."""
    with Session(engine) as s:
        commit_calls = []
        original_commit = s.commit

        def _tracking_commit():
            commit_calls.append(True)
            return original_commit()

        s.commit = _tracking_commit

        with patch("app.extraction_pipeline.extract_invoice_text", return_value=_BREAKTHRU_OCR):
            with patch("app.extraction_pipeline.extract_breakthru_invoice",
                       return_value=_make_bt_invoice_invalid()):
                extract_and_match(_FAKE_PATH, s)

        assert commit_calls == [], "session.commit() must not be called on VALIDATION_FAILED"


def test_error_invoice_raw_invoice_not_mutated(session):
    """The BreakthruInvoice must not be altered even when validation fails."""
    bt = _make_bt_invoice_invalid()
    original_name = bt.vendor_name
    original_number = bt.invoice_number
    original_item_count = len(bt.line_items)

    with patch("app.extraction_pipeline.extract_invoice_text", return_value=_BREAKTHRU_OCR):
        with patch("app.extraction_pipeline.extract_breakthru_invoice", return_value=bt):
            extract_and_match(_FAKE_PATH, session)

    assert bt.vendor_name == original_name
    assert bt.invoice_number == original_number
    assert len(bt.line_items) == original_item_count


# ── Validation — existing status behavior with validation_result ──────────────


def test_unsupported_supplier_validation_result_is_none(session):
    """Validation never runs for unsupported suppliers."""
    with patch("app.extraction_pipeline.extract_invoice_text", return_value=_UNKNOWN_OCR):
        result = extract_and_match(_FAKE_PATH, session)
    assert result.validation_result is None


def test_extraction_failed_validation_result_is_none(session):
    """Validation never runs when extraction raises an exception."""
    with patch("app.extraction_pipeline.extract_invoice_text", return_value=_BREAKTHRU_OCR):
        with patch("app.extraction_pipeline.extract_breakthru_invoice",
                   side_effect=ValueError("API error")):
            result = extract_and_match(_FAKE_PATH, session)
    assert result.validation_result is None


def test_empty_invoice_validation_result_is_set(session):
    """An empty invoice still runs validation; validation_result must not be None."""
    with patch("app.extraction_pipeline.extract_invoice_text", return_value=_BREAKTHRU_OCR):
        with patch("app.extraction_pipeline.extract_breakthru_invoice",
                   return_value=_make_bt_invoice_empty()):
            result = extract_and_match(_FAKE_PATH, session)
    assert isinstance(result.validation_result, ValidationResult)


def test_empty_invoice_validation_result_is_valid(session):
    """An empty invoice that passes validation must have is_valid=True."""
    with patch("app.extraction_pipeline.extract_invoice_text", return_value=_BREAKTHRU_OCR):
        with patch("app.extraction_pipeline.extract_breakthru_invoice",
                   return_value=_make_bt_invoice_empty()):
            result = extract_and_match(_FAKE_PATH, session)
    assert result.validation_result.is_valid is True
