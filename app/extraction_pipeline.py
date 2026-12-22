"""
Stage F: Extraction-to-matching pipeline.

Provides a single entry point, extract_and_match(), that connects the
existing invoice parser, supplier detection, Breakthru extractor, validator,
converter, and product matching engine into one coherent flow.

Flow
────
  1. extract_invoice_text(file_path)             — parse PDF / image to raw text
  2. detect_supplier(raw_text)                   — identify the distributor
  3. supplier check                              — unsupported suppliers exit early
  4. extract_breakthru_invoice(raw_text)         — AI-structured extraction
  5. validate_breakthru_invoice(raw_invoice)     — structural validation
  6. breakthru_to_universal(raw_invoice)         — convert to supplier-agnostic model
  7. validation gate                             — ERROR invoices exit early
  8. empty-invoice check                         — invoices with no line items exit early
  9. match_invoice(universal_invoice, session)   — product matching
 10. return ExtractionResult(PROCESSED)

Supplier support
────────────────
Only "breakthru" is currently supported.  "southern_glazers" and all other
suppliers return UNSUPPORTED_SUPPLIER; no extractor is created for them here.

Session contract
────────────────
The SQLAlchemy session is caller-owned.  extract_and_match() never commits,
flushes, adds, updates, or deletes any database record.  All database
operations are SELECT-only (delegated to match_invoice()).

Error handling
──────────────
FileNotFoundError from the parser propagates to the caller — it represents
a programming error, not a recoverable extraction failure.

All other parser and extractor exceptions are caught and returned as
ExtractionResult(status=EXTRACTION_FAILED).  Error messages are taken from
the original exception string.  API keys and credentials are never included
in exception messages by the extractor itself; this module does not inspect
or log environment values.

Immutability
────────────
Neither the BreakthruInvoice nor the UniversalInvoice is mutated.  Both are
preserved verbatim in ExtractionResult for debugging and comparison.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

from sqlalchemy.orm import Session

from app.models.invoice import UniversalInvoice
from app.models.validation import ValidationResult
from app.parser import extract_invoice_text
from app.pos.matching import MatchedInvoice, match_invoice
from app.supplier_detection import detect_supplier
from app.suppliers.breakthru.converter import breakthru_to_universal
from app.suppliers.breakthru.extractor import extract_breakthru_invoice
from app.suppliers.breakthru.models import BreakthruInvoice
from app.suppliers.breakthru.validator import validate_breakthru_invoice

# Supplier IDs for which an extractor is available.
# All other detect_supplier() results (including None) → UNSUPPORTED_SUPPLIER.
_SUPPORTED_SUPPLIERS: frozenset[str] = frozenset({"breakthru"})


class ExtractionStatus(str, Enum):
    """
    Top-level outcome of one extract_and_match() call.

    PROCESSED
        Extraction and matching completed successfully.  Individual product
        matches may still be REVIEW, AMBIGUOUS, CONFLICT, or NO_MATCH —
        inspect matched_invoice for per-line-item results.

    UNSUPPORTED_SUPPLIER
        The supplier was not recognised, or no extractor exists for it.
        raw_invoice and universal_invoice are None; matched_invoice is None.

    EXTRACTION_FAILED
        The parser or AI extractor raised an exception.  The error field
        contains a safe, human-readable description.

    EMPTY_INVOICE
        Extraction succeeded but the invoice contained no product line items.
        raw_invoice and universal_invoice are populated; matched_invoice is None.

    VALIDATION_FAILED
        Extraction succeeded but structural validation found ERROR-level issues.
        raw_invoice and universal_invoice are both populated for debugging.
        matched_invoice is None — matching was skipped.  Inspect
        validation_result for the specific ERROR issues.
    """

    PROCESSED            = "processed"
    UNSUPPORTED_SUPPLIER = "unsupported_supplier"
    EXTRACTION_FAILED    = "extraction_failed"
    EMPTY_INVOICE        = "empty_invoice"
    VALIDATION_FAILED    = "validation_failed"


@dataclass
class ExtractionResult:
    """
    Combined output of one extract_and_match() invocation.

    Fields
    ──────
    status              Top-level outcome (see ExtractionStatus).
    file_path           Path passed to extract_and_match(); always populated.
    supplier_id         Normalised supplier ID ("breakthru", "southern_glazers",
                        or None when unrecognised).  Populated when detection
                        succeeds, even for UNSUPPORTED_SUPPLIER.
    raw_text            OCR / PDF text extracted by the parser.  None when
                        text extraction failed before detection ran.
    raw_invoice         BreakthruInvoice as returned by the AI extractor.
                        None when status is UNSUPPORTED_SUPPLIER or
                        EXTRACTION_FAILED (at the extraction step).
    universal_invoice   UniversalInvoice produced by the converter.  None when
                        raw_invoice is None.
    matched_invoice     MatchedInvoice from match_invoice().  None when status
                        is not PROCESSED.
    error               Human-readable failure reason for EXTRACTION_FAILED.
                        None for all other statuses.
    validation_result   ValidationResult from the Breakthru validator.  None
                        when validation did not run (UNSUPPORTED_SUPPLIER,
                        EXTRACTION_FAILED before the validation step).  Present
                        for VALIDATION_FAILED, EMPTY_INVOICE, and PROCESSED.
                        is_valid is False only when status is VALIDATION_FAILED.
    """

    status: ExtractionStatus
    file_path: str
    supplier_id: Optional[str]
    raw_text: Optional[str]
    raw_invoice: Optional[BreakthruInvoice]
    universal_invoice: Optional[UniversalInvoice]
    matched_invoice: Optional[MatchedInvoice]
    error: Optional[str]
    validation_result: Optional[ValidationResult] = None


def extract_and_match(file_path: str, session: Session) -> ExtractionResult:
    """
    Run the full extraction-to-matching pipeline for one invoice file.

    Args:
        file_path:  Path to a PDF, JPG, JPEG, or PNG invoice file.
        session:    Open read-only SQLAlchemy session for catalog lookups.
                    Never committed or rolled back internally.

    Returns:
        ExtractionResult describing the outcome and preserving all
        intermediate artefacts for debugging.

    Raises:
        FileNotFoundError: if the invoice file does not exist.  This is
            not caught here — it signals a caller programming error rather
            than a recoverable extraction failure.
    """
    # ── Step 1: Text extraction ───────────────────────────────────────────────
    # FileNotFoundError propagates to the caller (not caught).
    # All other failures (unsupported format, unreadable image, etc.) are
    # surfaced as EXTRACTION_FAILED.
    try:
        raw_text = extract_invoice_text(file_path)
    except FileNotFoundError:
        raise
    except Exception as exc:
        return ExtractionResult(
            status=ExtractionStatus.EXTRACTION_FAILED,
            file_path=file_path,
            supplier_id=None,
            raw_text=None,
            raw_invoice=None,
            universal_invoice=None,
            matched_invoice=None,
            error=f"Text extraction failed: {exc}",
        )

    # ── Step 2: Supplier detection ────────────────────────────────────────────
    # detect_supplier() is a pure string function; it does not raise.
    supplier_id = detect_supplier(raw_text)

    # ── Step 3: Supplier support check ───────────────────────────────────────
    if supplier_id not in _SUPPORTED_SUPPLIERS:
        return ExtractionResult(
            status=ExtractionStatus.UNSUPPORTED_SUPPLIER,
            file_path=file_path,
            supplier_id=supplier_id,
            raw_text=raw_text,
            raw_invoice=None,
            universal_invoice=None,
            matched_invoice=None,
            error=None,
        )

    # ── Step 4: Supplier-specific extraction ──────────────────────────────────
    # Only "breakthru" reaches this point.
    try:
        raw_invoice = extract_breakthru_invoice(raw_text)
    except Exception as exc:
        return ExtractionResult(
            status=ExtractionStatus.EXTRACTION_FAILED,
            file_path=file_path,
            supplier_id=supplier_id,
            raw_text=raw_text,
            raw_invoice=None,
            universal_invoice=None,
            matched_invoice=None,
            error=f"Invoice extraction failed: {exc}",
        )

    # ── Step 5: Validate extracted invoice ───────────────────────────────────
    # validate_breakthru_invoice() is a pure in-memory function; it does not
    # raise under normal operation.  Unexpected programming exceptions are
    # intentionally not caught here — they surface to the caller just as they
    # would from the pure converter below.
    validation_result = validate_breakthru_invoice(raw_invoice)

    # ── Step 6: Convert to universal model ────────────────────────────────────
    # Always convert — pure function, never raises — so both artefacts are
    # present in the result even when validation fails.
    universal_invoice = breakthru_to_universal(raw_invoice)

    # ── Step 7: Validation gate ───────────────────────────────────────────────
    # ERROR-level issues mean the extracted data is structurally unreliable.
    # Return immediately without running product matching.
    if not validation_result.is_valid:
        return ExtractionResult(
            status=ExtractionStatus.VALIDATION_FAILED,
            file_path=file_path,
            supplier_id=supplier_id,
            raw_text=raw_text,
            raw_invoice=raw_invoice,
            universal_invoice=universal_invoice,
            matched_invoice=None,
            error=None,
            validation_result=validation_result,
        )

    # ── Step 8: Empty-invoice guard ───────────────────────────────────────────
    # Only reached when validation passed (no ERRORs).
    if not universal_invoice.line_items:
        return ExtractionResult(
            status=ExtractionStatus.EMPTY_INVOICE,
            file_path=file_path,
            supplier_id=supplier_id,
            raw_text=raw_text,
            raw_invoice=raw_invoice,
            universal_invoice=universal_invoice,
            matched_invoice=None,
            error=None,
            validation_result=validation_result,
        )

    # ── Step 9: Product matching ──────────────────────────────────────────────
    # match_invoice() is read-only.  Session lifecycle remains with the caller.
    # Only reached when validation passed and the invoice has line items.
    matched_invoice = match_invoice(universal_invoice, session)

    # ── Step 10: Return PROCESSED ─────────────────────────────────────────────
    return ExtractionResult(
        status=ExtractionStatus.PROCESSED,
        file_path=file_path,
        supplier_id=supplier_id,
        raw_text=raw_text,
        raw_invoice=raw_invoice,
        universal_invoice=universal_invoice,
        matched_invoice=matched_invoice,
        error=None,
        validation_result=validation_result,
    )
