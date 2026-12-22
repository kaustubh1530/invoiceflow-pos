"""
Supplier-agnostic validation models for extraction quality checks.

These models are intentionally supplier-agnostic: they describe the outcome
of validating any extracted invoice, regardless of distributor.  Supplier-
specific validators (e.g. app/suppliers/breakthru/validator.py) produce
ValidationResult instances using these shared types.

Design rules
────────────
- ValidationResult.is_valid is False only when at least one ERROR-level issue
  exists.  Warnings alone do not invalidate an extraction.
- No field defaults to a sentinel value.  An empty issues list means the
  invoice passed all checks, not that validation was skipped.
- ValidationResult is not Pydantic: it is a plain dataclass so callers can
  construct instances directly in tests without any parsing overhead.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class ValidationSeverity(str, Enum):
    """
    Severity level for a single ValidationIssue.

    ERROR
        The extracted value is structurally invalid or missing in a way that
        makes the data unreliable (e.g. a non-numeric monetary string, an
        empty product name).  At least one ERROR makes ValidationResult.is_valid
        False.

    WARNING
        The value is technically parseable but suspicious or potentially
        incorrect (e.g. a negative price that may indicate a credit row, a
        UPC with an unusual length).  Warnings alone do not make is_valid
        False — the calling layer decides whether to block or surface them.
    """

    ERROR   = "error"
    WARNING = "warning"


@dataclass
class ValidationIssue:
    """
    One identified problem in an extracted invoice or line item.

    Fields
    ──────
    field       Name of the field that triggered the issue (e.g.
                "product_name", "unit_price", "upc_or_barcode").
                Use the field name as it appears in the extracted model, not
                the downstream universal model name.
    severity    ERROR or WARNING (see ValidationSeverity).
    message     Human-readable explanation of the issue.  Should be
                self-contained: include the offending value where useful.
    row_index   Zero-based index of the line item, or None for header-level
                issues (e.g. invoice_total, vendor_name) or cross-row issues
                (e.g. duplicate item numbers).
    """

    field:     str
    severity:  ValidationSeverity
    message:   str
    row_index: Optional[int] = None


@dataclass
class ValidationResult:
    """
    Aggregate outcome of validating one extracted invoice.

    Fields
    ──────
    issues      All ValidationIssue objects found, in discovery order.
                Empty when the invoice passes all checks.

    Properties
    ──────────
    is_valid    True when no ERROR-level issues exist.  Warnings alone do not
                affect is_valid.  An empty issues list → is_valid = True.
    """

    issues: list[ValidationIssue] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        """True when no ERROR-level issues are present."""
        return not any(
            issue.severity == ValidationSeverity.ERROR for issue in self.issues
        )
