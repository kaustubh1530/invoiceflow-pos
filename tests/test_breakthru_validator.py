"""
Unit tests for app/suppliers/breakthru/validator.py.

All tests use entirely synthetic data.  No OpenAI API calls, no network
requests, no database access, no private invoice data.

Each test class covers one validation rule or one property of ValidationResult.
Helper functions _item() and _invoice() keep individual tests concise.
"""

import pytest

from app.models.validation import ValidationIssue, ValidationResult, ValidationSeverity
from app.suppliers.breakthru.models import BreakthruInvoice, BreakthruLineItem
from app.suppliers.breakthru.validator import validate_breakthru_invoice
from tests.fixtures.breakthru_synthetic_invoice import make_synthetic_invoice


# ── Helpers ───────────────────────────────────────────────────────────────────


def _item(product_name: str = "VALID PRODUCT", **kwargs) -> BreakthruLineItem:
    """Create a BreakthruLineItem with sensible defaults for testing."""
    return BreakthruLineItem(product_name=product_name, **kwargs)


def _invoice(*items: BreakthruLineItem, **header_kwargs) -> BreakthruInvoice:
    """Create a BreakthruInvoice with the given line items and optional header fields."""
    return BreakthruInvoice(line_items=list(items), **header_kwargs)


def _issues_for(result: ValidationResult, field: str) -> list[ValidationIssue]:
    """Return all issues for a specific field."""
    return [i for i in result.issues if i.field == field]


def _errors_for(result: ValidationResult, field: str) -> list[ValidationIssue]:
    return [i for i in result.issues if i.field == field
            and i.severity == ValidationSeverity.ERROR]


def _warnings_for(result: ValidationResult, field: str) -> list[ValidationIssue]:
    return [i for i in result.issues if i.field == field
            and i.severity == ValidationSeverity.WARNING]


# ── Clean invoice ─────────────────────────────────────────────────────────────


class TestCleanInvoice:
    """The synthetic fixture contains no validation issues."""

    def test_no_issues_for_synthetic_fixture(self):
        result = validate_breakthru_invoice(make_synthetic_invoice())
        assert result.issues == []

    def test_is_valid_for_synthetic_fixture(self):
        result = validate_breakthru_invoice(make_synthetic_invoice())
        assert result.is_valid is True


# ── product_name errors ───────────────────────────────────────────────────────


class TestProductNameErrors:
    def test_empty_product_name_is_error(self):
        result = validate_breakthru_invoice(_invoice(_item(product_name="")))
        errors = _errors_for(result, "product_name")
        assert len(errors) == 1
        assert errors[0].row_index == 0

    def test_whitespace_only_product_name_is_error(self):
        result = validate_breakthru_invoice(_invoice(_item(product_name="   ")))
        errors = _errors_for(result, "product_name")
        assert len(errors) == 1
        assert errors[0].row_index == 0

    def test_valid_product_name_produces_no_name_error(self):
        result = validate_breakthru_invoice(_invoice(_item(product_name="VALID PRODUCT")))
        assert _issues_for(result, "product_name") == []

    def test_error_reports_correct_row_index(self):
        """An empty name on row 2 (index 2) must report row_index=2."""
        items = [_item(), _item(), _item(product_name="")]
        result = validate_breakthru_invoice(_invoice(*items))
        errors = _errors_for(result, "product_name")
        assert len(errors) == 1
        assert errors[0].row_index == 2


# ── Monetary field errors ─────────────────────────────────────────────────────


class TestMonetaryErrors:
    @pytest.mark.parametrize("bad_value", [
        "abc",        # non-numeric
        "12.50.00",   # malformed decimal
        "1 2.50",     # space in number
        "#REF!",      # spreadsheet error
        "",           # empty string (non-None but non-numeric)
    ])
    def test_non_numeric_unit_price_is_error(self, bad_value):
        result = validate_breakthru_invoice(_invoice(_item(unit_price=bad_value)))
        errors = _errors_for(result, "unit_price")
        assert len(errors) == 1

    def test_non_numeric_net_sales_is_error(self):
        result = validate_breakthru_invoice(_invoice(_item(net_sales="abc")))
        errors = _errors_for(result, "net_sales")
        assert len(errors) == 1

    def test_monetary_error_carries_row_index(self):
        result = validate_breakthru_invoice(_invoice(_item(unit_price="abc")))
        errors = _errors_for(result, "unit_price")
        assert errors[0].row_index == 0

    def test_all_five_monetary_fields_validated(self):
        """Each monetary field produces its own ERROR when invalid."""
        item = _item(
            unit_price="x",
            unit_discount="y",
            net_unit_price="z",
            net_bottle_price="w",
            net_sales="v",
        )
        result = validate_breakthru_invoice(_invoice(item))
        for field in ("unit_price", "unit_discount", "net_unit_price",
                      "net_bottle_price", "net_sales"):
            assert len(_errors_for(result, field)) == 1, (
                f"Expected one ERROR for {field}"
            )


# ── Non-finite monetary values ────────────────────────────────────────────────


class TestNonFiniteMonetary:
    @pytest.mark.parametrize("nan_value", [
        "NaN", "nan", "sNaN", "Infinity", "Inf", "-Infinity",
    ])
    def test_non_finite_unit_price_is_error(self, nan_value):
        result = validate_breakthru_invoice(_invoice(_item(unit_price=nan_value)))
        errors = _errors_for(result, "unit_price")
        assert len(errors) == 1

    def test_non_finite_invoice_total_is_error(self):
        inv = _invoice(invoice_total="NaN")
        result = validate_breakthru_invoice(inv)
        errors = _errors_for(result, "invoice_total")
        assert len(errors) == 1

    def test_infinity_invoice_total_is_error(self):
        inv = _invoice(invoice_total="Infinity")
        result = validate_breakthru_invoice(inv)
        errors = _errors_for(result, "invoice_total")
        assert len(errors) == 1


# ── Negative monetary values → WARNING not ERROR ──────────────────────────────


class TestNegativeMonetaryWarnings:
    def test_negative_unit_price_is_warning(self):
        result = validate_breakthru_invoice(_invoice(_item(unit_price="-5.00")))
        assert _errors_for(result, "unit_price") == []
        assert len(_warnings_for(result, "unit_price")) == 1

    def test_accounting_notation_negative_is_warning(self):
        """(12.50) is accounting notation for −12.50 → WARNING, not ERROR."""
        result = validate_breakthru_invoice(_invoice(_item(unit_price="(12.50)")))
        assert _errors_for(result, "unit_price") == []
        assert len(_warnings_for(result, "unit_price")) == 1

    def test_negative_invoice_total_is_warning(self):
        inv = _invoice(invoice_total="-100.00")
        result = validate_breakthru_invoice(inv)
        assert _errors_for(result, "invoice_total") == []
        assert len(_warnings_for(result, "invoice_total")) == 1

    def test_negative_net_sales_is_warning(self):
        result = validate_breakthru_invoice(_invoice(_item(net_sales="-24.00")))
        assert _errors_for(result, "net_sales") == []
        assert len(_warnings_for(result, "net_sales")) == 1


# ── Currency formatting → no issues ──────────────────────────────────────────


class TestCurrencyFormatting:
    """
    Common US currency formats must be accepted as valid (no issues produced).
    """

    def test_dollar_sign_with_thousands_comma(self):
        result = validate_breakthru_invoice(_invoice(_item(unit_price="$1,234.56")))
        assert _issues_for(result, "unit_price") == []

    def test_thousands_comma_without_dollar_sign(self):
        result = validate_breakthru_invoice(_invoice(_item(unit_price="1,234.56")))
        assert _issues_for(result, "unit_price") == []

    def test_plain_decimal_string(self):
        result = validate_breakthru_invoice(_invoice(_item(unit_price="120.00")))
        assert _issues_for(result, "unit_price") == []

    def test_dollar_sign_without_comma(self):
        result = validate_breakthru_invoice(_invoice(_item(unit_price="$120.00")))
        assert _issues_for(result, "unit_price") == []

    def test_integer_string(self):
        result = validate_breakthru_invoice(_invoice(_item(unit_price="120")))
        assert _issues_for(result, "unit_price") == []

    def test_large_amount_with_commas(self):
        result = validate_breakthru_invoice(_invoice(_item(net_sales="12,345.67")))
        assert _issues_for(result, "net_sales") == []


# ── Comma grouping validation ─────────────────────────────────────────────────


class TestValidCommaGrouping:
    """
    Correctly grouped thousands separators must be accepted without issues.
    """

    @pytest.mark.parametrize("value", [
        "1,234.56",           # 1 + 3 digits, decimal
        "$1,234.56",          # leading dollar sign
        "12,345,678.90",      # two comma groups
        "1,234",              # no decimal part
        "123,456",            # 3 + 3 digits, no decimal
        "($1,234.56)",        # parenthesized with dollar sign — negative WARNING, not ERROR
        "-1,234.56",          # explicit minus sign — negative WARNING, not ERROR
    ])
    def test_valid_comma_grouping_produces_no_error(self, value):
        result = validate_breakthru_invoice(_invoice(_item(unit_price=value)))
        assert _errors_for(result, "unit_price") == [], (
            f"{value!r} should be accepted (valid comma grouping)"
        )

    @pytest.mark.parametrize("value", [
        "1234.56",            # ungrouped plain decimal
        "12345678.90",        # ungrouped large number
    ])
    def test_ungrouped_values_still_accepted(self, value):
        result = validate_breakthru_invoice(_invoice(_item(unit_price=value)))
        assert _issues_for(result, "unit_price") == []


class TestInvalidCommaGrouping:
    """
    Malformed comma grouping must produce an ERROR, not silently parse.
    """

    @pytest.mark.parametrize("bad_value", [
        "12,34.56",           # 2-digit group before decimal
        "1,23,456.00",        # 2-digit first comma group
        "1234,567.89",        # 4-digit group before comma
        "1,2345",             # 4-digit group, no decimal
    ])
    def test_malformed_comma_grouping_is_error(self, bad_value):
        result = validate_breakthru_invoice(_invoice(_item(unit_price=bad_value)))
        errors = _errors_for(result, "unit_price")
        assert len(errors) == 1, (
            f"{bad_value!r} should produce exactly one ERROR (malformed comma grouping)"
        )

    def test_malformed_grouping_invalidates_result(self):
        """is_valid must be False when a monetary field has malformed grouping."""
        result = validate_breakthru_invoice(_invoice(_item(unit_price="12,34.56")))
        assert result.is_valid is False


# ── invoice_total header validation ──────────────────────────────────────────


class TestInvoiceTotalValidation:
    def test_non_numeric_invoice_total_is_error(self):
        inv = _invoice(invoice_total="abc")
        result = validate_breakthru_invoice(inv)
        errors = _errors_for(result, "invoice_total")
        assert len(errors) == 1

    def test_valid_invoice_total_produces_no_issue(self):
        inv = _invoice(invoice_total="624.00")
        result = validate_breakthru_invoice(inv)
        assert _issues_for(result, "invoice_total") == []

    def test_null_invoice_total_produces_no_issue(self):
        inv = _invoice()
        result = validate_breakthru_invoice(inv)
        assert _issues_for(result, "invoice_total") == []

    def test_invoice_total_error_has_no_row_index(self):
        """invoice_total is a header field; row_index must be None."""
        inv = _invoice(invoice_total="abc")
        result = validate_breakthru_invoice(inv)
        errors = _errors_for(result, "invoice_total")
        assert errors[0].row_index is None


# ── bottles_per_case errors ───────────────────────────────────────────────────


class TestBPCErrors:
    def test_bpc_zero_is_error(self):
        result = validate_breakthru_invoice(_invoice(_item(bottles_per_case=0)))
        errors = _errors_for(result, "bottles_per_case")
        assert len(errors) == 1
        assert errors[0].row_index == 0

    def test_bpc_negative_is_error(self):
        result = validate_breakthru_invoice(_invoice(_item(bottles_per_case=-6)))
        errors = _errors_for(result, "bottles_per_case")
        assert len(errors) == 1

    def test_bpc_one_is_valid(self):
        result = validate_breakthru_invoice(_invoice(_item(bottles_per_case=1)))
        assert _issues_for(result, "bottles_per_case") == []

    def test_bpc_twelve_is_valid(self):
        result = validate_breakthru_invoice(_invoice(_item(bottles_per_case=12)))
        assert _issues_for(result, "bottles_per_case") == []

    def test_bpc_none_produces_no_issue(self):
        result = validate_breakthru_invoice(_invoice(_item()))
        assert _issues_for(result, "bottles_per_case") == []


# ── bottle_quantity warnings ──────────────────────────────────────────────────


class TestBottleQuantityWarnings:
    def test_negative_bottle_quantity_is_warning(self):
        result = validate_breakthru_invoice(_invoice(_item(bottle_quantity=-1)))
        assert _errors_for(result, "bottle_quantity") == []
        assert len(_warnings_for(result, "bottle_quantity")) == 1

    def test_zero_bottle_quantity_produces_no_issue(self):
        result = validate_breakthru_invoice(_invoice(_item(bottle_quantity=0)))
        assert _issues_for(result, "bottle_quantity") == []

    def test_positive_bottle_quantity_produces_no_issue(self):
        result = validate_breakthru_invoice(_invoice(_item(bottle_quantity=24)))
        assert _issues_for(result, "bottle_quantity") == []

    def test_negative_bottle_quantity_warning_carries_row_index(self):
        result = validate_breakthru_invoice(_invoice(_item(bottle_quantity=-12)))
        warnings = _warnings_for(result, "bottle_quantity")
        assert warnings[0].row_index == 0


# ── UPC / barcode warnings ────────────────────────────────────────────────────


class TestUPCWarnings:
    def test_upc_with_space_is_warning(self):
        result = validate_breakthru_invoice(_invoice(_item(upc_or_barcode="12 345")))
        assert len(_warnings_for(result, "upc_or_barcode")) == 1

    def test_upc_with_alpha_is_warning(self):
        result = validate_breakthru_invoice(_invoice(_item(upc_or_barcode="ABC123456789")))
        assert len(_warnings_for(result, "upc_or_barcode")) == 1

    def test_upc_with_hyphen_is_warning(self):
        result = validate_breakthru_invoice(_invoice(_item(upc_or_barcode="0-12345-67890")))
        assert len(_warnings_for(result, "upc_or_barcode")) == 1

    def test_upc_too_short_is_warning(self):
        result = validate_breakthru_invoice(_invoice(_item(upc_or_barcode="1234567")))
        assert len(_warnings_for(result, "upc_or_barcode")) == 1

    def test_upc_too_long_is_warning(self):
        result = validate_breakthru_invoice(_invoice(_item(upc_or_barcode="123456789012345")))
        assert len(_warnings_for(result, "upc_or_barcode")) == 1

    def test_valid_12_digit_upc_no_warning(self):
        result = validate_breakthru_invoice(_invoice(_item(upc_or_barcode="012000000001")))
        assert _issues_for(result, "upc_or_barcode") == []

    def test_valid_8_digit_upc_no_warning(self):
        result = validate_breakthru_invoice(_invoice(_item(upc_or_barcode="12345678")))
        assert _issues_for(result, "upc_or_barcode") == []

    def test_valid_14_digit_upc_no_warning(self):
        result = validate_breakthru_invoice(_invoice(_item(upc_or_barcode="12345678901234")))
        assert _issues_for(result, "upc_or_barcode") == []

    def test_non_digit_upc_does_not_also_produce_length_warning(self):
        """A non-digit UPC triggers exactly one warning (not two)."""
        result = validate_breakthru_invoice(_invoice(_item(upc_or_barcode="12 345")))
        upc_issues = _issues_for(result, "upc_or_barcode")
        assert len(upc_issues) == 1

    def test_upc_none_produces_no_issue(self):
        result = validate_breakthru_invoice(_invoice(_item(upc_or_barcode=None)))
        assert _issues_for(result, "upc_or_barcode") == []

    def test_upc_warning_carries_row_index(self):
        result = validate_breakthru_invoice(_invoice(_item(upc_or_barcode="bad")))
        warnings = _warnings_for(result, "upc_or_barcode")
        assert warnings[0].row_index == 0

    # ASCII-digit strictness tests ─────────────────────────────────────────────

    def test_all_ascii_digits_accepted(self):
        """12-digit all-ASCII UPC must produce no issue."""
        result = validate_breakthru_invoice(_invoice(_item(upc_or_barcode="012345678901")))
        assert _issues_for(result, "upc_or_barcode") == []

    def test_seven_digit_ascii_upc_gets_length_warning(self):
        result = validate_breakthru_invoice(_invoice(_item(upc_or_barcode="1234567")))
        warnings = _warnings_for(result, "upc_or_barcode")
        assert len(warnings) == 1

    def test_fifteen_digit_ascii_upc_gets_length_warning(self):
        result = validate_breakthru_invoice(_invoice(_item(upc_or_barcode="123456789012345")))
        warnings = _warnings_for(result, "upc_or_barcode")
        assert len(warnings) == 1

    def test_latin_alpha_in_upc_gets_non_digit_warning(self):
        result = validate_breakthru_invoice(_invoice(_item(upc_or_barcode="12345A789012")))
        warnings = _warnings_for(result, "upc_or_barcode")
        assert len(warnings) == 1

    def test_unicode_superscript_digit_in_upc_gets_non_digit_warning(self):
        """² passes str.isdigit() but must be rejected as a non-ASCII digit."""
        result = validate_breakthru_invoice(_invoice(_item(upc_or_barcode="12345\u00b2789012")))
        warnings = _warnings_for(result, "upc_or_barcode")
        assert len(warnings) == 1


# ── Duplicate item_number warnings ───────────────────────────────────────────


class TestDuplicateItemNumbers:
    def test_duplicate_item_numbers_produce_one_warning(self):
        items = [_item(item_number="1000001"), _item(item_number="1000001")]
        result = validate_breakthru_invoice(_invoice(*items))
        dup_issues = _issues_for(result, "item_number")
        assert len(dup_issues) == 1
        assert dup_issues[0].severity == ValidationSeverity.WARNING

    def test_triple_duplicate_produces_one_warning_not_three(self):
        """One WARNING per duplicate item_number, not one per occurrence."""
        items = [_item(item_number="1000001")] * 3
        result = validate_breakthru_invoice(_invoice(*items))
        dup_issues = _issues_for(result, "item_number")
        assert len(dup_issues) == 1

    def test_two_distinct_duplicates_produce_two_warnings(self):
        items = [
            _item(item_number="1000001"),
            _item(item_number="1000002"),
            _item(item_number="1000001"),  # duplicate of first
            _item(item_number="1000002"),  # duplicate of second
        ]
        result = validate_breakthru_invoice(_invoice(*items))
        dup_issues = _issues_for(result, "item_number")
        assert len(dup_issues) == 2

    def test_null_item_numbers_not_flagged(self):
        items = [_item(item_number=None), _item(item_number=None)]
        result = validate_breakthru_invoice(_invoice(*items))
        assert _issues_for(result, "item_number") == []

    def test_distinct_item_numbers_no_warning(self):
        items = [_item(item_number="1000001"), _item(item_number="1000002")]
        result = validate_breakthru_invoice(_invoice(*items))
        assert _issues_for(result, "item_number") == []

    def test_duplicate_warning_has_no_row_index(self):
        """Duplicate issue spans multiple rows; row_index must be None."""
        items = [_item(item_number="1000001"), _item(item_number="1000001")]
        result = validate_breakthru_invoice(_invoice(*items))
        dup_issues = _issues_for(result, "item_number")
        assert dup_issues[0].row_index is None


# ── vendor_name warnings ──────────────────────────────────────────────────────


class TestVendorNameWarning:
    def test_unrecognized_vendor_name_is_warning(self):
        inv = _invoice(vendor_name="Unknown Beverages Inc")
        result = validate_breakthru_invoice(inv)
        warnings = _warnings_for(result, "vendor_name")
        assert len(warnings) == 1

    def test_recognized_vendor_name_no_warning(self):
        inv = _invoice(vendor_name="Breakthru Beverage")
        result = validate_breakthru_invoice(inv)
        assert _issues_for(result, "vendor_name") == []

    def test_breakthru_keyword_in_name_no_warning(self):
        """Any name containing a recognized keyword should not warn."""
        inv = _invoice(vendor_name="Breakthru Beverage Illinois")
        result = validate_breakthru_invoice(inv)
        assert _issues_for(result, "vendor_name") == []

    def test_vendor_name_warning_has_no_row_index(self):
        """vendor_name is a header field; row_index must be None."""
        inv = _invoice(vendor_name="Unknown Beverages Inc")
        result = validate_breakthru_invoice(inv)
        warnings = _warnings_for(result, "vendor_name")
        assert warnings[0].row_index is None


# ── Null optional fields → no issues ─────────────────────────────────────────


class TestNullOptionalFieldsProduceNoIssues:
    """Missing optional fields must never be flagged."""

    def test_null_unit_price_produces_no_issue(self):
        result = validate_breakthru_invoice(_invoice(_item(unit_price=None)))
        assert _issues_for(result, "unit_price") == []

    def test_null_upc_produces_no_issue(self):
        result = validate_breakthru_invoice(_invoice(_item(upc_or_barcode=None)))
        assert _issues_for(result, "upc_or_barcode") == []

    def test_null_bottles_per_case_produces_no_issue(self):
        result = validate_breakthru_invoice(_invoice(_item(bottles_per_case=None)))
        assert _issues_for(result, "bottles_per_case") == []

    def test_null_bottle_quantity_produces_no_issue(self):
        result = validate_breakthru_invoice(_invoice(_item(bottle_quantity=None)))
        assert _issues_for(result, "bottle_quantity") == []

    def test_null_invoice_total_produces_no_issue(self):
        inv = _invoice()   # invoice_total defaults to None
        result = validate_breakthru_invoice(inv)
        assert _issues_for(result, "invoice_total") == []

    def test_empty_invoice_no_line_item_issues(self):
        result = validate_breakthru_invoice(_invoice())
        line_item_issues = [i for i in result.issues if i.row_index is not None]
        assert line_item_issues == []


# ── ValidationResult.is_valid property ───────────────────────────────────────


class TestIsValid:
    def test_is_valid_true_with_no_issues(self):
        result = ValidationResult()
        assert result.is_valid is True

    def test_is_valid_false_with_one_error(self):
        result = ValidationResult(issues=[
            ValidationIssue(
                field="product_name",
                severity=ValidationSeverity.ERROR,
                message="empty",
            )
        ])
        assert result.is_valid is False

    def test_is_valid_true_with_warnings_only(self):
        result = ValidationResult(issues=[
            ValidationIssue(
                field="unit_price",
                severity=ValidationSeverity.WARNING,
                message="negative",
            ),
            ValidationIssue(
                field="upc_or_barcode",
                severity=ValidationSeverity.WARNING,
                message="too short",
            ),
        ])
        assert result.is_valid is True

    def test_is_valid_false_when_error_among_warnings(self):
        result = ValidationResult(issues=[
            ValidationIssue(
                field="unit_price",
                severity=ValidationSeverity.WARNING,
                message="negative",
            ),
            ValidationIssue(
                field="product_name",
                severity=ValidationSeverity.ERROR,
                message="empty",
            ),
        ])
        assert result.is_valid is False


# ── Multiple simultaneous issues ──────────────────────────────────────────────


class TestMultipleSimultaneousIssues:
    def test_multiple_errors_all_captured(self):
        items = [
            _item(product_name="", unit_price="abc"),    # 2 errors on row 0
            _item(bottles_per_case=0),                   # 1 error on row 1
        ]
        result = validate_breakthru_invoice(_invoice(*items))
        errors = [i for i in result.issues if i.severity == ValidationSeverity.ERROR]
        assert len(errors) >= 3

    def test_errors_and_warnings_coexist(self):
        """An ERROR and a WARNING in the same invoice are both captured."""
        inv = _invoice(_item(product_name="", bottle_quantity=-1))
        result = validate_breakthru_invoice(inv)
        errors   = [i for i in result.issues if i.severity == ValidationSeverity.ERROR]
        warnings = [i for i in result.issues if i.severity == ValidationSeverity.WARNING]
        assert len(errors) >= 1
        assert len(warnings) >= 1
        assert result.is_valid is False

    def test_errors_across_multiple_rows(self):
        """
        Empty product_name on row 0 and row 2 must each produce an ERROR
        with the correct row_index.
        """
        items = [
            _item(product_name=""),
            _item(),
            _item(product_name=""),
        ]
        result = validate_breakthru_invoice(_invoice(*items))
        errors = _errors_for(result, "product_name")
        assert len(errors) == 2
        row_indices = {e.row_index for e in errors}
        assert row_indices == {0, 2}


# ── Immutability ──────────────────────────────────────────────────────────────


class TestImmutability:
    def test_invoice_header_not_mutated(self):
        inv = make_synthetic_invoice()
        vendor_before = inv.vendor_name
        total_before  = inv.invoice_total
        validate_breakthru_invoice(inv)
        assert inv.vendor_name   == vendor_before
        assert inv.invoice_total == total_before

    def test_line_items_not_mutated(self):
        inv = make_synthetic_invoice()
        name_before  = inv.line_items[0].product_name
        price_before = inv.line_items[0].unit_price
        count_before = len(inv.line_items)
        validate_breakthru_invoice(inv)
        assert inv.line_items[0].product_name == name_before
        assert inv.line_items[0].unit_price   == price_before
        assert len(inv.line_items)            == count_before
