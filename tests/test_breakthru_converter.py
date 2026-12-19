"""
Unit tests for app/suppliers/breakthru/converter.py.

All tests are pure: no database, no network, no filesystem I/O.
Synthetic BreakthruInvoice and BreakthruLineItem objects are built
directly in each test; no real invoice data is used.

Coverage
────────
Invoice header
  - vendor_name → supplier_name (vendor_name is always str in BreakthruInvoice)
  - invoice_number, invoice_date pass through unchanged
  - invoice_total → grand_total
  - Absent header fields (due_date, delivery_date, subtotal, discount, tax,
    currency) are all None in the output

Line item field mapping
  - item_number → supplier_item_number
  - net_sales → line_total
  - upc_or_barcode, product_name, item_size, bottles_per_case,
    bottle_quantity, unit_price, unit_discount, net_unit_price,
    net_bottle_price pass through unchanged
  - supplier_sku is always None
  - matched_pos_sku and matched_pos_product_id are always None

case_quantity conversion (_parse_case_quantity)
  - None → None
  - blank / whitespace-only string → None
  - "2"   → 2    (plain integer)
  - "2.0" → 2    (exact integer expressed as decimal)
  - "2.5" → None (fractional part non-zero — not truncated)
  - "2 CS" → None (non-numeric)
  - "0"   → 0    (zero is a valid non-negative integer)
  - "-1"  → None (negative)
  - "-0"  → 0    (negative zero — Decimal("-0") >= 0 and integral)
  - Large integer string → correct int

Immutability
  - Original BreakthruInvoice fields unchanged after conversion
  - Original BreakthruLineItem fields unchanged after conversion

Output type
  - Returns UniversalInvoice, not BreakthruInvoice

Edge cases
  - Empty line_items list
  - Multiple line items — all converted, correct count, correct order
  - None vendor_name passes through as None
  - None invoice_number passes through as None
"""

from app.models.invoice import UniversalInvoice
from app.models.line_item import UniversalLineItem
from app.suppliers.breakthru.converter import _parse_case_quantity, breakthru_to_universal
from app.suppliers.breakthru.models import BreakthruInvoice, BreakthruLineItem


# ── Helpers ───────────────────────────────────────────────────────────────────


def _item(product_name: str = "TEST PRODUCT", **kwargs) -> BreakthruLineItem:
    """Build a BreakthruLineItem; product_name defaults to 'TEST PRODUCT'."""
    return BreakthruLineItem(product_name=product_name, **kwargs)


def _invoice(**kwargs) -> BreakthruInvoice:
    """Build a BreakthruInvoice; all fields optional."""
    return BreakthruInvoice(**kwargs)


def _full_item() -> BreakthruLineItem:
    """A BreakthruLineItem with every optional field populated."""
    return BreakthruLineItem(
        item_number="BV-9876",
        upc_or_barcode="012345678905",
        product_name="GREY GOOSE VODKA",
        item_size="750 ML",
        bottles_per_case=12,
        case_quantity="6",
        bottle_quantity=72,
        unit_price="120.00",
        unit_discount="5.00",
        net_unit_price="115.00",
        net_bottle_price="9.58",
        net_sales="690.00",
    )


def _full_invoice() -> BreakthruInvoice:
    """A BreakthruInvoice with every field populated."""
    return BreakthruInvoice(
        vendor_name="Breakthru Beverage Illinois",
        invoice_number="INV-20261201",
        invoice_date="12/01/2026",
        line_items=[_full_item()],
        invoice_total="690.00",
    )


# ── _parse_case_quantity ──────────────────────────────────────────────────────


class TestParseCaseQuantity:
    """Isolated tests for the internal conversion helper."""

    def test_none_returns_none(self):
        assert _parse_case_quantity(None) is None

    def test_empty_string_returns_none(self):
        assert _parse_case_quantity("") is None

    def test_whitespace_only_returns_none(self):
        assert _parse_case_quantity("   ") is None

    def test_plain_integer_string(self):
        assert _parse_case_quantity("2") == 2

    def test_decimal_zero_fraction(self):
        """'2.0' represents exactly 2 — must convert to 2, not reject."""
        assert _parse_case_quantity("2.0") == 2

    def test_non_zero_fraction_returns_none(self):
        """'2.5' has a fractional part — must not truncate to 2."""
        assert _parse_case_quantity("2.5") is None

    def test_non_numeric_string_returns_none(self):
        assert _parse_case_quantity("2 CS") is None

    def test_text_only_returns_none(self):
        assert _parse_case_quantity("two") is None

    def test_zero_returns_zero(self):
        assert _parse_case_quantity("0") == 0

    def test_zero_decimal_returns_zero(self):
        assert _parse_case_quantity("0.0") == 0

    def test_negative_returns_none(self):
        assert _parse_case_quantity("-1") is None

    def test_negative_decimal_returns_none(self):
        assert _parse_case_quantity("-2.0") is None

    def test_large_integer_string(self):
        assert _parse_case_quantity("144") == 144

    def test_leading_whitespace_stripped(self):
        """Surrounding whitespace is stripped before parsing."""
        assert _parse_case_quantity("  6  ") == 6

    def test_integer_with_leading_zero(self):
        """'06' is a valid decimal integer string — must convert to 6."""
        assert _parse_case_quantity("06") == 6

    def test_one_decimal_place_exact(self):
        assert _parse_case_quantity("12.0") == 12

    def test_mixed_alphanumeric_returns_none(self):
        assert _parse_case_quantity("2cases") is None

    def test_fractional_close_to_integer_not_rounded(self):
        """'1.9' must not be rounded to 2."""
        assert _parse_case_quantity("1.9") is None

    # Non-finite values — Decimal parses these without raising, but they
    # are not valid quantities.  All must return None.

    def test_nan_returns_none(self):
        """'NaN' is a valid Decimal string but not a valid quantity."""
        assert _parse_case_quantity("NaN") is None

    def test_nan_lowercase_returns_none(self):
        assert _parse_case_quantity("nan") is None

    def test_snan_returns_none(self):
        """Signaling NaN is also non-finite and must return None."""
        assert _parse_case_quantity("sNaN") is None

    def test_infinity_returns_none(self):
        """'Infinity' parses as Decimal but must return None, not raise OverflowError."""
        assert _parse_case_quantity("Infinity") is None

    def test_inf_returns_none(self):
        assert _parse_case_quantity("inf") is None

    def test_negative_infinity_returns_none(self):
        assert _parse_case_quantity("-Infinity") is None

    def test_negative_zero_returns_zero(self):
        """'-0' is a valid non-negative Decimal integer; must convert to 0."""
        assert _parse_case_quantity("-0") == 0


# ── Invoice header mapping ────────────────────────────────────────────────────


class TestInvoiceHeader:

    def test_vendor_name_maps_to_supplier_name(self):
        invoice = _invoice(vendor_name="Breakthru Beverage Illinois")
        result = breakthru_to_universal(invoice)
        assert result.supplier_name == "Breakthru Beverage Illinois"

    def test_invoice_number_preserved(self):
        invoice = _invoice(invoice_number="INV-001")
        result = breakthru_to_universal(invoice)
        assert result.invoice_number == "INV-001"

    def test_none_invoice_number_preserved(self):
        invoice = _invoice(invoice_number=None)
        result = breakthru_to_universal(invoice)
        assert result.invoice_number is None

    def test_invoice_date_preserved(self):
        invoice = _invoice(invoice_date="12/01/2026")
        result = breakthru_to_universal(invoice)
        assert result.invoice_date == "12/01/2026"

    def test_invoice_total_maps_to_grand_total(self):
        invoice = _invoice(invoice_total="1234.56")
        result = breakthru_to_universal(invoice)
        assert result.grand_total == "1234.56"

    def test_none_invoice_total_maps_to_none_grand_total(self):
        invoice = _invoice(invoice_total=None)
        result = breakthru_to_universal(invoice)
        assert result.grand_total is None

    def test_due_date_is_none(self):
        result = breakthru_to_universal(_full_invoice())
        assert result.due_date is None

    def test_delivery_date_is_none(self):
        result = breakthru_to_universal(_full_invoice())
        assert result.delivery_date is None

    def test_subtotal_is_none(self):
        result = breakthru_to_universal(_full_invoice())
        assert result.subtotal is None

    def test_discount_is_none(self):
        result = breakthru_to_universal(_full_invoice())
        assert result.discount is None

    def test_tax_is_none(self):
        result = breakthru_to_universal(_full_invoice())
        assert result.tax is None

    def test_currency_is_none(self):
        result = breakthru_to_universal(_full_invoice())
        assert result.currency is None


# ── Line item field mapping ───────────────────────────────────────────────────


class TestLineItemFieldMapping:

    def _convert_single(self, **item_kwargs) -> UniversalLineItem:
        """Helper: convert a one-item invoice and return the single line item."""
        invoice = _invoice(line_items=[_item(**item_kwargs)])
        result = breakthru_to_universal(invoice)
        return result.line_items[0]

    def test_item_number_maps_to_supplier_item_number(self):
        u = self._convert_single(item_number="BV-9876")
        assert u.supplier_item_number == "BV-9876"

    def test_none_item_number_maps_to_none_supplier_item_number(self):
        u = self._convert_single(item_number=None)
        assert u.supplier_item_number is None

    def test_supplier_sku_is_always_none(self):
        u = self._convert_single(item_number="BV-9876")
        assert u.supplier_sku is None

    def test_upc_or_barcode_preserved(self):
        u = self._convert_single(upc_or_barcode="012345678905")
        assert u.upc_or_barcode == "012345678905"

    def test_none_upc_preserved(self):
        u = self._convert_single(upc_or_barcode=None)
        assert u.upc_or_barcode is None

    def test_product_name_preserved(self):
        invoice = _invoice(line_items=[_item(product_name="GREY GOOSE VODKA")])
        result = breakthru_to_universal(invoice)
        assert result.line_items[0].product_name == "GREY GOOSE VODKA"

    def test_item_size_preserved(self):
        u = self._convert_single(item_size="750 ML")
        assert u.item_size == "750 ML"

    def test_none_item_size_preserved(self):
        u = self._convert_single(item_size=None)
        assert u.item_size is None

    def test_bottles_per_case_preserved(self):
        u = self._convert_single(bottles_per_case=12)
        assert u.bottles_per_case == 12

    def test_bottle_quantity_preserved(self):
        u = self._convert_single(bottle_quantity=72)
        assert u.bottle_quantity == 72

    def test_unit_price_preserved(self):
        u = self._convert_single(unit_price="120.00")
        assert u.unit_price == "120.00"

    def test_unit_discount_preserved(self):
        u = self._convert_single(unit_discount="5.00")
        assert u.unit_discount == "5.00"

    def test_net_unit_price_preserved(self):
        u = self._convert_single(net_unit_price="115.00")
        assert u.net_unit_price == "115.00"

    def test_net_bottle_price_preserved(self):
        u = self._convert_single(net_bottle_price="9.58")
        assert u.net_bottle_price == "9.58"

    def test_net_sales_maps_to_line_total(self):
        u = self._convert_single(net_sales="690.00")
        assert u.line_total == "690.00"

    def test_none_net_sales_maps_to_none_line_total(self):
        u = self._convert_single(net_sales=None)
        assert u.line_total is None

    def test_matched_pos_sku_is_none(self):
        u = self._convert_single()
        assert u.matched_pos_sku is None

    def test_matched_pos_product_id_is_none(self):
        u = self._convert_single()
        assert u.matched_pos_product_id is None


# ── case_quantity in converter context ───────────────────────────────────────


class TestCaseQuantityInConverter:
    """
    Confirm _parse_case_quantity is wired correctly through the full converter.
    These tests exercise the mapping end-to-end, not the helper in isolation.
    """

    def _cq(self, value) -> UniversalLineItem:
        invoice = _invoice(line_items=[_item(case_quantity=value)])
        return breakthru_to_universal(invoice).line_items[0]

    def test_string_integer_converted(self):
        assert self._cq("6").case_quantity == 6

    def test_string_decimal_integer_converted(self):
        assert self._cq("6.0").case_quantity == 6

    def test_fractional_string_becomes_none(self):
        assert self._cq("2.5").case_quantity is None

    def test_non_numeric_string_becomes_none(self):
        assert self._cq("2 CS").case_quantity is None

    def test_none_becomes_none(self):
        assert self._cq(None).case_quantity is None


# ── Edge cases ────────────────────────────────────────────────────────────────


class TestEdgeCases:

    def test_empty_line_items_produces_empty_list(self):
        invoice = _invoice(line_items=[])
        result = breakthru_to_universal(invoice)
        assert result.line_items == []

    def test_multiple_line_items_all_converted(self):
        items = [
            _item(product_name="PRODUCT A", net_sales="100.00"),
            _item(product_name="PRODUCT B", net_sales="200.00"),
            _item(product_name="PRODUCT C", net_sales="300.00"),
        ]
        invoice = _invoice(line_items=items)
        result = breakthru_to_universal(invoice)
        assert len(result.line_items) == 3

    def test_multiple_line_items_order_preserved(self):
        items = [
            _item(product_name="FIRST"),
            _item(product_name="SECOND"),
            _item(product_name="THIRD"),
        ]
        invoice = _invoice(line_items=items)
        result = breakthru_to_universal(invoice)
        assert result.line_items[0].product_name == "FIRST"
        assert result.line_items[1].product_name == "SECOND"
        assert result.line_items[2].product_name == "THIRD"

    def test_all_optional_line_item_fields_none(self):
        """A minimal line item with only product_name should produce valid output."""
        invoice = _invoice(line_items=[_item()])
        result = breakthru_to_universal(invoice)
        u = result.line_items[0]
        assert u.supplier_item_number is None
        assert u.supplier_sku is None
        assert u.upc_or_barcode is None
        assert u.item_size is None
        assert u.case_quantity is None
        assert u.bottles_per_case is None
        assert u.bottle_quantity is None
        assert u.unit_price is None
        assert u.unit_discount is None
        assert u.net_unit_price is None
        assert u.net_bottle_price is None
        assert u.line_total is None
        assert u.matched_pos_sku is None
        assert u.matched_pos_product_id is None


# ── Output type ───────────────────────────────────────────────────────────────


class TestOutputType:

    def test_returns_universal_invoice_instance(self):
        result = breakthru_to_universal(_full_invoice())
        assert isinstance(result, UniversalInvoice)

    def test_line_items_are_universal_line_items(self):
        result = breakthru_to_universal(_full_invoice())
        for item in result.line_items:
            assert isinstance(item, UniversalLineItem)


# ── Immutability ──────────────────────────────────────────────────────────────


class TestImmutability:

    def test_original_invoice_vendor_name_not_mutated(self):
        invoice = _full_invoice()
        original_name = invoice.vendor_name
        breakthru_to_universal(invoice)
        assert invoice.vendor_name == original_name

    def test_original_invoice_invoice_number_not_mutated(self):
        invoice = _full_invoice()
        original_num = invoice.invoice_number
        breakthru_to_universal(invoice)
        assert invoice.invoice_number == original_num

    def test_original_invoice_line_items_not_mutated(self):
        invoice = _full_invoice()
        original_count = len(invoice.line_items)
        breakthru_to_universal(invoice)
        assert len(invoice.line_items) == original_count

    def test_original_line_item_product_name_not_mutated(self):
        item = _full_item()
        invoice = _invoice(line_items=[item])
        original_name = item.product_name
        breakthru_to_universal(invoice)
        assert item.product_name == original_name

    def test_original_line_item_case_quantity_not_mutated(self):
        """The str case_quantity on the source item must not be replaced by int."""
        item = _item(case_quantity="6")
        invoice = _invoice(line_items=[item])
        breakthru_to_universal(invoice)
        assert item.case_quantity == "6"

    def test_original_line_item_net_sales_not_mutated(self):
        """net_sales on the source item must not be cleared after mapping to line_total."""
        item = _item(net_sales="690.00")
        invoice = _invoice(line_items=[item])
        breakthru_to_universal(invoice)
        assert item.net_sales == "690.00"
