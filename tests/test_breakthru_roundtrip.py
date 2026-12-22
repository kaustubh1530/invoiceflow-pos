"""
Converter round-trip tests: BreakthruInvoice → UniversalInvoice.

Verifies that breakthru_to_universal() maps every field correctly for all
five rows in the synthetic invoice fixture.

No OpenAI API calls. No network requests. No database access.
No private supplier invoice data.

Fixture source: tests/fixtures/breakthru_synthetic_invoice.py
Converter:      app/suppliers/breakthru/converter.py
"""

import pytest

from app.models.invoice import UniversalInvoice
from app.models.line_item import UniversalLineItem
from app.suppliers.breakthru.converter import breakthru_to_universal
from tests.fixtures.breakthru_synthetic_invoice import (
    SYNTHETIC_INVOICE_DATE,
    SYNTHETIC_INVOICE_NUM,
    SYNTHETIC_INVOICE_TOTAL,
    SYNTHETIC_VENDOR_NAME,
    ROW0_BOTTLE_QTY,
    ROW0_BPC,
    ROW0_CASE_QTY_INT,
    ROW0_ITEM_NUMBER,
    ROW0_ITEM_SIZE,
    ROW0_NET_BOTTLE,
    ROW0_NET_SALES,
    ROW0_NET_UNIT,
    ROW0_PRODUCT_NAME,
    ROW0_UNIT_PRICE,
    ROW0_UPC,
    ROW1_BOTTLE_QTY,
    ROW1_BPC,
    ROW1_CASE_QTY_INT,
    ROW1_ITEM_NUMBER,
    ROW1_ITEM_SIZE,
    ROW1_NET_BOTTLE,
    ROW1_NET_SALES,
    ROW1_NET_UNIT,
    ROW1_PRODUCT_NAME,
    ROW1_UNIT_DISC,
    ROW1_UNIT_PRICE,
    ROW2_BOTTLE_QTY,
    ROW2_BPC,
    ROW2_ITEM_NUMBER,
    ROW2_PRODUCT_NAME,
    ROW3_BOTTLE_QTY,
    ROW3_BPC,
    ROW3_ITEM_NUMBER,
    ROW3_ITEM_SIZE,
    ROW3_NET_BOTTLE,
    ROW3_NET_SALES,
    ROW3_NET_UNIT,
    ROW3_PRODUCT_NAME,
    ROW3_UNIT_PRICE,
    ROW3_UPC,
    ROW4_PRODUCT_NAME,
    make_synthetic_invoice,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture
def bt_invoice():
    """Fresh BreakthruInvoice per test."""
    return make_synthetic_invoice()


@pytest.fixture
def universal(bt_invoice):
    """UniversalInvoice produced by the converter from the synthetic invoice."""
    return breakthru_to_universal(bt_invoice)


# ── Output types ──────────────────────────────────────────────────────────────


class TestOutputTypes:
    def test_result_is_universal_invoice(self, universal):
        assert isinstance(universal, UniversalInvoice)

    def test_line_items_are_universal_line_items(self, universal):
        for item in universal.line_items:
            assert isinstance(item, UniversalLineItem)

    def test_result_is_a_new_object(self, bt_invoice, universal):
        """The converter must return a new object, not the original."""
        assert universal is not bt_invoice


# ── Header mapping ────────────────────────────────────────────────────────────


class TestHeaderMapping:
    """
    Every BreakthruInvoice header field maps to the correct UniversalInvoice
    field.  Fields absent from the Breakthru model must all be None.
    """

    def test_supplier_name_from_vendor_name(self, universal):
        assert universal.supplier_name == SYNTHETIC_VENDOR_NAME

    def test_invoice_number_preserved(self, universal):
        assert universal.invoice_number == SYNTHETIC_INVOICE_NUM

    def test_invoice_date_preserved(self, universal):
        assert universal.invoice_date == SYNTHETIC_INVOICE_DATE

    def test_grand_total_from_invoice_total(self, universal):
        assert universal.grand_total == SYNTHETIC_INVOICE_TOTAL

    # Fields absent from the Breakthru model — must all be None.

    def test_due_date_is_none(self, universal):
        assert universal.due_date is None

    def test_delivery_date_is_none(self, universal):
        assert universal.delivery_date is None

    def test_subtotal_is_none(self, universal):
        assert universal.subtotal is None

    def test_discount_is_none(self, universal):
        assert universal.discount is None

    def test_tax_is_none(self, universal):
        assert universal.tax is None

    def test_currency_is_none(self, universal):
        assert universal.currency is None


# ── Line item count ───────────────────────────────────────────────────────────


class TestLineItemCount:
    def test_five_line_items_produced(self, universal):
        assert len(universal.line_items) == 5

    def test_line_items_in_original_order(self, universal):
        """Row order from the Breakthru invoice must be preserved."""
        names = [item.product_name for item in universal.line_items]
        assert names == [
            ROW0_PRODUCT_NAME,
            ROW1_PRODUCT_NAME,
            ROW2_PRODUCT_NAME,
            ROW3_PRODUCT_NAME,
            ROW4_PRODUCT_NAME,
        ]


# ── Row 0: Standard priced item ───────────────────────────────────────────────


class TestRow0StandardItem:
    """All fields populated; UPC with leading zero; plain integer case_quantity."""

    @pytest.fixture
    def row(self, universal):
        return universal.line_items[0]

    def test_product_name(self, row):
        assert row.product_name == ROW0_PRODUCT_NAME

    def test_supplier_item_number_from_item_number(self, row):
        assert row.supplier_item_number == ROW0_ITEM_NUMBER

    def test_supplier_sku_always_none(self, row):
        """The converter always sets supplier_sku=None (no Breakthru equivalent)."""
        assert row.supplier_sku is None

    def test_upc_preserved_with_leading_zero(self, row):
        assert row.upc_or_barcode == ROW0_UPC
        assert row.upc_or_barcode.startswith("0"), "Leading zero must not be dropped"

    def test_item_size(self, row):
        assert row.item_size == ROW0_ITEM_SIZE

    def test_case_quantity_integer_string_becomes_int(self, row):
        assert row.case_quantity == ROW0_CASE_QTY_INT
        assert isinstance(row.case_quantity, int)

    def test_bottles_per_case(self, row):
        assert row.bottles_per_case == ROW0_BPC

    def test_bottle_quantity(self, row):
        assert row.bottle_quantity == ROW0_BOTTLE_QTY

    def test_unit_price(self, row):
        assert row.unit_price == ROW0_UNIT_PRICE

    def test_unit_discount_none(self, row):
        assert row.unit_discount is None

    def test_net_unit_price(self, row):
        assert row.net_unit_price == ROW0_NET_UNIT

    def test_net_bottle_price(self, row):
        assert row.net_bottle_price == ROW0_NET_BOTTLE

    def test_line_total_from_net_sales(self, row):
        """net_sales → line_total (field rename in converter)."""
        assert row.line_total == ROW0_NET_SALES


# ── Row 1: Discounted item ────────────────────────────────────────────────────


class TestRow1DiscountedItem:
    """case_quantity "2.0" must resolve to int 2; unit_discount must be preserved."""

    @pytest.fixture
    def row(self, universal):
        return universal.line_items[1]

    def test_product_name(self, row):
        assert row.product_name == ROW1_PRODUCT_NAME

    def test_supplier_item_number(self, row):
        assert row.supplier_item_number == ROW1_ITEM_NUMBER

    def test_upc_is_none(self, row):
        assert row.upc_or_barcode is None

    def test_item_size(self, row):
        assert row.item_size == ROW1_ITEM_SIZE

    def test_case_quantity_exact_decimal_becomes_int(self, row):
        """
        "2.0" is an exact integer when expressed as a Decimal.
        The converter must return int 2, not None.
        """
        assert row.case_quantity == ROW1_CASE_QTY_INT
        assert isinstance(row.case_quantity, int)

    def test_bottles_per_case(self, row):
        assert row.bottles_per_case == ROW1_BPC

    def test_bottle_quantity(self, row):
        assert row.bottle_quantity == ROW1_BOTTLE_QTY

    def test_unit_price(self, row):
        assert row.unit_price == ROW1_UNIT_PRICE

    def test_unit_discount_preserved(self, row):
        assert row.unit_discount == ROW1_UNIT_DISC

    def test_net_unit_price(self, row):
        assert row.net_unit_price == ROW1_NET_UNIT

    def test_net_bottle_price(self, row):
        assert row.net_bottle_price == ROW1_NET_BOTTLE

    def test_line_total(self, row):
        assert row.line_total == ROW1_NET_SALES


# ── Row 2: Free-goods item ────────────────────────────────────────────────────


class TestRow2FreeGoods:
    """No pricing fields; case_quantity None; bottle_quantity present."""

    @pytest.fixture
    def row(self, universal):
        return universal.line_items[2]

    def test_product_name(self, row):
        assert row.product_name == ROW2_PRODUCT_NAME

    def test_supplier_item_number(self, row):
        assert row.supplier_item_number == ROW2_ITEM_NUMBER

    def test_case_quantity_none(self, row):
        assert row.case_quantity is None

    def test_bottles_per_case(self, row):
        assert row.bottles_per_case == ROW2_BPC

    def test_bottle_quantity(self, row):
        assert row.bottle_quantity == ROW2_BOTTLE_QTY

    def test_all_pricing_fields_none(self, row):
        for field in ("unit_price", "unit_discount", "net_unit_price",
                      "net_bottle_price", "line_total"):
            assert getattr(row, field) is None, (
                f"Row 2 {field} should be None (free-goods row has no pricing)"
            )


# ── Row 3: Fractional case quantity ──────────────────────────────────────────


class TestRow3FractionalCaseQuantity:
    """
    case_quantity "1.5" is a valid Decimal but not an exact integer.
    The converter must reject it and return None.
    Other fields must be unaffected.
    """

    @pytest.fixture
    def row(self, universal):
        return universal.line_items[3]

    def test_fractional_case_quantity_becomes_none(self, row):
        assert row.case_quantity is None

    def test_product_name(self, row):
        assert row.product_name == ROW3_PRODUCT_NAME

    def test_supplier_item_number(self, row):
        assert row.supplier_item_number == ROW3_ITEM_NUMBER

    def test_upc_preserved_with_leading_zero(self, row):
        assert row.upc_or_barcode == ROW3_UPC
        assert row.upc_or_barcode.startswith("0"), "Leading zero must not be dropped"

    def test_item_size(self, row):
        assert row.item_size == ROW3_ITEM_SIZE

    def test_bottles_per_case(self, row):
        assert row.bottles_per_case == ROW3_BPC

    def test_bottle_quantity(self, row):
        assert row.bottle_quantity == ROW3_BOTTLE_QTY

    def test_pricing_fields_unaffected(self, row):
        assert row.unit_price    == ROW3_UNIT_PRICE
        assert row.net_unit_price == ROW3_NET_UNIT
        assert row.net_bottle_price == ROW3_NET_BOTTLE
        assert row.line_total    == ROW3_NET_SALES


# ── Row 4: Sparse item ────────────────────────────────────────────────────────


class TestRow4SparseItem:
    """Only product_name supplied; every optional field must remain None."""

    @pytest.fixture
    def row(self, universal):
        return universal.line_items[4]

    def test_product_name(self, row):
        assert row.product_name == ROW4_PRODUCT_NAME

    def test_all_optional_identification_fields_none(self, row):
        for field in ("supplier_item_number", "supplier_sku", "upc_or_barcode",
                      "item_size"):
            assert getattr(row, field) is None, (
                f"Row 4 {field} should be None (sparse row)"
            )

    def test_all_quantity_fields_none(self, row):
        for field in ("case_quantity", "bottles_per_case", "bottle_quantity"):
            assert getattr(row, field) is None, (
                f"Row 4 {field} should be None (sparse row)"
            )

    def test_all_pricing_fields_none(self, row):
        for field in ("unit_price", "unit_discount", "net_unit_price",
                      "net_bottle_price", "line_total"):
            assert getattr(row, field) is None, (
                f"Row 4 {field} should be None (sparse row)"
            )


# ── Matching fields (post-extraction, never set by converter) ─────────────────


class TestMatchingFieldsNeverPopulated:
    """
    matched_pos_sku and matched_pos_product_id belong to the matching phase.
    The converter must never populate them.
    """

    def test_matched_pos_sku_none_for_all_rows(self, universal):
        for idx, item in enumerate(universal.line_items):
            assert item.matched_pos_sku is None, (
                f"Row {idx}: matched_pos_sku must be None after conversion"
            )

    def test_matched_pos_product_id_none_for_all_rows(self, universal):
        for idx, item in enumerate(universal.line_items):
            assert item.matched_pos_product_id is None, (
                f"Row {idx}: matched_pos_product_id must be None after conversion"
            )


# ── Immutability ──────────────────────────────────────────────────────────────


class TestImmutability:
    """The converter must not mutate the input BreakthruInvoice."""

    def test_vendor_name_unchanged(self, bt_invoice, universal):
        assert bt_invoice.vendor_name == SYNTHETIC_VENDOR_NAME

    def test_invoice_number_unchanged(self, bt_invoice, universal):
        assert bt_invoice.invoice_number == SYNTHETIC_INVOICE_NUM

    def test_line_item_count_unchanged(self, bt_invoice, universal):
        assert len(bt_invoice.line_items) == 5

    def test_row0_upc_unchanged_in_input(self, bt_invoice, universal):
        """The input UPC string must not be altered."""
        assert bt_invoice.line_items[0].upc_or_barcode == ROW0_UPC

    def test_row3_case_quantity_string_unchanged_in_input(self, bt_invoice, universal):
        """
        The converter rejects "1.5" and returns None for case_quantity.
        The original BreakthruLineItem must still store "1.5".
        """
        assert bt_invoice.line_items[3].case_quantity == "1.5"
