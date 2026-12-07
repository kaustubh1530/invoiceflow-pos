"""
Unit tests for the universal invoice schema.

Verifies:
- Construction with all fields supplied
- Construction with only required fields (product_name on line item)
- All optional fields default to None, not zero or "UNKNOWN"
- Monetary values accept and preserve string representations
- Monetary values are not float
- Quantities (case_quantity, bottles_per_case, bottle_quantity) are distinct int fields
- POS matching fields default to None and accept correct types
- UniversalInvoice wraps UniversalLineItem instances correctly
- Backward-compatible legacy imports still resolve

No OpenAI API calls. No network requests. No file I/O.
"""

from decimal import Decimal

import pytest

from app.models import Invoice, InvoiceLineItem, UniversalInvoice, UniversalLineItem
from app.models.invoice import UniversalInvoice as UniversalInvoiceDirect
from app.models.line_item import UniversalLineItem as UniversalLineItemDirect


# ===========================================================================
# Group 1 — Import integrity
# ===========================================================================


class TestImports:
    """All public names are importable from their expected paths."""

    def test_universal_invoice_importable_from_package(self):
        assert UniversalInvoice is UniversalInvoiceDirect

    def test_universal_line_item_importable_from_package(self):
        assert UniversalLineItem is UniversalLineItemDirect

    def test_legacy_invoice_still_importable(self):
        """from app.models import Invoice must continue to work."""
        assert Invoice is not None

    def test_legacy_invoice_line_item_still_importable(self):
        """from app.models import InvoiceLineItem must continue to work."""
        assert InvoiceLineItem is not None


# ===========================================================================
# Group 2 — UniversalLineItem construction
# ===========================================================================


class TestUniversalLineItemConstruction:
    """UniversalLineItem can be constructed with minimal and full data."""

    def test_minimal_construction_requires_only_product_name(self):
        item = UniversalLineItem(product_name="Test Spirit 750ML")
        assert item.product_name == "Test Spirit 750ML"

    def test_full_construction_accepts_all_fields(self):
        item = UniversalLineItem(
            supplier_item_number="9350625",
            supplier_sku="SKU-001",
            upc_or_barcode="880040342282",
            product_name="99 Flavored Schnapps",
            item_size="50ML",
            case_quantity=1,
            bottles_per_case=120,
            bottle_quantity=120,
            unit_price="73.56",
            unit_discount="0.00",
            net_unit_price="73.56",
            net_bottle_price="0.61",
            line_total="73.56",
            matched_pos_sku="POS-99SCHNAPPS",
            matched_pos_product_id=42,
        )
        assert item.supplier_item_number == "9350625"
        assert item.bottles_per_case == 120
        assert item.bottle_quantity == 120
        assert item.unit_price == "73.56"
        assert item.matched_pos_sku == "POS-99SCHNAPPS"
        assert item.matched_pos_product_id == 42

    def test_product_name_is_required(self):
        with pytest.raises(Exception):
            UniversalLineItem()


# ===========================================================================
# Group 3 — Optional field defaults
# ===========================================================================


class TestUniversalLineItemDefaults:
    """
    Every optional field must default to None.
    No field may default to zero, 0.0, "UNKNOWN", or any other sentinel.
    """

    @pytest.fixture
    def minimal(self) -> UniversalLineItem:
        return UniversalLineItem(product_name="Minimal Item")

    def test_supplier_item_number_defaults_to_none(self, minimal):
        assert minimal.supplier_item_number is None

    def test_supplier_sku_defaults_to_none(self, minimal):
        assert minimal.supplier_sku is None

    def test_upc_or_barcode_defaults_to_none(self, minimal):
        assert minimal.upc_or_barcode is None

    def test_item_size_defaults_to_none(self, minimal):
        assert minimal.item_size is None

    def test_case_quantity_defaults_to_none(self, minimal):
        assert minimal.case_quantity is None

    def test_bottles_per_case_defaults_to_none(self, minimal):
        assert minimal.bottles_per_case is None

    def test_bottle_quantity_defaults_to_none(self, minimal):
        assert minimal.bottle_quantity is None

    def test_unit_price_defaults_to_none(self, minimal):
        assert minimal.unit_price is None

    def test_unit_discount_defaults_to_none(self, minimal):
        assert minimal.unit_discount is None

    def test_net_unit_price_defaults_to_none(self, minimal):
        assert minimal.net_unit_price is None

    def test_net_bottle_price_defaults_to_none(self, minimal):
        assert minimal.net_bottle_price is None

    def test_line_total_defaults_to_none(self, minimal):
        assert minimal.line_total is None

    def test_matched_pos_sku_defaults_to_none(self, minimal):
        assert minimal.matched_pos_sku is None

    def test_matched_pos_product_id_defaults_to_none(self, minimal):
        assert minimal.matched_pos_product_id is None


# ===========================================================================
# Group 4 — Monetary field types
# ===========================================================================


MONETARY_FIELDS = [
    "unit_price",
    "unit_discount",
    "net_unit_price",
    "net_bottle_price",
    "line_total",
]

MONETARY_SAMPLES = [
    "73.56",
    "106.56",
    "20.27",
    "86.29",
    "7.19",
    "172.58",
    "0.00",
    "1234.56",
]


class TestMonetaryFieldTypes:
    """Monetary fields must be Optional[str], never float."""

    @pytest.mark.parametrize("field", MONETARY_FIELDS)
    def test_monetary_field_accepts_string(self, field):
        item = UniversalLineItem(product_name="X", **{field: "99.99"})
        assert getattr(item, field) == "99.99"

    @pytest.mark.parametrize("field", MONETARY_FIELDS)
    def test_monetary_field_stored_as_str_not_float(self, field):
        item = UniversalLineItem(product_name="X", **{field: "99.99"})
        value = getattr(item, field)
        assert isinstance(value, str), (
            f"{field}: expected str, got {type(value).__name__}"
        )
        assert not isinstance(value, float), (
            f"{field}: must not be float"
        )

    @pytest.mark.parametrize("value", MONETARY_SAMPLES)
    def test_monetary_string_is_decimal_compatible(self, value):
        """Every accepted monetary string must be convertible to Decimal."""
        item = UniversalLineItem(product_name="X", unit_price=value)
        assert Decimal(str(item.unit_price)) == Decimal(value)

    @pytest.mark.parametrize("field", MONETARY_FIELDS)
    def test_monetary_field_none_stays_none(self, field):
        item = UniversalLineItem(product_name="X", **{field: None})
        assert getattr(item, field) is None

    def test_baileys_pricing_round_trip(self):
        """Real Breakthru values survive construction and retrieval unchanged."""
        item = UniversalLineItem(
            product_name="Baileys Chocolate Espresso Martini",
            unit_price="106.56",
            unit_discount="20.27",
            net_unit_price="86.29",
            net_bottle_price="7.19",
            line_total="172.58",
        )
        assert item.unit_price == "106.56"
        assert item.unit_discount == "20.27"
        assert item.net_unit_price == "86.29"
        assert item.net_bottle_price == "7.19"
        assert item.line_total == "172.58"


# ===========================================================================
# Group 5 — Quantity field distinctness
# ===========================================================================


class TestQuantityDistinctness:
    """
    case_quantity, bottles_per_case, and bottle_quantity are independent
    integer fields that must never be conflated.
    """

    def test_case_and_bottle_quantities_are_independent(self):
        item = UniversalLineItem(
            product_name="Baileys",
            case_quantity=2,
            bottles_per_case=12,
            bottle_quantity=24,
        )
        assert item.case_quantity == 2
        assert item.bottles_per_case == 12
        assert item.bottle_quantity == 24

    def test_bottle_quantity_is_not_derived_from_case_times_bpc(self):
        """
        Setting case_quantity and bottles_per_case must not auto-calculate
        bottle_quantity. The model must not perform any derivation.
        """
        item = UniversalLineItem(
            product_name="X",
            case_quantity=2,
            bottles_per_case=6,
            # bottle_quantity intentionally omitted
        )
        # 2 × 6 = 12, but the model must not auto-fill it
        assert item.bottle_quantity is None

    def test_bpc_is_not_derived_from_bottle_and_case_quantities(self):
        """
        Supplying case_quantity and bottle_quantity must not auto-calculate
        bottles_per_case.
        """
        item = UniversalLineItem(
            product_name="X",
            case_quantity=2,
            bottle_quantity=12,
            # bottles_per_case intentionally omitted
        )
        assert item.bottles_per_case is None

    @pytest.mark.parametrize("field,value", [
        ("case_quantity", 1),
        ("bottles_per_case", 120),
        ("bottle_quantity", 120),
    ])
    def test_quantity_fields_accept_integers(self, field, value):
        item = UniversalLineItem(product_name="X", **{field: value})
        assert getattr(item, field) == value

    @pytest.mark.parametrize("field", ["case_quantity", "bottles_per_case", "bottle_quantity"])
    def test_quantity_fields_stored_as_int(self, field):
        item = UniversalLineItem(product_name="X", **{field: 12})
        value = getattr(item, field)
        assert isinstance(value, int), (
            f"{field}: expected int, got {type(value).__name__}"
        )


# ===========================================================================
# Group 6 — POS matching fields
# ===========================================================================


class TestPOSMatchingFields:
    """matched_pos_sku and matched_pos_product_id represent post-extraction state."""

    def test_matching_fields_default_to_none(self):
        item = UniversalLineItem(product_name="X")
        assert item.matched_pos_sku is None
        assert item.matched_pos_product_id is None

    def test_matched_pos_sku_accepts_string(self):
        item = UniversalLineItem(product_name="X", matched_pos_sku="BARR-HILL-GIN")
        assert item.matched_pos_sku == "BARR-HILL-GIN"

    def test_matched_pos_product_id_accepts_int(self):
        item = UniversalLineItem(product_name="X", matched_pos_product_id=101)
        assert item.matched_pos_product_id == 101

    def test_matched_pos_product_id_stored_as_int(self):
        item = UniversalLineItem(product_name="X", matched_pos_product_id=55)
        assert isinstance(item.matched_pos_product_id, int)


# ===========================================================================
# Group 7 — UniversalInvoice construction and defaults
# ===========================================================================


class TestUniversalInvoiceConstruction:
    """UniversalInvoice can be constructed empty or with full data."""

    def test_empty_construction(self):
        inv = UniversalInvoice()
        assert inv.line_items == []

    def test_full_header_construction(self):
        inv = UniversalInvoice(
            supplier_name="Breakthru Beverage",
            invoice_number="129760505",
            invoice_date="11/12/2026",
            due_date="11/26/2026",
            delivery_date="11/12/2026",
            subtotal="1557.04",
            discount="138.12",
            tax=None,
            grand_total="1418.92",
            currency="USD",
        )
        assert inv.supplier_name == "Breakthru Beverage"
        assert inv.invoice_number == "129760505"
        assert inv.invoice_date == "11/12/2026"
        assert inv.grand_total == "1418.92"
        assert inv.currency == "USD"
        assert inv.tax is None

    def test_line_items_default_to_empty_list(self):
        inv = UniversalInvoice()
        assert inv.line_items == []
        assert isinstance(inv.line_items, list)

    def test_all_header_fields_default_to_none(self):
        inv = UniversalInvoice()
        for field in [
            "supplier_name", "invoice_number", "invoice_date",
            "due_date", "delivery_date", "subtotal", "discount",
            "tax", "grand_total", "currency",
        ]:
            assert getattr(inv, field) is None, (
                f"UniversalInvoice.{field} should default to None"
            )


class TestUniversalInvoiceLineItems:
    """UniversalInvoice correctly wraps UniversalLineItem instances."""

    def test_accepts_line_item_list(self):
        items = [
            UniversalLineItem(product_name="Barr Hill Gin", bottles_per_case=6),
            UniversalLineItem(product_name="Barr Hill Tom Cat", bottles_per_case=6),
        ]
        inv = UniversalInvoice(line_items=items)
        assert len(inv.line_items) == 2

    def test_line_items_are_universal_line_item_instances(self):
        inv = UniversalInvoice(
            line_items=[UniversalLineItem(product_name="X")]
        )
        assert isinstance(inv.line_items[0], UniversalLineItem)

    def test_construction_from_dicts(self):
        """UniversalInvoice can be constructed from raw dicts (Pydantic coercion)."""
        inv = UniversalInvoice(
            supplier_name="Breakthru Beverage",
            line_items=[
                {
                    "product_name": "99 Flavored Schnapps",
                    "bottles_per_case": 120,
                    "bottle_quantity": 120,
                    "unit_price": "73.56",
                }
            ],
        )
        assert len(inv.line_items) == 1
        assert isinstance(inv.line_items[0], UniversalLineItem)
        assert inv.line_items[0].unit_price == "73.56"

    def test_invoice_monetary_fields_are_strings_not_floats(self):
        inv = UniversalInvoice(
            grand_total="1418.92",
            subtotal="1557.04",
            discount="138.12",
        )
        for field in ["grand_total", "subtotal", "discount"]:
            value = getattr(inv, field)
            assert isinstance(value, str), (
                f"UniversalInvoice.{field}: expected str, got {type(value).__name__}"
            )
            assert not isinstance(value, float)

    def test_grand_total_none_stays_none(self):
        inv = UniversalInvoice(grand_total=None)
        assert inv.grand_total is None


# ===========================================================================
# Group 8 — Backward-compatible legacy imports
# ===========================================================================


class TestLegacyBackwardCompat:
    """
    app.models.Invoice and app.models.InvoiceLineItem must still be
    constructable and functional after the package conversion.
    """

    def test_legacy_invoice_constructable(self):
        inv = Invoice(
            vendor_name="Test Distributor",
            invoice_number="INV-001",
            invoice_date="2026-01-01",
            line_items=[],
            grand_total=0.0,
        )
        assert inv.vendor_name == "Test Distributor"

    def test_legacy_invoice_line_item_constructable(self):
        item = InvoiceLineItem(
            product_name="Test Product",
            quantity_purchased=12,
            cost_per_unit=10.00,
            total_cost=120.00,
        )
        assert item.product_name == "Test Product"
        assert item.quantity_purchased == 12

    def test_legacy_invoice_line_item_upc_defaults_to_unknown(self):
        item = InvoiceLineItem(
            product_name="X",
            quantity_purchased=1,
            cost_per_unit=1.0,
            total_cost=1.0,
        )
        assert item.upc_or_barcode == "UNKNOWN"
