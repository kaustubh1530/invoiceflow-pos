"""
Synthetic Breakthru Beverage invoice fixture.

All product names, item numbers, UPCs, quantities, and prices are entirely
fabricated for testing purposes.  No values are copied from a real supplier
invoice.

Use make_synthetic_invoice() to obtain a fresh BreakthruInvoice each call.
Never share a single instance across tests — Pydantic models are mutable and
a test that modifies the shared object will silently corrupt other tests.

Row design
──────────
Row 0 — Standard priced item
    All fields populated.  UPC "012000000001" has a leading zero to test
    string preservation.  case_quantity "2" (plain integer string) → 2.

Row 1 — Discounted item
    All pricing fields including unit_discount.  case_quantity "2.0" (exact
    integer decimal) → 2.  UPC absent.

Row 2 — Free-goods item
    No pricing fields.  bottle_quantity only; case_quantity None.
    Tests that None monetary fields remain None through the converter.

Row 3 — Fractional case quantity
    case_quantity "1.5" (non-integer decimal) → None after conversion.
    UPC "024000000004" has a leading zero to test string preservation.

Row 4 — Sparse item
    Only product_name supplied.  Every optional field is None.
    Tests that the converter never invents values for absent fields.
"""

from app.suppliers.breakthru.models import BreakthruInvoice, BreakthruLineItem

# ── Header constants ──────────────────────────────────────────────────────────

SYNTHETIC_VENDOR_NAME   = "Breakthru Beverage"
SYNTHETIC_INVOICE_NUM   = "SYN-2026-001"
SYNTHETIC_INVOICE_DATE  = "12/21/2026"
SYNTHETIC_INVOICE_TOTAL = "624.00"   # sum of rows 0, 1, 3 net_sales (row 2 and 4 are None)


# ── Per-row constants (used directly in round-trip tests) ─────────────────────

# Row 0
ROW0_ITEM_NUMBER   = "1000001"
ROW0_UPC           = "012000000001"   # 12 digits; leading zero must be preserved
ROW0_PRODUCT_NAME  = "SYNTHETIC SPIRIT A 750ML"
ROW0_ITEM_SIZE     = "750ML"
ROW0_BPC           = 12
ROW0_CASE_QTY_STR  = "2"             # "2" → int 2
ROW0_CASE_QTY_INT  = 2
ROW0_BOTTLE_QTY    = 24
ROW0_UNIT_PRICE    = "120.00"
ROW0_NET_UNIT      = "120.00"
ROW0_NET_BOTTLE    = "10.00"
ROW0_NET_SALES     = "240.00"

# Row 1
ROW1_ITEM_NUMBER   = "1000002"
ROW1_PRODUCT_NAME  = "SYNTHETIC WINE B 750ML"
ROW1_ITEM_SIZE     = "750ML"
ROW1_BPC           = 12
ROW1_CASE_QTY_STR  = "2.0"           # "2.0" → int 2 (exact integer decimal)
ROW1_CASE_QTY_INT  = 2
ROW1_BOTTLE_QTY    = 24
ROW1_UNIT_PRICE    = "96.00"
ROW1_UNIT_DISC     = "12.00"
ROW1_NET_UNIT      = "84.00"
ROW1_NET_BOTTLE    = "7.00"
ROW1_NET_SALES     = "168.00"

# Row 2
ROW2_ITEM_NUMBER   = "1000003"
ROW2_PRODUCT_NAME  = "SYNTHETIC PROMO C"
ROW2_BPC           = 6
ROW2_BOTTLE_QTY    = 6

# Row 3
ROW3_ITEM_NUMBER   = "1000004"
ROW3_UPC           = "024000000004"   # 12 digits; leading zero must be preserved
ROW3_PRODUCT_NAME  = "SYNTHETIC SPIRIT D 1L"
ROW3_ITEM_SIZE     = "1L"
ROW3_BPC           = 12
ROW3_CASE_QTY_STR  = "1.5"           # "1.5" → None (fractional, not an exact integer)
ROW3_BOTTLE_QTY    = 18
ROW3_UNIT_PRICE    = "144.00"
ROW3_NET_UNIT      = "144.00"
ROW3_NET_BOTTLE    = "12.00"
ROW3_NET_SALES     = "216.00"

# Row 4
ROW4_PRODUCT_NAME  = "SYNTHETIC ITEM E"


def make_synthetic_invoice() -> BreakthruInvoice:
    """
    Return a fresh BreakthruInvoice each call.

    All values are entirely synthetic.  Call this function once per test;
    never share the returned object across tests.
    """
    return BreakthruInvoice(
        vendor_name=SYNTHETIC_VENDOR_NAME,
        invoice_number=SYNTHETIC_INVOICE_NUM,
        invoice_date=SYNTHETIC_INVOICE_DATE,
        invoice_total=SYNTHETIC_INVOICE_TOTAL,
        line_items=[
            # Row 0: Standard priced item — all fields; leading-zero UPC
            BreakthruLineItem(
                item_number=ROW0_ITEM_NUMBER,
                upc_or_barcode=ROW0_UPC,
                product_name=ROW0_PRODUCT_NAME,
                item_size=ROW0_ITEM_SIZE,
                bottles_per_case=ROW0_BPC,
                case_quantity=ROW0_CASE_QTY_STR,
                bottle_quantity=ROW0_BOTTLE_QTY,
                unit_price=ROW0_UNIT_PRICE,
                unit_discount=None,
                net_unit_price=ROW0_NET_UNIT,
                net_bottle_price=ROW0_NET_BOTTLE,
                net_sales=ROW0_NET_SALES,
            ),
            # Row 1: Discounted item — case_quantity "2.0" tests exact-integer parse
            BreakthruLineItem(
                item_number=ROW1_ITEM_NUMBER,
                upc_or_barcode=None,
                product_name=ROW1_PRODUCT_NAME,
                item_size=ROW1_ITEM_SIZE,
                bottles_per_case=ROW1_BPC,
                case_quantity=ROW1_CASE_QTY_STR,
                bottle_quantity=ROW1_BOTTLE_QTY,
                unit_price=ROW1_UNIT_PRICE,
                unit_discount=ROW1_UNIT_DISC,
                net_unit_price=ROW1_NET_UNIT,
                net_bottle_price=ROW1_NET_BOTTLE,
                net_sales=ROW1_NET_SALES,
            ),
            # Row 2: Free-goods — no pricing; bottle_quantity only
            BreakthruLineItem(
                item_number=ROW2_ITEM_NUMBER,
                upc_or_barcode=None,
                product_name=ROW2_PRODUCT_NAME,
                item_size=None,
                bottles_per_case=ROW2_BPC,
                case_quantity=None,
                bottle_quantity=ROW2_BOTTLE_QTY,
                unit_price=None,
                unit_discount=None,
                net_unit_price=None,
                net_bottle_price=None,
                net_sales=None,
            ),
            # Row 3: Fractional case_quantity → None after conversion; leading-zero UPC
            BreakthruLineItem(
                item_number=ROW3_ITEM_NUMBER,
                upc_or_barcode=ROW3_UPC,
                product_name=ROW3_PRODUCT_NAME,
                item_size=ROW3_ITEM_SIZE,
                bottles_per_case=ROW3_BPC,
                case_quantity=ROW3_CASE_QTY_STR,
                bottle_quantity=ROW3_BOTTLE_QTY,
                unit_price=ROW3_UNIT_PRICE,
                unit_discount=None,
                net_unit_price=ROW3_NET_UNIT,
                net_bottle_price=ROW3_NET_BOTTLE,
                net_sales=ROW3_NET_SALES,
            ),
            # Row 4: Sparse — only product_name; all optional fields None
            BreakthruLineItem(
                item_number=None,
                upc_or_barcode=None,
                product_name=ROW4_PRODUCT_NAME,
                item_size=None,
                bottles_per_case=None,
                case_quantity=None,
                bottle_quantity=None,
                unit_price=None,
                unit_discount=None,
                net_unit_price=None,
                net_bottle_price=None,
                net_sales=None,
            ),
        ],
    )
