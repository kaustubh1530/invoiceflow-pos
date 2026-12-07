"""
Universal supplier-independent line item model.

Covers all fields needed to represent one product row from any supported
distributor invoice and to prepare that row for entry into AdvEntPOS.

Design rules:
- All monetary values are Optional[str] to remain compatible with OpenAI
  strict structured-output schemas (no Decimal pattern constraints).
  Callers that need exact arithmetic must convert via Decimal(str(value)).
- All quantity fields are Optional[int]. case_quantity and bottle_quantity
  are distinct fields; never collapse them into a single quantity.
- matched_pos_* fields are populated during the product-matching phase,
  not during extraction. They must default to None.
- No field defaults to zero or "UNKNOWN". Missing values must remain None.
"""

from typing import Optional

from pydantic import BaseModel, Field


class UniversalLineItem(BaseModel):
    """
    Supplier-independent representation of one invoice product row.

    Extraction fields (populated by supplier extractor):
      supplier_item_number, supplier_sku, upc_or_barcode, product_name,
      item_size, case_quantity, bottles_per_case, bottle_quantity,
      unit_price, unit_discount, net_unit_price, net_bottle_price, line_total

    Matching fields (populated during product-matching phase):
      matched_pos_sku, matched_pos_product_id
    """

    # ── Identification ────────────────────────────────────────────
    supplier_item_number: Optional[str] = Field(
        default=None,
        description=(
            "Supplier's own product/item number as printed on the invoice "
            "(e.g. Breakthru Pieces column). Never treat as a quantity."
        ),
    )

    supplier_sku: Optional[str] = Field(
        default=None,
        description=(
            "Supplier-assigned SKU, if distinct from supplier_item_number. "
            "Some distributors print both; store separately."
        ),
    )

    upc_or_barcode: Optional[str] = Field(
        default=None,
        description="Product UPC or barcode as printed on the invoice.",
    )

    product_name: str = Field(
        description="Product description as printed on the invoice.",
    )

    item_size: Optional[str] = Field(
        default=None,
        description=(
            "Printed product size or package size, e.g. '750ML', '1.75L', "
            "'375ML'. Preserve the printed unit exactly."
        ),
    )

    # ── Quantities ────────────────────────────────────────────────
    case_quantity: Optional[int] = Field(
        default=None,
        description=(
            "Number of cases ordered or received, as a printed integer. "
            "Null if not printed or if only handwritten annotations appear."
        ),
    )

    bottles_per_case: Optional[int] = Field(
        default=None,
        description=(
            "Printed bottles-per-case (BPC) value. "
            "Never confuse with bottle_quantity."
        ),
    )

    bottle_quantity: Optional[int] = Field(
        default=None,
        description=(
            "Total individual bottles ordered or received, as a printed "
            "integer. Never confuse with bottles_per_case or case_quantity."
        ),
    )

    # ── Pricing ───────────────────────────────────────────────────
    unit_price: Optional[str] = Field(
        default=None,
        description="Original printed unit price per case, as a decimal string.",
    )

    unit_discount: Optional[str] = Field(
        default=None,
        description="Printed per-case discount amount, as a decimal string.",
    )

    net_unit_price: Optional[str] = Field(
        default=None,
        description="Printed net unit price after discount, as a decimal string.",
    )

    net_bottle_price: Optional[str] = Field(
        default=None,
        description="Printed net price per individual bottle, as a decimal string.",
    )

    line_total: Optional[str] = Field(
        default=None,
        description=(
            "Total amount for this line (net sales / extended price), "
            "as a decimal string."
        ),
    )

    # ── POS matching (populated post-extraction) ──────────────────
    matched_pos_sku: Optional[str] = Field(
        default=None,
        description=(
            "AdvEntPOS SKU assigned during product matching. "
            "Null until a match is confirmed."
        ),
    )

    matched_pos_product_id: Optional[int] = Field(
        default=None,
        description=(
            "Internal product database ID for the matched AdvEntPOS product. "
            "Null until a match is confirmed."
        ),
    )
