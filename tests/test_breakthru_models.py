"""
Offline ground-truth tests for Breakthru invoice extraction.

These tests verify:
- Fixture integrity and schema compliance
- Correct column mapping (Pieces → item_number, Item → upc_or_barcode, etc.)
- Exact expected values for all seven verified product rows
- Decimal precision for pricing fields
- Extraction comparison helper behaviour

No OpenAI API calls are made.
No network requests are made.
No invoice images are read.
"""

import json
from decimal import Decimal
from pathlib import Path

import pytest

from app.suppliers.breakthru.models import BreakthruInvoice, BreakthruLineItem


# ---------------------------------------------------------------------------
# Fixture path and inline reference table
# ---------------------------------------------------------------------------

FIXTURE_PATH = (
    Path(__file__).parent / "fixtures" / "breakthru_section_1_ground_truth.json"
)

# Verified values for all seven rows, used as pytest parametrize inputs.
# Source: visual inspection of section_1_test.jpg (1200x415 px).
VERIFIED_ROWS = [
    {
        "product_name": "99 Flavored Schnapps",
        "item_number": "9350625",
        "bottle_quantity": 120,
        "bottles_per_case": 120,
    },
    {
        "product_name": "Baileys Chocolate Espresso Martini",
        "item_number": "9795947",
        "bottle_quantity": 24,
        "bottles_per_case": 12,
    },
    {
        "product_name": "Banfi Chianti Classico",
        "item_number": "9008893",
        "bottle_quantity": 12,
        "bottles_per_case": 12,
    },
    {
        "product_name": "Banfi Chianti Classico Riserva",
        "item_number": "1783349",
        "bottle_quantity": 12,
        "bottles_per_case": 12,
    },
    {
        "product_name": "Banfi Chianti Superiore",
        "item_number": "9110002",
        "bottle_quantity": 12,
        "bottles_per_case": 12,
    },
    {
        "product_name": "Barr Hill Gin 90 Proof",
        "item_number": "9193269",
        "bottle_quantity": 24,
        "bottles_per_case": 6,
    },
    {
        "product_name": "Barr Hill Tom Cat Reserve Gin",
        "item_number": "9193270",
        "bottle_quantity": 12,
        "bottles_per_case": 6,
    },
]


# ---------------------------------------------------------------------------
# pytest fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def raw_fixture() -> dict:
    """Return the fixture JSON as a raw Python dict."""
    with FIXTURE_PATH.open(encoding="utf-8") as fh:
        return json.load(fh)


@pytest.fixture(scope="module")
def fixture_rows(raw_fixture) -> list:
    """Return the line_items list from the fixture."""
    return raw_fixture["line_items"]


@pytest.fixture(scope="module")
def parsed_invoice(raw_fixture) -> BreakthruInvoice:
    """
    Load the fixture into a BreakthruInvoice Pydantic model.

    Metadata keys (prefixed with '_') are stripped before passing
    to the model so Pydantic only sees recognised field names.
    """
    rows = [
        {k: v for k, v in row.items() if not k.startswith("_")}
        for row in raw_fixture["line_items"]
    ]
    return BreakthruInvoice(
        invoice_number=raw_fixture["_meta"]["invoice_number"],
        invoice_date=raw_fixture["_meta"]["invoice_date"],
        line_items=rows,
    )


# ---------------------------------------------------------------------------
# Extraction comparison helper
# ---------------------------------------------------------------------------


def _field_match(field: str, expected, actual) -> bool:
    """
    Compare one field value from the raw fixture JSON against
    the corresponding value from a Pydantic model instance.

    - Pricing / Decimal fields: compared via Decimal(str(...)) to avoid
      floating-point drift.
    - String fields (product_name, item_number): exact string equality.
    - Integer fields (bottle_quantity, bottles_per_case): direct equality.
    - None expected: handled by the caller.
    """
    if expected is None:
        return actual is None

    if actual is None:
        return False

    DECIMAL_FIELDS = {
        "unit_price",
        "unit_discount",
        "net_unit_price",
        "net_bottle_price",
        "net_sales",
        "case_quantity",
        "invoice_total",
    }

    if field in DECIMAL_FIELDS:
        try:
            return Decimal(str(expected)) == Decimal(str(actual))
        except Exception:
            return False

    if isinstance(expected, str):
        return str(actual) == expected

    return expected == actual


def compare_extraction_to_ground_truth(
    extracted: BreakthruInvoice,
    fixture: dict,
) -> dict:
    """
    Compare an extracted BreakthruInvoice against the verified ground-truth
    fixture.

    Rows are matched by item_number (order-independent). The helper detects:
    - Row count mismatches (extra or missing rows)
    - Duplicate item_numbers in the extracted result
    - item_numbers present in the fixture but absent from the extraction
    - item_numbers present in the extraction but absent from the fixture
    - Per-field value mismatches for all fields in each row's _verified_fields
    - Non-null values in fields marked 'verified_null'

    Fields not listed in _verified_fields are silently skipped.
    Fields with _null_field_status 'not_verified' are silently skipped.

    Returns:
        {
            "passed": bool,
            "fixture_row_count": int,
            "extracted_row_count": int,
            "failures": [str, ...],
            "rows": [
                {
                    "item_number": str,
                    "product_name": str,
                    "fields": {
                        field_name: {
                            "expected": ...,
                            "actual": str | None,
                            "match": bool,
                        },
                        ...
                    },
                },
                ...
            ],
        }
    """
    fixture_rows = fixture["line_items"]
    extracted_rows = extracted.line_items

    report: dict = {
        "fixture_row_count": len(fixture_rows),
        "extracted_row_count": len(extracted_rows),
        "rows": [],
        "failures": [],
    }

    # --- Build a lookup of extracted rows by item_number; detect duplicates ---
    extracted_by_item_number: dict = {}
    seen_item_numbers: set = set()
    duplicate_item_numbers: list = []

    for e_row in extracted_rows:
        num = e_row.item_number
        if num in seen_item_numbers:
            if num not in duplicate_item_numbers:
                duplicate_item_numbers.append(num)
        else:
            seen_item_numbers.add(num)
            extracted_by_item_number[num] = e_row

    # --- Row count ---
    if len(extracted_rows) != len(fixture_rows):
        report["failures"].append(
            f"Row count mismatch: fixture has {len(fixture_rows)} rows, "
            f"extraction returned {len(extracted_rows)}"
        )

    # --- Duplicates ---
    for num in duplicate_item_numbers:
        report["failures"].append(
            f"Duplicate item_number in extraction: {num!r}"
        )

    # --- Missing and unexpected item_numbers ---
    fixture_item_numbers = {row["item_number"] for row in fixture_rows}
    extracted_item_numbers = set(extracted_by_item_number.keys())

    missing = fixture_item_numbers - extracted_item_numbers
    unexpected = extracted_item_numbers - fixture_item_numbers

    for num in sorted(missing):
        report["failures"].append(
            f"item_number {num!r} is in the fixture but missing from extraction"
        )

    for num in sorted(unexpected):
        report["failures"].append(
            f"item_number {num!r} is in the extraction but not in the fixture"
        )

    # --- Per-row field comparison (fixture order, matched by item_number) ---
    for f_row in fixture_rows:
        item_num = f_row["item_number"]
        name = f_row.get("product_name", item_num)
        verified_fields = f_row.get("_verified_fields", [])
        null_status = f_row.get("_null_field_status", {})

        row_result: dict = {
            "item_number": item_num,
            "product_name": name,
            "fields": {},
        }

        e_row = extracted_by_item_number.get(item_num)

        if e_row is None:
            # Already captured as a missing item_number failure above.
            row_result["fields"]["_row"] = {
                "match": False,
                "reason": "item_number missing from extraction",
            }
            report["rows"].append(row_result)
            continue

        for field in verified_fields:
            expected = f_row.get(field)
            actual = getattr(e_row, field, None)

            if expected is None:
                # Treat as a required null for rule-enforced or visually
                # confirmed blank fields. 'not_verified' nulls are skipped
                # so they never cause failures.
                status = null_status.get(field, "not_verified")
                if status in ("rule_based_null", "verified_null"):
                    match = actual is None
                else:
                    match = True
            else:
                match = _field_match(field, expected, actual)

            row_result["fields"][field] = {
                "expected": expected,
                "actual": str(actual) if actual is not None else None,
                "match": match,
            }

            if not match:
                report["failures"].append(
                    f"Row ({name}).{field}: "
                    f"expected {expected!r}, got {actual!r}"
                )

        report["rows"].append(row_result)

    report["passed"] = len(report["failures"]) == 0
    return report


# ===========================================================================
# Group 1 — Fixture integrity
# ===========================================================================


class TestFixtureIntegrity:
    """The fixture file loads cleanly and contains the expected structure."""

    def test_fixture_loads_and_validates(self, parsed_invoice):
        """Fixture parses into a BreakthruInvoice with no Pydantic errors."""
        assert isinstance(parsed_invoice, BreakthruInvoice)

    def test_fixture_has_seven_rows(self, fixture_rows):
        assert len(fixture_rows) == 7

    def test_all_product_names_are_non_empty_strings(self, fixture_rows):
        for row in fixture_rows:
            assert isinstance(row["product_name"], str)
            assert len(row["product_name"].strip()) > 0

    def test_meta_section_contains_expected_invoice_number(self, raw_fixture):
        assert raw_fixture["_meta"]["invoice_number"] == "129760505"

    def test_meta_section_contains_expected_invoice_date(self, raw_fixture):
        assert raw_fixture["_meta"]["invoice_date"] == "11/12/2026"

    def test_every_row_has_verified_fields_list(self, fixture_rows):
        for i, row in enumerate(fixture_rows):
            assert "_verified_fields" in row, (
                f"Row {i} is missing '_verified_fields'"
            )
            assert isinstance(row["_verified_fields"], list)
            assert len(row["_verified_fields"]) > 0

    def test_every_row_has_null_field_status(self, fixture_rows):
        for i, row in enumerate(fixture_rows):
            assert "_null_field_status" in row, (
                f"Row {i} is missing '_null_field_status'"
            )


# ===========================================================================
# Group 2 — Column mapping
# ===========================================================================


class TestColumnMapping:
    """
    Verify that invoice columns are mapped to the correct model fields.

    Key rules from the project specification:
    - Pieces column → item_number  (supplier ID, NOT a quantity)
    - Item column   → upc_or_barcode
    - Btls column   → bottle_quantity
    - BPC column    → bottles_per_case
    - Cases column  → case_quantity  (null in this sample; handwritten excluded)
    """

    def test_item_numbers_are_strings_not_integers(self, fixture_rows):
        """
        item_number maps to the Pieces column, which holds a supplier product
        ID. It must be stored as a string, never coerced to an integer.
        """
        for row in fixture_rows:
            value = row["item_number"]
            assert isinstance(value, str), (
                f"{row['product_name']!r}: item_number must be str, "
                f"got {type(value).__name__} ({value!r})"
            )

    def test_case_quantity_is_null_for_all_rows(self, fixture_rows):
        """
        case_quantity is null for all seven rows.
        Handwritten circled annotations are excluded per project rules.
        Visual confirmation of the printed Cases column is pending.
        """
        for row in fixture_rows:
            assert row["case_quantity"] is None, (
                f"{row['product_name']!r}: case_quantity must be null"
            )

    def test_case_quantity_has_rule_based_null_status_for_all_rows(
        self, fixture_rows
    ):
        """
        case_quantity must carry status 'rule_based_null' in every row.

        This status means the field is null because handwritten annotations
        are excluded by extraction rule, NOT because the printed Cases column
        was visually confirmed blank. The comparison helper treats any
        non-null extracted case_quantity as a failure.
        """
        for row in fixture_rows:
            status = row.get("_null_field_status", {}).get("case_quantity")
            assert status == "rule_based_null", (
                f"{row['product_name']!r}: case_quantity status should be "
                f"'rule_based_null', got {status!r}"
            )

    def test_upc_is_null_for_all_rows(self, fixture_rows):
        """UPC digits have not been visually verified against the invoice."""
        for row in fixture_rows:
            assert row["upc_or_barcode"] is None

    def test_item_size_is_null_for_all_rows(self, fixture_rows):
        """item_size has not been visually verified."""
        for row in fixture_rows:
            assert row["item_size"] is None

    def test_upc_and_item_size_have_not_verified_status(self, fixture_rows):
        """
        upc_or_barcode and item_size carry 'not_verified' status so the
        comparison helper skips them and never raises false failures.
        """
        for row in fixture_rows:
            ns = row.get("_null_field_status", {})
            assert ns.get("upc_or_barcode") == "not_verified", (
                f"{row['product_name']!r}: upc_or_barcode status wrong"
            )
            assert ns.get("item_size") == "not_verified", (
                f"{row['product_name']!r}: item_size status wrong"
            )


# ===========================================================================
# Group 3 — Verified values (parametrized per row)
# ===========================================================================


class TestVerifiedValues:
    """
    Assert exact expected values for every verified field across all seven
    rows. Each test is parametrized so failures name the specific product.
    """

    @pytest.mark.parametrize("row_data", VERIFIED_ROWS, ids=[r["product_name"] for r in VERIFIED_ROWS])
    def test_verified_item_numbers(self, fixture_rows, row_data):
        name = row_data["product_name"]
        expected = row_data["item_number"]
        row = next(r for r in fixture_rows if r["product_name"] == name)
        assert row["item_number"] == expected, (
            f"{name}: expected item_number {expected!r}, "
            f"got {row['item_number']!r}"
        )

    @pytest.mark.parametrize("row_data", VERIFIED_ROWS, ids=[r["product_name"] for r in VERIFIED_ROWS])
    def test_verified_bottle_quantities(self, fixture_rows, row_data):
        name = row_data["product_name"]
        expected = row_data["bottle_quantity"]
        row = next(r for r in fixture_rows if r["product_name"] == name)
        assert row["bottle_quantity"] == expected, (
            f"{name}: expected bottle_quantity {expected}, "
            f"got {row['bottle_quantity']}"
        )

    @pytest.mark.parametrize("row_data", VERIFIED_ROWS, ids=[r["product_name"] for r in VERIFIED_ROWS])
    def test_verified_bottles_per_case(self, fixture_rows, row_data):
        name = row_data["product_name"]
        expected = row_data["bottles_per_case"]
        row = next(r for r in fixture_rows if r["product_name"] == name)
        assert row["bottles_per_case"] == expected, (
            f"{name}: expected bottles_per_case {expected}, "
            f"got {row['bottles_per_case']}"
        )

    def test_baileys_pricing_fields(self, fixture_rows):
        row = next(
            r for r in fixture_rows if "Baileys" in r["product_name"]
        )
        assert row["unit_price"] == "106.56"
        assert row["unit_discount"] == "20.27"
        assert row["net_unit_price"] == "86.29"
        assert row["net_bottle_price"] == "7.19"
        assert row["net_sales"] == "172.58"

    def test_banfi_riserva_pricing_fields(self, fixture_rows):
        row = next(
            r for r in fixture_rows if "Riserva" in r["product_name"]
        )
        assert row["unit_price"] == "192.00"
        assert row["unit_discount"] == "24.00"
        assert row["net_unit_price"] == "168.00"
        assert row["net_bottle_price"] == "14.00"
        assert row["net_sales"] == "168.00"

    def test_baileys_pricing_in_verified_fields(self, fixture_rows):
        """Confirm all five pricing fields are listed as verified for Baileys."""
        row = next(
            r for r in fixture_rows if "Baileys" in r["product_name"]
        )
        for field in [
            "unit_price", "unit_discount", "net_unit_price",
            "net_bottle_price", "net_sales",
        ]:
            assert field in row["_verified_fields"], (
                f"Baileys: {field} missing from _verified_fields"
            )

    def test_banfi_riserva_pricing_in_verified_fields(self, fixture_rows):
        """Confirm all five pricing fields are listed as verified for Banfi Riserva."""
        row = next(
            r for r in fixture_rows if "Riserva" in r["product_name"]
        )
        for field in [
            "unit_price", "unit_discount", "net_unit_price",
            "net_bottle_price", "net_sales",
        ]:
            assert field in row["_verified_fields"], (
                f"Banfi Riserva: {field} missing from _verified_fields"
            )

    def test_unverified_rows_have_null_pricing(self, fixture_rows):
        """The five rows without verified pricing must have null for all pricing fields."""
        PRICING = [
            "unit_price", "unit_discount", "net_unit_price",
            "net_bottle_price", "net_sales",
        ]
        unverified_names = {
            "99 Flavored Schnapps",
            "Banfi Chianti Classico",
            "Banfi Chianti Superiore",
            "Barr Hill Gin 90 Proof",
            "Barr Hill Tom Cat Reserve Gin",
        }
        for row in fixture_rows:
            if row["product_name"] in unverified_names:
                for field in PRICING:
                    assert row[field] is None, (
                        f"{row['product_name']}: {field} should be null "
                        f"(not yet verified), got {row[field]!r}"
                    )


# ===========================================================================
# Group 4 — Decimal precision
# ===========================================================================


class TestDecimalPrecision:
    """
    After Pydantic parsing, pricing fields must be strings whose values are
    Decimal-compatible numeric strings (e.g. "106.56").

    Fields are stored as Optional[str] in the model so that the OpenAI strict
    structured-output schema contains only clean anyOf[string, null] entries
    with no unsupported pattern constraints. Decimal conversion for exact
    arithmetic is performed in the application layer via Decimal(str(value)).
    """

    def test_pricing_fields_are_strings_not_floats(self, parsed_invoice):
        PRICING_FIELDS = [
            "unit_price",
            "unit_discount",
            "net_unit_price",
            "net_bottle_price",
            "net_sales",
        ]
        for item in parsed_invoice.line_items:
            for field in PRICING_FIELDS:
                value = getattr(item, field)
                if value is not None:
                    assert isinstance(value, str), (
                        f"{item.product_name}.{field}: "
                        f"expected str, got {type(value).__name__}"
                    )
                    assert not isinstance(value, float), (
                        f"{item.product_name}.{field}: must not be float"
                    )

    def test_baileys_exact_decimal_values(self, parsed_invoice):
        baileys = next(
            i for i in parsed_invoice.line_items
            if "Baileys" in i.product_name
        )
        assert baileys.unit_price == "106.56"
        assert baileys.unit_discount == "20.27"
        assert baileys.net_unit_price == "86.29"
        assert baileys.net_bottle_price == "7.19"
        assert baileys.net_sales == "172.58"

    def test_banfi_riserva_exact_decimal_values(self, parsed_invoice):
        riserva = next(
            i for i in parsed_invoice.line_items
            if "Riserva" in i.product_name
        )
        assert riserva.unit_price == "192.00"
        assert riserva.unit_discount == "24.00"
        assert riserva.net_unit_price == "168.00"
        assert riserva.net_bottle_price == "14.00"
        assert riserva.net_sales == "168.00"

    def test_null_pricing_fields_remain_none_after_pydantic_parsing(
        self, parsed_invoice
    ):
        """Null pricing values must stay None, not become 0 or 0.0."""
        PRICING_FIELDS = [
            "unit_price", "unit_discount", "net_unit_price",
            "net_bottle_price", "net_sales",
        ]
        unverified_names = {
            "99 Flavored Schnapps",
            "Banfi Chianti Classico",
            "Banfi Chianti Superiore",
            "Barr Hill Gin 90 Proof",
            "Barr Hill Tom Cat Reserve Gin",
        }
        for item in parsed_invoice.line_items:
            if item.product_name in unverified_names:
                for field in PRICING_FIELDS:
                    value = getattr(item, field)
                    assert value is None, (
                        f"{item.product_name}.{field}: "
                        f"expected None, got {value!r}"
                    )


# ===========================================================================
# Group 5 — Extraction comparison helper
# ===========================================================================


class TestExtractionComparisonHelper:
    """
    Verify that compare_extraction_to_ground_truth() correctly detects
    failures for the specific error patterns observed in production.

    All BreakthruInvoice objects are constructed directly from known values.
    No OpenAI API calls are made.
    """

    @pytest.fixture
    def perfect_extraction(self, raw_fixture) -> BreakthruInvoice:
        """
        A BreakthruInvoice built directly from the fixture values.
        Every verified field exactly matches the ground truth.
        """
        rows = [
            {k: v for k, v in row.items() if not k.startswith("_")}
            for row in raw_fixture["line_items"]
        ]
        return BreakthruInvoice(
            invoice_number=raw_fixture["_meta"]["invoice_number"],
            invoice_date=raw_fixture["_meta"]["invoice_date"],
            line_items=rows,
        )

    def test_compare_extraction_perfect_match_passes(
        self, perfect_extraction, raw_fixture
    ):
        """An extraction that matches all verified fields must report passed=True."""
        report = compare_extraction_to_ground_truth(
            perfect_extraction, raw_fixture
        )
        assert report["passed"], (
            "Perfect extraction should produce zero failures.\n"
            "Failures:\n" + "\n".join(report["failures"])
        )
        assert report["failures"] == []

    def test_compare_extraction_perfect_match_covers_all_rows(
        self, perfect_extraction, raw_fixture
    ):
        report = compare_extraction_to_ground_truth(
            perfect_extraction, raw_fixture
        )
        assert report["fixture_row_count"] == 7
        assert report["extracted_row_count"] == 7
        assert len(report["rows"]) == 7

    def test_compare_extraction_btls_bpc_swap_detected(self, raw_fixture):
        """
        Swapping bottle_quantity and bottles_per_case on the Baileys row
        (fixture: bottle_quantity=24, bottles_per_case=12)
        must be reported as failures on both fields.

        This is the most common known model confusion.
        """
        rows = [
            {k: v for k, v in row.items() if not k.startswith("_")}
            for row in raw_fixture["line_items"]
        ]
        # Row index 1 is Baileys; inject the swap
        rows[1]["bottle_quantity"] = 12   # was 24
        rows[1]["bottles_per_case"] = 24  # was 12

        swapped = BreakthruInvoice(line_items=rows)
        report = compare_extraction_to_ground_truth(swapped, raw_fixture)

        assert not report["passed"]

        baileys_fields = report["rows"][1]["fields"]
        assert not baileys_fields["bottle_quantity"]["match"], (
            "Swapped bottle_quantity (12 instead of 24) should be detected"
        )
        assert not baileys_fields["bottles_per_case"]["match"], (
            "Swapped bottles_per_case (24 instead of 12) should be detected"
        )

    def test_compare_extraction_btls_bpc_swap_does_not_affect_other_rows(
        self, raw_fixture
    ):
        """
        A swap error on the Baileys row must not create false failures
        on other rows.
        """
        rows = [
            {k: v for k, v in row.items() if not k.startswith("_")}
            for row in raw_fixture["line_items"]
        ]
        rows[1]["bottle_quantity"] = 12
        rows[1]["bottles_per_case"] = 24

        swapped = BreakthruInvoice(line_items=rows)
        report = compare_extraction_to_ground_truth(swapped, raw_fixture)

        for row_result in report["rows"]:
            if row_result["product_name"] == "Baileys Chocolate Espresso Martini":
                continue
            for field, outcome in row_result["fields"].items():
                assert outcome["match"], (
                    f"Unexpected failure on {row_result['product_name']}.{field} "
                    f"when only Baileys was swapped"
                )

    def test_compare_extraction_hallucinated_case_quantity_detected(
        self, raw_fixture
    ):
        """
        A model returning case_quantity=1 for the 99 Flavored Schnapps row
        must be flagged as a failure.

        case_quantity is marked 'verified_null' for all rows, so any non-null
        value is an extraction error.
        """
        rows = [
            {k: v for k, v in row.items() if not k.startswith("_")}
            for row in raw_fixture["line_items"]
        ]
        # Inject the known hallucination pattern
        rows[0]["case_quantity"] = "1"

        hallucinated = BreakthruInvoice(line_items=rows)
        report = compare_extraction_to_ground_truth(hallucinated, raw_fixture)

        assert not report["passed"]

        snaps_fields = report["rows"][0]["fields"]
        assert "case_quantity" in snaps_fields, (
            "case_quantity must appear in comparison results for row 0"
        )
        assert not snaps_fields["case_quantity"]["match"], (
            "Hallucinated case_quantity=1 should be detected for "
            "99 Flavored Schnapps"
        )

    def test_compare_extraction_unverified_fields_do_not_cause_failures(
        self, raw_fixture
    ):
        """
        Fields not in _verified_fields (upc_or_barcode, item_size, and
        unverified pricing rows) must be ignored by the helper even when
        the extractor returns unexpected values.
        """
        rows = [
            {k: v for k, v in row.items() if not k.startswith("_")}
            for row in raw_fixture["line_items"]
        ]
        # Inject arbitrary values into unverified fields for all rows
        for row in rows:
            row["upc_or_barcode"] = "000000000000"
            row["item_size"] = "750ML"

        # Also set unverified pricing on the five rows without verified pricing
        for i in [0, 2, 4, 5, 6]:
            rows[i]["unit_price"] = "99.99"

        injected = BreakthruInvoice(line_items=rows)
        report = compare_extraction_to_ground_truth(injected, raw_fixture)

        assert report["passed"], (
            "Unverified fields should be ignored. "
            "Failures:\n" + "\n".join(report["failures"])
        )

    def test_compare_extraction_missing_row_detected(self, raw_fixture):
        """
        An extraction that returns fewer rows than the fixture must report
        failures for the missing rows.
        """
        rows = [
            {k: v for k, v in row.items() if not k.startswith("_")}
            for row in raw_fixture["line_items"]
        ]
        # Drop the last two rows to simulate a partial extraction
        truncated = BreakthruInvoice(line_items=rows[:5])
        report = compare_extraction_to_ground_truth(truncated, raw_fixture)

        assert not report["passed"]
        assert report["extracted_row_count"] == 5
        assert any("missing" in f for f in report["failures"])

    def test_compare_extraction_extra_row_detected(self, raw_fixture):
        """
        An extraction returning more rows than the fixture (8 instead of 7)
        must fail. The failure must report the row count mismatch and name
        the unexpected item_number.
        """
        rows = [
            {k: v for k, v in row.items() if not k.startswith("_")}
            for row in raw_fixture["line_items"]
        ]
        # Append a spurious extra row with an item_number not in the fixture
        rows.append({
            "product_name": "Spurious Extra Product",
            "item_number": "0000001",
            "upc_or_barcode": None,
            "item_size": None,
            "bottles_per_case": 6,
            "case_quantity": None,
            "bottle_quantity": 12,
            "unit_price": None,
            "unit_discount": None,
            "net_unit_price": None,
            "net_bottle_price": None,
            "net_sales": None,
        })

        over_extracted = BreakthruInvoice(line_items=rows)
        report = compare_extraction_to_ground_truth(over_extracted, raw_fixture)

        assert not report["passed"]
        assert report["extracted_row_count"] == 8
        assert report["fixture_row_count"] == 7

        assert any(
            "Row count mismatch" in f and "8" in f and "7" in f
            for f in report["failures"]
        ), (
            "Expected a row count mismatch failure mentioning 8 and 7.\n"
            "Failures: " + str(report["failures"])
        )

        assert any(
            "0000001" in f and "not in the fixture" in f
            for f in report["failures"]
        ), (
            "Expected an unexpected item_number failure for '0000001'.\n"
            "Failures: " + str(report["failures"])
        )

    def test_compare_extraction_one_missing_row_detected(self, raw_fixture):
        """
        An extraction missing exactly one product row must fail and name
        the missing item_number.
        """
        rows = [
            {k: v for k, v in row.items() if not k.startswith("_")}
            for row in raw_fixture["line_items"]
        ]
        # Drop Barr Hill Gin 90 Proof (item_number "9193269")
        rows = [r for r in rows if r["item_number"] != "9193269"]

        missing_one = BreakthruInvoice(line_items=rows)
        report = compare_extraction_to_ground_truth(missing_one, raw_fixture)

        assert not report["passed"]
        assert report["extracted_row_count"] == 6

        assert any(
            "9193269" in f and "missing" in f
            for f in report["failures"]
        ), (
            "Expected a missing item_number failure for '9193269'.\n"
            "Failures: " + str(report["failures"])
        )

    def test_compare_extraction_different_order_passes(self, raw_fixture):
        """
        An extraction returning all seven correct rows in reversed order must
        pass. The comparison helper matches by item_number, not list position.
        """
        rows = [
            {k: v for k, v in row.items() if not k.startswith("_")}
            for row in raw_fixture["line_items"]
        ]
        reordered = BreakthruInvoice(line_items=list(reversed(rows)))
        report = compare_extraction_to_ground_truth(reordered, raw_fixture)

        assert report["passed"], (
            "Correctly extracted rows in a different order should pass.\n"
            "Failures:\n" + "\n".join(report["failures"])
        )
        assert report["failures"] == []

    def test_compare_extraction_duplicate_item_number_detected(
        self, raw_fixture
    ):
        """
        An extraction where two rows share the same item_number must fail.
        The duplicate item_number must be named, and the item_number that was
        displaced must be reported as missing.
        """
        rows = [
            {k: v for k, v in row.items() if not k.startswith("_")}
            for row in raw_fixture["line_items"]
        ]
        # Replace Barr Hill Tom Cat Reserve Gin (index 6, item_number
        # "9193270") with a second copy of 99 Flavored Schnapps ("9350625").
        rows[6] = dict(rows[0])

        duplicate = BreakthruInvoice(line_items=rows)
        report = compare_extraction_to_ground_truth(duplicate, raw_fixture)

        assert not report["passed"]

        assert any(
            "9350625" in f and "Duplicate" in f
            for f in report["failures"]
        ), (
            "Expected a duplicate item_number failure for '9350625'.\n"
            "Failures: " + str(report["failures"])
        )

        assert any(
            "9193270" in f and "missing" in f
            for f in report["failures"]
        ), (
            "Expected a missing item_number failure for '9193270'.\n"
            "Failures: " + str(report["failures"])
        )

    def test_compare_extraction_unexpected_item_number_detected(
        self, raw_fixture
    ):
        """
        An extraction containing a row with an item_number not present in
        the fixture must fail. Both the unexpected item_number and the
        displaced missing item_number must be reported.
        """
        rows = [
            {k: v for k, v in row.items() if not k.startswith("_")}
            for row in raw_fixture["line_items"]
        ]
        # Replace Barr Hill Gin 90 Proof (index 5, item_number "9193269")
        # with a row carrying an entirely unknown item_number.
        rows[5] = dict(rows[5])
        rows[5]["item_number"] = "9999999"
        rows[5]["product_name"] = "Unknown Product"

        unexpected = BreakthruInvoice(line_items=rows)
        report = compare_extraction_to_ground_truth(unexpected, raw_fixture)

        assert not report["passed"]

        assert any(
            "9999999" in f and "not in the fixture" in f
            for f in report["failures"]
        ), (
            "Expected an unexpected item_number failure for '9999999'.\n"
            "Failures: " + str(report["failures"])
        )

        assert any(
            "9193269" in f and "missing" in f
            for f in report["failures"]
        ), (
            "Expected a missing item_number failure for '9193269'.\n"
            "Failures: " + str(report["failures"])
        )
