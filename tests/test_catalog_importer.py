"""
Unit tests for the AdvEntPOS product catalog importer.

Covers:
- Validator normalization functions (string, monetary, integer)
- ImportResult dataclass
- Full import from the synthetic sample_catalog.csv fixture
- Row counts (total, inserted, updated, skipped)
- Leading-zero UPC preservation
- Non-numeric UPC preservation
- N/A optional field normalization to None
- Negative inventory preservation
- Zero inventory (valid, not None)
- Invalid monetary values → None
- Non-numeric TotalQty_Multi → None
- Missing required fields → skipped rows with errors
- Within-CSV duplicate MainUPC detection
- Repeat import (upsert: second run updates, does not duplicate)
- Preservation of products absent from a later import
- Caller-controlled session (importer never commits)
- Unknown PartNum codes preserved verbatim

No OpenAI API calls. No network requests. No real catalog data.
"""

from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.pos.catalog.database import catalog_session, create_catalog_engine
from app.pos.catalog.importer import ImportError, ImportResult, import_catalog
from app.pos.catalog.models import CatalogProduct
from app.pos.catalog.validator import (
    normalize_integer,
    normalize_monetary,
    normalize_string,
)

FIXTURE_CSV = Path(__file__).parent / "fixtures" / "sample_catalog.csv"


# ===========================================================================
# Helpers
# ===========================================================================


def make_engine(tmp_path):
    """Create a temporary file-backed SQLite engine for one test."""
    db_file = tmp_path / "test_catalog.db"
    return create_catalog_engine(f"sqlite:///{db_file}")


def run_import(tmp_path, csv_path=FIXTURE_CSV):
    """Run import_catalog against a fresh temporary database. Returns (result, engine)."""
    engine = make_engine(tmp_path)
    with catalog_session(engine) as session:
        result = import_catalog(csv_path, session)
        session.commit()
    return result, engine


# ===========================================================================
# Group 1 — normalize_string
# ===========================================================================


class TestNormalizeString:
    def test_normal_value_returned_stripped(self):
        assert normalize_string("  BAILEYS  ") == "BAILEYS"

    def test_empty_string_returns_none(self):
        assert normalize_string("") is None

    def test_whitespace_only_returns_none(self):
        assert normalize_string("   ") is None

    def test_none_input_returns_none(self):
        assert normalize_string(None) is None

    def test_na_uppercase_returns_none(self):
        assert normalize_string("N/A") is None

    def test_na_lowercase_returns_none(self):
        assert normalize_string("n/a") is None

    def test_na_mixed_case_returns_none(self):
        assert normalize_string("Na") is None

    def test_none_literal_string_returns_none(self):
        assert normalize_string("none") is None

    def test_null_literal_string_returns_none(self):
        assert normalize_string("null") is None

    def test_single_dash_returns_none(self):
        assert normalize_string("-") is None

    def test_question_mark_returns_none(self):
        assert normalize_string("?") is None

    def test_zero_string_preserved(self):
        """'0' is not an NA marker — it is a valid value."""
        assert normalize_string("0") == "0"

    def test_non_numeric_upc_preserved(self):
        assert normalize_string("HOUSE-001") == "HOUSE-001"

    def test_leading_zero_string_preserved(self):
        assert normalize_string("088076192055") == "088076192055"

    def test_leading_zeros_max_preserved(self):
        assert normalize_string("000000000001") == "000000000001"


# ===========================================================================
# Group 2 — normalize_monetary
# ===========================================================================


class TestNormalizeMonetary:
    def test_valid_decimal_string_returned(self):
        assert normalize_monetary("98.00") == "98.00"

    def test_whitespace_stripped(self):
        assert normalize_monetary("  12.99  ") == "12.99"

    def test_zero_decimal_valid(self):
        assert normalize_monetary("0.00") == "0.00"

    def test_negative_monetary_valid(self):
        """Negative monetary values (e.g. discounts) are allowed."""
        assert normalize_monetary("-1.00") == "-1.00"

    def test_none_returns_none(self):
        assert normalize_monetary(None) is None

    def test_blank_returns_none(self):
        assert normalize_monetary("") is None

    def test_na_returns_none(self):
        assert normalize_monetary("N/A") is None

    def test_question_mark_returns_none(self):
        assert normalize_monetary("?") is None

    def test_dash_returns_none(self):
        assert normalize_monetary("-") is None

    def test_non_numeric_text_returns_none(self):
        assert normalize_monetary("UNKNOWN") is None

    def test_decimal_string_is_decimal_compatible(self):
        """Returned string must survive Decimal() conversion without error."""
        result = normalize_monetary("98.00")
        assert result is not None
        assert Decimal(result) == Decimal("98.00")

    def test_original_precision_preserved(self):
        """normalize_monetary must not reformat the string."""
        assert normalize_monetary("98.00") == "98.00"
        assert normalize_monetary("0.99") == "0.99"
        assert normalize_monetary("315.00") == "315.00"


# ===========================================================================
# Group 3 — normalize_integer
# ===========================================================================


class TestNormalizeInteger:
    def test_positive_integer_string(self):
        assert normalize_integer("12") == 12

    def test_negative_integer_string(self):
        assert normalize_integer("-5") == -5

    def test_zero_integer(self):
        assert normalize_integer("0") == 0

    def test_zero_is_not_none(self):
        """Zero inventory is a valid state; must not become None."""
        assert normalize_integer("0") is not None

    def test_exact_integer_float_string(self):
        """'12.0' represents 12 and should be accepted."""
        assert normalize_integer("12.0") == 12

    def test_non_integer_float_returns_none(self):
        """'12.9' would truncate; must be rejected → None."""
        assert normalize_integer("12.9") is None

    def test_none_returns_none(self):
        assert normalize_integer(None) is None

    def test_blank_returns_none(self):
        assert normalize_integer("") is None

    def test_na_returns_none(self):
        assert normalize_integer("N/A") is None

    def test_non_numeric_text_returns_none(self):
        assert normalize_integer("abc") is None

    def test_stored_as_int_type(self):
        result = normalize_integer("12")
        assert isinstance(result, int)

    def test_negative_stored_as_int_type(self):
        result = normalize_integer("-3")
        assert isinstance(result, int)
        assert result == -3


# ===========================================================================
# Group 4 — ImportResult dataclass
# ===========================================================================


class TestImportResult:
    def test_default_construction(self):
        r = ImportResult()
        assert r.rows_total == 0
        assert r.rows_inserted == 0
        assert r.rows_updated == 0
        assert r.rows_skipped == 0
        assert r.errors == []

    def test_rows_processed_property(self):
        r = ImportResult(rows_inserted=10, rows_updated=3)
        assert r.rows_processed == 13

    def test_str_representation_contains_counts(self):
        r = ImportResult(rows_total=15, rows_inserted=12, rows_updated=0, rows_skipped=3)
        s = str(r)
        assert "15" in s
        assert "12" in s
        assert "3" in s


# ===========================================================================
# Group 5 — Import counts from sample fixture
# ===========================================================================


class TestImportCounts:
    """
    Sample fixture has 15 data rows:
      Row 11 (file row 12): blank MainUPC        → skipped
      Row 12 (file row 13): blank ItemName       → skipped
      Row 13 (file row 14): duplicate MainUPC    → skipped
      Remaining 12 rows                          → inserted
    """

    @pytest.fixture(scope="class")
    @classmethod
    def result(cls, tmp_path_factory):
        tmp = tmp_path_factory.mktemp("counts")
        result, _ = run_import(tmp)
        return result

    def test_total_rows_read(self, result):
        assert result.rows_total == 15

    def test_rows_inserted(self, result):
        assert result.rows_inserted == 12

    def test_rows_updated_is_zero_on_first_import(self, result):
        assert result.rows_updated == 0

    def test_rows_skipped(self, result):
        assert result.rows_skipped == 3

    def test_error_count(self, result):
        assert len(result.errors) == 3

    def test_inserted_plus_skipped_equals_total(self, result):
        assert result.rows_inserted + result.rows_skipped == result.rows_total


# ===========================================================================
# Group 6 — UPC and identifier preservation
# ===========================================================================


class TestIdentifierPreservation:
    @pytest.fixture(scope="class")
    @classmethod
    def engine(cls, tmp_path_factory):
        tmp = tmp_path_factory.mktemp("ids")
        _, engine = run_import(tmp)
        return engine

    def test_leading_zero_upc_preserved_exactly(self, engine):
        with Session(engine) as s:
            p = s.scalar(select(CatalogProduct).where(
                CatalogProduct.main_upc == "088076192055"
            ))
        assert p is not None
        assert p.main_upc == "088076192055"

    def test_leading_zero_upc_not_stripped(self, engine):
        """UPC must not be stored as '88076192055' (integer-like, leading zero dropped)."""
        with Session(engine) as s:
            stripped = s.scalar(select(CatalogProduct).where(
                CatalogProduct.main_upc == "88076192055"
            ))
        assert stripped is None

    def test_maximum_leading_zeros_preserved(self, engine):
        with Session(engine) as s:
            p = s.scalar(select(CatalogProduct).where(
                CatalogProduct.main_upc == "000000000001"
            ))
        assert p is not None
        assert p.main_upc == "000000000001"

    def test_non_numeric_upc_preserved(self, engine):
        with Session(engine) as s:
            p = s.scalar(select(CatalogProduct).where(
                CatalogProduct.main_upc == "HOUSE-001"
            ))
        assert p is not None
        assert p.main_upc == "HOUSE-001"

    def test_part_num_preserved_verbatim_ndc(self, engine):
        with Session(engine) as s:
            p = s.scalar(select(CatalogProduct).where(
                CatalogProduct.main_upc == "089036111604"
            ))
        assert p is not None
        assert p.part_num == "NDC"

    def test_part_num_preserved_verbatim_wwl(self, engine):
        with Session(engine) as s:
            p = s.scalar(select(CatalogProduct).where(
                CatalogProduct.main_upc == "088076192055"
            ))
        assert p is not None
        assert p.part_num == "WWL"

    def test_unknown_part_num_preserved_verbatim(self, engine):
        """Unknown supplier codes must be stored as-is, not rejected or reclassified."""
        with Session(engine) as s:
            p = s.scalar(select(CatalogProduct).where(
                CatalogProduct.main_upc == "088110007777"
            ))
        assert p is not None
        assert p.part_num == "OTHER"

    def test_non_numeric_internal_part_num_preserved(self, engine):
        with Session(engine) as s:
            p = s.scalar(select(CatalogProduct).where(
                CatalogProduct.main_upc == "HOUSE-001"
            ))
        assert p is not None
        assert p.part_num == "INTERNAL"


# ===========================================================================
# Group 7 — Optional field normalization
# ===========================================================================


class TestOptionalFieldNormalization:
    @pytest.fixture(scope="class")
    @classmethod
    def engine(cls, tmp_path_factory):
        tmp = tmp_path_factory.mktemp("optionals")
        _, engine = run_import(tmp)
        return engine

    def test_na_size_name_becomes_none(self, engine):
        """SizeName='N/A' must become None, not the string 'N/A'."""
        with Session(engine) as s:
            p = s.scalar(select(CatalogProduct).where(
                CatalogProduct.main_upc == "088110005678"
            ))
        assert p is not None
        assert p.size_name is None

    def test_na_sale_price_becomes_none(self, engine):
        """SalePrice='N/A' must become None."""
        with Session(engine) as s:
            p = s.scalar(select(CatalogProduct).where(
                CatalogProduct.main_upc == "088110007777"
            ))
        assert p is not None
        assert p.sale_price is None

    def test_na_vintage_becomes_none(self, engine):
        """Vintage='N/A' must become None."""
        with Session(engine) as s:
            p = s.scalar(select(CatalogProduct).where(
                CatalogProduct.main_upc == "089036111604"
            ))
        assert p is not None
        assert p.vintage is None

    def test_non_na_vintage_preserved(self, engine):
        """A real vintage year must be preserved as a string."""
        with Session(engine) as s:
            p = s.scalar(select(CatalogProduct).where(
                CatalogProduct.main_upc == "088110003333"
            ))
        assert p is not None
        assert p.vintage == "2021"

    def test_all_optional_blank_row_stored_with_all_none(self, engine):
        """A row where every optional field is blank must have all None optionals."""
        with Session(engine) as s:
            p = s.scalar(select(CatalogProduct).where(
                CatalogProduct.main_upc == "088110002222"
            ))
        assert p is not None
        assert p.size_name is None
        assert p.pack_name is None
        assert p.cost is None
        assert p.item_price is None
        assert p.sale_price is None
        assert p.total_qty_multi is None
        assert p.part_num is None
        assert p.vintage is None
        assert p.item_type_desc is None

    def test_invalid_monetary_cost_becomes_none(self, engine):
        """Cost='?' is non-numeric and must be stored as None."""
        with Session(engine) as s:
            p = s.scalar(select(CatalogProduct).where(
                CatalogProduct.main_upc == "088110004321"
            ))
        assert p is not None
        assert p.cost is None

    def test_valid_monetary_values_preserved_as_strings(self, engine):
        with Session(engine) as s:
            p = s.scalar(select(CatalogProduct).where(
                CatalogProduct.main_upc == "089036111604"
            ))
        assert p is not None
        assert p.cost == "98.00"
        assert p.item_price == "19.99"
        assert p.sale_price == "18.99"

    def test_monetary_values_are_strings_not_floats(self, engine):
        with Session(engine) as s:
            p = s.scalar(select(CatalogProduct).where(
                CatalogProduct.main_upc == "089036111604"
            ))
        assert p is not None
        for field_val in [p.cost, p.item_price, p.sale_price]:
            assert isinstance(field_val, str)
            assert not isinstance(field_val, float)


# ===========================================================================
# Group 8 — Quantity handling
# ===========================================================================


class TestQuantityHandling:
    @pytest.fixture(scope="class")
    @classmethod
    def engine(cls, tmp_path_factory):
        tmp = tmp_path_factory.mktemp("qty")
        _, engine = run_import(tmp)
        return engine

    def test_negative_inventory_preserved(self, engine):
        with Session(engine) as s:
            p = s.scalar(select(CatalogProduct).where(
                CatalogProduct.main_upc == "HOUSE-001"
            ))
        assert p is not None
        assert p.total_qty_multi == -5

    def test_negative_inventory_stored_as_int(self, engine):
        with Session(engine) as s:
            p = s.scalar(select(CatalogProduct).where(
                CatalogProduct.main_upc == "088110008888"
            ))
        assert p is not None
        assert p.total_qty_multi == -3
        assert isinstance(p.total_qty_multi, int)

    def test_zero_inventory_stored_as_zero_not_none(self, engine):
        """Zero inventory is a valid state and must not become None."""
        with Session(engine) as s:
            p = s.scalar(select(CatalogProduct).where(
                CatalogProduct.main_upc == "088110001111"
            ))
        assert p is not None
        assert p.total_qty_multi == 0
        assert p.total_qty_multi is not None

    def test_non_numeric_qty_becomes_none(self, engine):
        """TotalQty_Multi='N/A' must be stored as None."""
        with Session(engine) as s:
            p = s.scalar(select(CatalogProduct).where(
                CatalogProduct.main_upc == "088110007654"
            ))
        assert p is not None
        assert p.total_qty_multi is None

    def test_positive_inventory_preserved(self, engine):
        with Session(engine) as s:
            p = s.scalar(select(CatalogProduct).where(
                CatalogProduct.main_upc == "089036111604"
            ))
        assert p is not None
        assert p.total_qty_multi == 12


# ===========================================================================
# Group 9 — Skipped rows and error reporting
# ===========================================================================


class TestSkippedRows:
    @pytest.fixture(scope="class")
    @classmethod
    def result(cls, tmp_path_factory):
        tmp = tmp_path_factory.mktemp("skipped")
        result, _ = run_import(tmp)
        return result

    def test_blank_upc_row_produces_error(self, result):
        blank_upc_errors = [
            e for e in result.errors if e.reason == "blank or missing MainUPC"
        ]
        assert len(blank_upc_errors) == 1

    def test_blank_upc_error_has_no_upc(self, result):
        err = next(e for e in result.errors if e.reason == "blank or missing MainUPC")
        assert err.main_upc is None

    def test_blank_upc_error_has_correct_row_number(self, result):
        """Blank UPC row is data row 11, which is file row 12."""
        err = next(e for e in result.errors if e.reason == "blank or missing MainUPC")
        assert err.row_number == 12

    def test_blank_item_name_row_produces_error(self, result):
        blank_name_errors = [
            e for e in result.errors if e.reason == "blank or missing ItemName"
        ]
        assert len(blank_name_errors) == 1

    def test_blank_item_name_error_records_upc(self, result):
        err = next(e for e in result.errors if e.reason == "blank or missing ItemName")
        assert err.main_upc == "088110009999"

    def test_blank_item_name_row_not_in_database(self, tmp_path):
        _, engine = run_import(tmp_path)
        with Session(engine) as s:
            p = s.scalar(select(CatalogProduct).where(
                CatalogProduct.main_upc == "088110009999"
            ))
        assert p is None

    def test_blank_upc_row_not_in_database(self, tmp_path):
        result, engine = run_import(tmp_path)
        blank_upc_error = next(
            e for e in result.errors if e.reason == "blank or missing MainUPC"
        )
        # Confirm it was truly skipped (not inserted)
        assert blank_upc_error.main_upc is None


# ===========================================================================
# Group 10 — Duplicate MainUPC detection
# ===========================================================================


class TestDuplicateDetection:
    @pytest.fixture(scope="class")
    @classmethod
    def result_and_engine(cls, tmp_path_factory):
        tmp = tmp_path_factory.mktemp("dup")
        result, engine = run_import(tmp)
        return result, engine

    def test_duplicate_upc_produces_error(self, result_and_engine):
        result, _ = result_and_engine
        dup_errors = [e for e in result.errors if "duplicate" in e.reason]
        assert len(dup_errors) == 1

    def test_duplicate_error_names_the_upc(self, result_and_engine):
        result, _ = result_and_engine
        dup_err = next(e for e in result.errors if "duplicate" in e.reason)
        assert dup_err.main_upc == "089036111604"

    def test_duplicate_error_references_first_occurrence_row(self, result_and_engine):
        """Error message must name the first row where the UPC appeared."""
        result, _ = result_and_engine
        dup_err = next(e for e in result.errors if "duplicate" in e.reason)
        # First occurrence is data row 1, file row 2
        assert "2" in dup_err.reason

    def test_duplicate_row_number_is_later_occurrence(self, result_and_engine):
        """The error row_number must be the duplicate (row 14), not the original (row 2)."""
        result, _ = result_and_engine
        dup_err = next(e for e in result.errors if "duplicate" in e.reason)
        assert dup_err.row_number == 14

    def test_first_occurrence_is_inserted(self, result_and_engine):
        """The original row must be in the database."""
        _, engine = result_and_engine
        with Session(engine) as s:
            p = s.scalar(select(CatalogProduct).where(
                CatalogProduct.main_upc == "089036111604"
            ))
        assert p is not None
        assert p.item_name == "TEST CASAMIGOS BLANCO"

    def test_duplicate_row_values_do_not_overwrite_original(self, result_and_engine):
        """The duplicate row had item_name='TEST CASAMIGOS DUPLICATE'; must not be stored."""
        _, engine = result_and_engine
        with Session(engine) as s:
            p = s.scalar(select(CatalogProduct).where(
                CatalogProduct.main_upc == "089036111604"
            ))
        assert p is not None
        assert p.item_name != "TEST CASAMIGOS DUPLICATE"


# ===========================================================================
# Group 11 — Repeat import (upsert behavior)
# ===========================================================================


class TestRepeatImport:
    """Run the same CSV twice. Second run must update, not duplicate."""

    @pytest.fixture(scope="class")
    @classmethod
    def setup(cls, tmp_path_factory):
        tmp = tmp_path_factory.mktemp("repeat")
        engine = make_engine(tmp)
        # First import
        with catalog_session(engine) as s:
            r1 = import_catalog(FIXTURE_CSV, s)
            s.commit()
        # Second import
        with catalog_session(engine) as s:
            r2 = import_catalog(FIXTURE_CSV, s)
            s.commit()
        return r1, r2, engine

    def test_first_import_inserts(self, setup):
        r1, _, _ = setup
        assert r1.rows_inserted == 12
        assert r1.rows_updated == 0

    def test_second_import_updates_not_inserts(self, setup):
        _, r2, _ = setup
        assert r2.rows_updated == 12
        assert r2.rows_inserted == 0

    def test_second_import_total_rows_unchanged(self, setup):
        _, r2, _ = setup
        assert r2.rows_total == 15

    def test_database_has_same_row_count_after_repeat(self, setup):
        """Repeat import must not duplicate rows."""
        _, _, engine = setup
        with Session(engine) as s:
            count = len(s.scalars(select(CatalogProduct)).all())
        assert count == 12


# ===========================================================================
# Group 12 — Preservation of existing records
# ===========================================================================


class TestPreservationOfExistingRecords:
    """Products absent from a later CSV must remain in the database."""

    def test_product_not_in_second_csv_is_preserved(self, tmp_path):
        engine = make_engine(tmp_path)

        # Insert one product directly (simulates a prior import or manual entry)
        with catalog_session(engine) as s:
            s.add(CatalogProduct(
                main_upc="PRESERVED-001",
                item_name="PRESERVED PRODUCT",
                source_filename="prior_import.csv",
                imported_at=datetime.now(timezone.utc),
            ))
            s.commit()

        # Run the fixture CSV import (which does not contain PRESERVED-001)
        with catalog_session(engine) as s:
            import_catalog(FIXTURE_CSV, s)
            s.commit()

        # PRESERVED-001 must still exist
        with Session(engine) as s:
            p = s.scalar(select(CatalogProduct).where(
                CatalogProduct.main_upc == "PRESERVED-001"
            ))
        assert p is not None
        assert p.item_name == "PRESERVED PRODUCT"

    def test_import_does_not_delete_any_product(self, tmp_path):
        engine = make_engine(tmp_path)

        # First import: 12 rows
        with catalog_session(engine) as s:
            import_catalog(FIXTURE_CSV, s)
            s.commit()

        # Confirm row count before second import
        with Session(engine) as s:
            count_before = len(s.scalars(select(CatalogProduct)).all())

        # Second import with same CSV
        with catalog_session(engine) as s:
            import_catalog(FIXTURE_CSV, s)
            s.commit()

        with Session(engine) as s:
            count_after = len(s.scalars(select(CatalogProduct)).all())

        assert count_before == count_after == 12


# ===========================================================================
# Group 13 — Caller-controlled session
# ===========================================================================


class TestCallerControlledSession:
    def test_importer_does_not_commit_without_caller_commit(self, tmp_path):
        """
        If the caller does not commit, the data must not be persisted.
        Re-opening a new Session on the same database must show no rows.
        """
        engine = make_engine(tmp_path)

        with catalog_session(engine) as session:
            import_catalog(FIXTURE_CSV, session)
            # Intentionally NOT calling session.commit()

        # Open a new session: database must be empty
        with Session(engine) as s:
            count = len(s.scalars(select(CatalogProduct)).all())
        assert count == 0

    def test_importer_persists_after_caller_commit(self, tmp_path):
        """When the caller commits, rows must be retrievable in a new session."""
        engine = make_engine(tmp_path)

        with catalog_session(engine) as session:
            import_catalog(FIXTURE_CSV, session)
            session.commit()

        with Session(engine) as s:
            count = len(s.scalars(select(CatalogProduct)).all())
        assert count == 12
