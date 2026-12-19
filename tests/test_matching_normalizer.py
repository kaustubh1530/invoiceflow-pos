"""
Tests for app/pos/matching/normalizer.py.

Covers:
- normalize_upc: basic stripping, None, blank, whitespace, leading zeros,
  alphanumeric, special characters
- validate_upc_a_check_digit: valid, invalid, wrong length, non-numeric,
  edge cases (all-zeros, single-off)
- validate_ean13_check_digit: valid, invalid, wrong length, non-numeric
- generate_upc_variants: 12-digit valid (with and without leading zero),
  12-digit invalid check digit, 13-digit EAN-13 valid starting with '0',
  13-digit EAN-13 valid not starting with '0', 11-digit, 10-digit,
  alphanumeric, blank, variants differ from input, variant count
- normalize_product_name: basic, None, blank, punctuation, trademark symbols,
  apostrophes, ampersands, Unicode accents, multi-space, mixed case
- normalize_size: common formats (ML, Oz, Lt, Liter, Liters),
  no-space format, None, blank, N/A, unrecognized unit, decimal number,
  number-only (no unit)
- tokenize_name: basic split, stop words removed, single-char removed,
  frozenset order-independence, empty input, duplicate tokens collapsed
"""

import pytest

from app.pos.matching.normalizer import (
    generate_upc_variants,
    normalize_product_name,
    normalize_size,
    normalize_upc,
    tokenize_name,
    validate_ean13_check_digit,
    validate_upc_a_check_digit,
)


# ── Known valid UPCs used throughout ─────────────────────────────────────────
# Independently verified by computing check digits from scratch.
#
# UPC-A 12-digit:
#   "012345678905" — check digit 5 (computed: total=85, check=(10-5)%10=5) ✓
#   "712345678904" — check digit 4 (total=106, (10-6)%10=4) ✓
#   "012345678912" — check digit 2 (total=88, (10-8)%10=2) ✓ (starts with 0, diff check)
#
# EAN-13 13-digit:
#   "0123456789012" — check digit 2 (total=98, (10-8)%10=2) ✓
#   "5901234123457" — commonly cited valid EAN-13 ✓ (verified below)
#
# 5901234123457 EAN-13 check:
#   Digits: 5,9,0,1,2,3,4,1,2,3,4,5,7
#   First 12 (0-indexed, odd×3, even×1):
#   5×1,9×3,0×1,1×3,2×1,3×3,4×1,1×3,2×1,3×3,4×1,5×3
#   = 5+27+0+3+2+9+4+3+2+9+4+15 = 83
#   check=(10-3)%10=7 ✓

_VALID_UPC_A_1 = "012345678905"   # starts with 0
_VALID_UPC_A_2 = "712345678904"   # no leading zero
_VALID_UPC_A_3 = "012345678912"   # starts with 0, different check digit

_VALID_EAN13_1 = "0123456789012"  # starts with 0, strips to valid UPC-A "123456789012"
_VALID_EAN13_2 = "5901234123457"  # starts with 5, no UPC-A variant


# ── Group 1: normalize_upc ────────────────────────────────────────────────────


class TestNormalizeUPC:
    def test_strips_surrounding_whitespace(self):
        assert normalize_upc("  012345678905  ") == "012345678905"

    def test_strips_leading_whitespace_only(self):
        assert normalize_upc("  HOUSE-001") == "HOUSE-001"

    def test_strips_trailing_whitespace_only(self):
        assert normalize_upc("HOUSE-001  ") == "HOUSE-001"

    def test_no_whitespace_returned_as_is(self):
        assert normalize_upc("012345678905") == "012345678905"

    def test_none_returns_none(self):
        assert normalize_upc(None) is None

    def test_empty_string_returns_none(self):
        assert normalize_upc("") is None

    def test_whitespace_only_returns_none(self):
        assert normalize_upc("   ") is None

    def test_leading_zeros_preserved(self):
        result = normalize_upc("  00051307289  ")
        assert result == "00051307289"
        assert result.startswith("000")

    def test_single_leading_zero_preserved(self):
        result = normalize_upc("0224850")
        assert result == "0224850"
        assert result[0] == "0"

    def test_all_zeros_preserved(self):
        result = normalize_upc("000000000001")
        assert result == "000000000001"

    def test_alphanumeric_upc_preserved(self):
        assert normalize_upc("HOUSE-001") == "HOUSE-001"

    def test_internal_whitespace_not_collapsed(self):
        # normalize_upc only strips surrounding whitespace
        assert normalize_upc("0 1 2") == "0 1 2"

    def test_single_digit_zero_preserved(self):
        assert normalize_upc("0") == "0"


# ── Group 2: validate_upc_a_check_digit ──────────────────────────────────────


class TestValidateUPCACheckDigit:
    def test_known_valid_upc_a_leading_zero(self):
        assert validate_upc_a_check_digit(_VALID_UPC_A_1) is True

    def test_known_valid_upc_a_no_leading_zero(self):
        assert validate_upc_a_check_digit(_VALID_UPC_A_2) is True

    def test_known_valid_upc_a_third(self):
        assert validate_upc_a_check_digit(_VALID_UPC_A_3) is True

    def test_last_digit_off_by_one_is_invalid(self):
        # Change check digit by 1
        bad = _VALID_UPC_A_1[:-1] + str((int(_VALID_UPC_A_1[-1]) + 1) % 10)
        assert validate_upc_a_check_digit(bad) is False

    def test_wrong_check_digit_different_value(self):
        # Flip last digit to something clearly wrong
        bad = _VALID_UPC_A_1[:-1] + ("9" if _VALID_UPC_A_1[-1] != "9" else "0")
        if bad != _VALID_UPC_A_1:
            assert validate_upc_a_check_digit(bad) is False

    def test_11_digit_input_returns_false(self):
        assert validate_upc_a_check_digit(_VALID_UPC_A_1[:11]) is False

    def test_13_digit_input_returns_false(self):
        assert validate_upc_a_check_digit(_VALID_UPC_A_1 + "0") is False

    def test_empty_string_returns_false(self):
        assert validate_upc_a_check_digit("") is False

    def test_non_numeric_returns_false(self):
        assert validate_upc_a_check_digit("01234X678905") is False

    def test_alphanumeric_upc_returns_false(self):
        assert validate_upc_a_check_digit("HOUSE-001XXX") is False

    def test_all_zeros_12_digit(self):
        # 000000000000: check = (10 - 0%10)%10 = 0, last digit is 0 → valid
        assert validate_upc_a_check_digit("000000000000") is True

    def test_fixture_csv_upc_is_not_valid_upc_a(self):
        # Confirm that synthetic test fixture UPCs are not accidentally
        # treated as valid UPC-A (they were not designed with real check digits)
        assert validate_upc_a_check_digit("089036111604") is False


# ── Group 3: validate_ean13_check_digit ──────────────────────────────────────


class TestValidateEAN13CheckDigit:
    def test_known_valid_ean13_leading_zero(self):
        assert validate_ean13_check_digit(_VALID_EAN13_1) is True

    def test_known_valid_ean13_no_leading_zero(self):
        assert validate_ean13_check_digit(_VALID_EAN13_2) is True

    def test_last_digit_off_by_one_is_invalid(self):
        bad = _VALID_EAN13_1[:-1] + str((int(_VALID_EAN13_1[-1]) + 1) % 10)
        assert validate_ean13_check_digit(bad) is False

    def test_12_digit_returns_false(self):
        assert validate_ean13_check_digit(_VALID_EAN13_1[:12]) is False

    def test_14_digit_returns_false(self):
        assert validate_ean13_check_digit(_VALID_EAN13_1 + "0") is False

    def test_empty_string_returns_false(self):
        assert validate_ean13_check_digit("") is False

    def test_non_numeric_returns_false(self):
        assert validate_ean13_check_digit("01234X6789012") is False

    def test_valid_12_digit_upc_a_is_not_valid_ean13(self):
        # UPC-A "012345678905" has 12 digits — wrong length for EAN-13
        assert validate_ean13_check_digit(_VALID_UPC_A_1) is False


# ── Group 4: generate_upc_variants ───────────────────────────────────────────


class TestGenerateUPCVariants:
    # --- 12-digit UPC-A with leading zero ---

    def test_valid_12_digit_leading_zero_produces_two_variants(self):
        variants = generate_upc_variants(_VALID_UPC_A_1)
        assert len(variants) == 2

    def test_valid_12_digit_leading_zero_11_digit_variant(self):
        variants = generate_upc_variants(_VALID_UPC_A_1)
        assert _VALID_UPC_A_1[:11] in variants

    def test_valid_12_digit_leading_zero_10_digit_variant(self):
        variants = generate_upc_variants(_VALID_UPC_A_1)
        assert _VALID_UPC_A_1[1:11] in variants

    def test_11_digit_variant_is_input_without_check_digit(self):
        v11 = generate_upc_variants(_VALID_UPC_A_1)[0]
        assert len(v11) == 11

    def test_10_digit_variant_has_no_leading_zero(self):
        variants = generate_upc_variants(_VALID_UPC_A_1)
        v10 = [v for v in variants if len(v) == 10][0]
        assert not v10.startswith("0")

    # --- 12-digit UPC-A without leading zero ---

    def test_valid_12_digit_no_leading_zero_produces_one_variant(self):
        variants = generate_upc_variants(_VALID_UPC_A_2)
        assert len(variants) == 1

    def test_valid_12_digit_no_leading_zero_11_digit_variant(self):
        variants = generate_upc_variants(_VALID_UPC_A_2)
        assert variants[0] == _VALID_UPC_A_2[:11]

    # --- Invalid check digit: no variants ---

    def test_invalid_check_digit_produces_no_variants(self):
        bad = _VALID_UPC_A_1[:-1] + str((int(_VALID_UPC_A_1[-1]) + 1) % 10)
        assert generate_upc_variants(bad) == []

    # --- EAN-13 starting with '0' ---

    def test_valid_ean13_leading_zero_produces_variants(self):
        variants = generate_upc_variants(_VALID_EAN13_1)
        assert len(variants) > 0

    def test_valid_ean13_leading_zero_12_digit_variant(self):
        # "0123456789012" → strip leading 0 → "123456789012" (valid UPC-A)
        variants = generate_upc_variants(_VALID_EAN13_1)
        assert "123456789012" in variants

    def test_valid_ean13_leading_zero_11_digit_variant(self):
        # Also produces 11-digit from the 12-digit UPC-A
        variants = generate_upc_variants(_VALID_EAN13_1)
        assert "12345678901" in variants

    # --- EAN-13 not starting with '0': no variants ---

    def test_valid_ean13_no_leading_zero_produces_no_variants(self):
        assert generate_upc_variants(_VALID_EAN13_2) == []

    # --- Variants differ from input ---

    def test_variants_do_not_contain_original_12_digit(self):
        variants = generate_upc_variants(_VALID_UPC_A_1)
        assert _VALID_UPC_A_1 not in variants

    def test_variants_do_not_contain_original_ean13(self):
        variants = generate_upc_variants(_VALID_EAN13_1)
        assert _VALID_EAN13_1 not in variants

    # --- Edge cases ---

    def test_alphanumeric_upc_produces_no_variants(self):
        assert generate_upc_variants("HOUSE-001") == []

    # --- 11-digit UPC → 12-digit (prepend '0', validate) ---

    def test_valid_11_digit_produces_12_digit_variant(self):
        # "12345678905" prepended → "012345678905" which is a known valid UPC-A.
        variants = generate_upc_variants("12345678905")
        assert "012345678905" in variants

    def test_valid_11_digit_variant_is_12_digits(self):
        variants = generate_upc_variants("12345678905")
        assert len(variants) == 1
        assert len(variants[0]) == 12

    def test_valid_11_digit_variant_starts_with_zero(self):
        variants = generate_upc_variants("12345678905")
        assert variants[0].startswith("0")

    def test_valid_11_digit_variant_does_not_contain_original(self):
        variants = generate_upc_variants("12345678905")
        assert "12345678905" not in variants

    def test_11_digit_invalid_padded_check_digit_produces_no_variants(self):
        # "01234567890" prepended → "001234567890" which fails UPC-A check → no variants.
        assert generate_upc_variants("01234567890") == []

    def test_11_digit_alphanumeric_produces_no_variants(self):
        assert generate_upc_variants("1234567890A") == []

    def test_10_digit_numeric_produces_no_variants(self):
        assert generate_upc_variants("0123456789") == []

    def test_empty_string_produces_no_variants(self):
        assert generate_upc_variants("") == []

    def test_non_numeric_produces_no_variants(self):
        assert generate_upc_variants("ABC123") == []

    def test_all_variants_are_strings(self):
        for v in generate_upc_variants(_VALID_UPC_A_1):
            assert isinstance(v, str)

    def test_all_variants_are_numeric(self):
        for v in generate_upc_variants(_VALID_UPC_A_1):
            assert v.isdigit()


# ── Group 5: normalize_product_name ──────────────────────────────────────────


class TestNormalizeProductName:
    def test_basic_title_case_uppercased(self):
        assert normalize_product_name("Baileys Irish Cream") == "BAILEYS IRISH CREAM"

    def test_already_uppercase_unchanged(self):
        assert normalize_product_name("BAILEYS IRISH CREAM") == "BAILEYS IRISH CREAM"

    def test_none_returns_empty_string(self):
        assert normalize_product_name(None) == ""

    def test_blank_returns_empty_string(self):
        assert normalize_product_name("   ") == ""

    def test_empty_string_returns_empty_string(self):
        assert normalize_product_name("") == ""

    def test_straight_apostrophe_removed(self):
        result = normalize_product_name("Jack Daniel's Old No. 7")
        assert "'" not in result
        assert "JACK DANIELS" in result

    def test_smart_apostrophe_removed(self):
        # U+2019 right single quotation mark — common in OCR output
        result = normalize_product_name("Jack Daniel\u2019s Old No. 7")
        assert "\u2019" not in result
        assert "JACK DANIELS" in result

    def test_straight_and_smart_apostrophe_normalize_identically(self):
        straight = normalize_product_name("Jack Daniel's Old No. 7")
        smart    = normalize_product_name("Jack Daniel\u2019s Old No. 7")
        assert straight == smart

    def test_no_apostrophe_normalizes_identically_to_apostrophe_forms(self):
        no_apos  = normalize_product_name("Jack Daniels Old No. 7")
        straight = normalize_product_name("Jack Daniel's Old No. 7")
        assert no_apos == straight

    def test_smart_apostrophe_in_baileys(self):
        result = normalize_product_name("Bailey\u2019s Irish Cream")
        assert result == "BAILEYS IRISH CREAM"

    def test_smart_apostrophe_does_not_insert_space(self):
        result = normalize_product_name("Bailey\u2019s Irish Cream")
        # Must not produce "BAILEY S IRISH CREAM" (space between BAILEY and S)
        assert "BAILEY S" not in result
        assert "BAILEYS" in result

    def test_period_removed(self):
        result = normalize_product_name("Jack Daniel's Old No. 7")
        assert "." not in result

    def test_ampersand_removed(self):
        result = normalize_product_name("Moët & Chandon")
        assert "&" not in result

    def test_trademark_symbol_removed(self):
        result = normalize_product_name("GREY GOOSE®")
        assert "®" not in result
        assert result == "GREY GOOSE"

    def test_unicode_accent_normalized(self):
        # Moët → NFC normalized, then 'ë' becomes 'E' after upper
        # The accent character itself should be removed by punct stripping
        result = normalize_product_name("Moët")
        assert isinstance(result, str)
        assert len(result) > 0

    def test_multiple_spaces_collapsed(self):
        result = normalize_product_name("GREY   GOOSE    VODKA")
        assert result == "GREY GOOSE VODKA"

    def test_leading_trailing_whitespace_stripped(self):
        result = normalize_product_name("  GREY GOOSE  ")
        assert result == "GREY GOOSE"

    def test_numbers_preserved(self):
        result = normalize_product_name("Johnnie Walker Black Label 12 Year")
        assert "12" in result
        assert "YEAR" in result


# ── Group 6: normalize_size ───────────────────────────────────────────────────


class TestNormalizeSize:
    # --- Catalog format (space + lowercase unit) ---

    def test_750_ml_lowercase(self):
        assert normalize_size("750 ml") == "750 ML"

    def test_12_oz_mixed_case(self):
        assert normalize_size("12 Oz") == "12 OZ"

    def test_1_lt(self):
        assert normalize_size("1 Lt") == "1 L"

    def test_1_75_lt(self):
        assert normalize_size("1.75 Lt") == "1.75 L"

    def test_50_ml_lowercase(self):
        assert normalize_size("50 ml") == "50 ML"

    def test_200_ml(self):
        assert normalize_size("200 ml") == "200 ML"

    # --- Invoice format (no space, uppercase unit) ---

    def test_750_ml_no_space(self):
        assert normalize_size("750ML") == "750 ML"

    def test_750_ml_uppercase(self):
        assert normalize_size("750 ML") == "750 ML"

    def test_355_ml_no_space(self):
        assert normalize_size("355ML") == "355 ML"

    # --- Unit alias expansions ---

    def test_liter_expanded(self):
        assert normalize_size("1 Liter") == "1 L"

    def test_liters_expanded(self):
        assert normalize_size("1.5 Liters") == "1.5 L"

    def test_litre_expanded(self):
        assert normalize_size("750 Litre") == "750 L"

    # --- Mixed case ---

    def test_mixed_case_ml(self):
        assert normalize_size("750 Ml") == "750 ML"

    def test_mixed_case_oz(self):
        assert normalize_size("16 OZ") == "16 OZ"

    # --- None / blank / invalid ---

    def test_none_returns_none(self):
        assert normalize_size(None) is None

    def test_empty_string_returns_none(self):
        assert normalize_size("") is None

    def test_whitespace_only_returns_none(self):
        assert normalize_size("   ") is None

    def test_na_returns_none(self):
        assert normalize_size("N/A") is None

    def test_unrecognized_unit_returns_none(self):
        assert normalize_size("12 PKG") is None

    def test_can_unit_returns_none(self):
        assert normalize_size("12 CAN") is None

    def test_btl_unit_returns_none(self):
        assert normalize_size("6 BTL") is None

    def test_number_only_returns_none(self):
        assert normalize_size("750") is None

    def test_text_only_returns_none(self):
        assert normalize_size("LARGE") is None

    # --- Number format ---

    def test_decimal_number_preserved_exactly(self):
        assert normalize_size("1.75 L") == "1.75 L"

    def test_leading_zero_decimal_preserved(self):
        # 0.375 L is a valid size (375ml expressed as liters)
        result = normalize_size("0.375 L")
        assert result == "0.375 L"


# ── Group 7: tokenize_name ────────────────────────────────────────────────────


class TestTokenizeName:
    def test_basic_tokenization(self):
        tokens = tokenize_name("BAILEYS IRISH CREAM")
        assert tokens == frozenset({"BAILEYS", "IRISH", "CREAM"})

    def test_returns_frozenset(self):
        assert isinstance(tokenize_name("GREY GOOSE VODKA"), frozenset)

    def test_order_independent(self):
        t1 = tokenize_name("GREY GOOSE VODKA")
        t2 = tokenize_name("VODKA GREY GOOSE")
        assert t1 == t2

    def test_the_removed(self):
        tokens = tokenize_name("THE DALMORE WHISKY")
        assert "THE" not in tokens
        assert "DALMORE" in tokens

    def test_a_removed(self):
        tokens = tokenize_name("OPUS A WINE")
        assert "A" not in tokens
        assert "OPUS" in tokens
        assert "WINE" in tokens

    def test_an_removed(self):
        tokens = tokenize_name("AN ORDINARY BOTTLE")
        assert "AN" not in tokens

    def test_single_char_tokens_removed(self):
        # e.g. "7" in "No 7" after punctuation removal
        tokens = tokenize_name("JOHNNIE WALKER NO 7")
        assert "7" not in tokens

    def test_numbers_longer_than_one_char_kept(self):
        tokens = tokenize_name("JOHNNIE WALKER 12 YEAR")
        assert "12" in tokens

    def test_empty_string_returns_empty_frozenset(self):
        assert tokenize_name("") == frozenset()

    def test_duplicate_tokens_collapsed(self):
        # frozenset deduplicates automatically
        tokens = tokenize_name("WINE WINE WINE")
        assert tokens == frozenset({"WINE"})

    def test_subset_check_works(self):
        invoice_tokens = tokenize_name("GREY GOOSE VODKA")
        catalog_tokens = tokenize_name("GREY GOOSE VODKA 750ML")
        # Invoice tokens are a subset of catalog (after size normalization)
        assert invoice_tokens <= catalog_tokens

    def test_all_stop_words_returns_empty(self):
        tokens = tokenize_name("THE A AN")
        assert tokens == frozenset()
