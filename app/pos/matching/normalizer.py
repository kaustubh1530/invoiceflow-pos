"""
Pure normalization functions for the Phase 3 product matching engine.

All functions are side-effect-free: no database access, no I/O, no global
state mutation. They accept and return plain Python values and can be tested
in complete isolation.

UPC handling
────────────
normalize_upc()
    Strip whitespace only. Leading zeros are always preserved. The original
    invoice UPC is never altered after normalization — it stays on the
    UniversalLineItem for auditing.

validate_upc_a_check_digit() / validate_ean13_check_digit()
    Standard mod-10 check-digit validation for 12-digit UPC-A and 13-digit
    EAN-13. Used as a gate before generating any variants.

generate_upc_variants()
    Returns alternative UPC strings to try against the catalog when an exact
    match fails. Variants are only produced for recognized numeric formats
    with a valid check digit. The input string is never modified and is
    never included in the returned list.
    Callers MUST treat any match found via a variant as REVIEW, not MATCHED.

Name and size handling
──────────────────────
normalize_product_name()
    Uppercase, NFC, punctuation-stripped, whitespace-collapsed string.

normalize_size()
    Canonical "{number} {UNIT}" string (e.g. "750 ML", "1.75 L", "12 OZ"),
    or None if the input is absent, blank, or uses an unrecognized unit.

tokenize_name()
    frozenset of tokens from a normalized product name, with common stop
    words and single-character tokens removed. Order-independent for scoring.
"""

import re
import unicodedata
from typing import Optional


# ── UPC normalization ─────────────────────────────────────────────────────────


def normalize_upc(raw: Optional[str]) -> Optional[str]:
    """
    Strip surrounding whitespace from a raw UPC string.

    Returns None for None, empty, or whitespace-only input.
    Leading zeros and all other characters are preserved exactly.

    >>> normalize_upc("  089036111604  ")
    '089036111604'
    >>> normalize_upc("HOUSE-001")
    'HOUSE-001'
    >>> normalize_upc("0")
    '0'
    >>> normalize_upc("  ") is None
    True
    >>> normalize_upc("") is None
    True
    >>> normalize_upc(None) is None
    True
    """
    if raw is None:
        return None
    stripped = raw.strip()
    return stripped if stripped else None


def validate_upc_a_check_digit(upc: str) -> bool:
    """
    Validate the check digit of a 12-digit UPC-A string.

    Algorithm (1-indexed positions):
        Multiply digits at odd positions 1,3,5,7,9,11 by 3.
        Multiply digits at even positions 2,4,6,8,10 by 1.
        check = (10 - (total % 10)) % 10
        The 12th digit must equal the computed check.

    Returns False for inputs that are not exactly 12 numeric characters.

    >>> validate_upc_a_check_digit("012345678905")
    True
    >>> validate_upc_a_check_digit("012345678904")
    False
    >>> validate_upc_a_check_digit("01234567890")
    False
    >>> validate_upc_a_check_digit("0123456789055")
    False
    >>> validate_upc_a_check_digit("01234X678905")
    False
    """
    if len(upc) != 12 or not upc.isdigit():
        return False
    # 0-indexed: even indices (0,2,4,6,8,10) correspond to 1-indexed odd positions
    total = sum(
        int(d) * (3 if i % 2 == 0 else 1)
        for i, d in enumerate(upc[:11])
    )
    expected = (10 - total % 10) % 10
    return int(upc[11]) == expected


def validate_ean13_check_digit(ean: str) -> bool:
    """
    Validate the check digit of a 13-digit EAN-13 string.

    Algorithm (1-indexed positions):
        Multiply digits at odd positions 1,3,5,7,9,11 by 1.
        Multiply digits at even positions 2,4,6,8,10,12 by 3.
        check = (10 - (total % 10)) % 10
        The 13th digit must equal the computed check.

    Returns False for inputs that are not exactly 13 numeric characters.

    >>> validate_ean13_check_digit("0123456789012")
    True
    >>> validate_ean13_check_digit("0123456789013")
    False
    >>> validate_ean13_check_digit("012345678901")
    False
    >>> validate_ean13_check_digit("01234567890122")
    False
    """
    if len(ean) != 13 or not ean.isdigit():
        return False
    # 0-indexed: even indices (0,2,4,...) → 1-indexed odd → multiply by 1
    # 0-indexed: odd indices (1,3,5,...) → 1-indexed even → multiply by 3
    total = sum(
        int(d) * (1 if i % 2 == 0 else 3)
        for i, d in enumerate(ean[:12])
    )
    expected = (10 - total % 10) % 10
    return int(ean[12]) == expected


def generate_upc_variants(upc: str) -> list[str]:
    """
    Generate alternative UPC strings to try against the catalog when an
    exact match on the original UPC fails.

    Rules:
    - Only numeric strings of recognized lengths are processed.
    - Check-digit validation is required before any variant is produced.
      An invalid check digit means the input format is unrecognized → [].
    - The input string is never modified and never appears in the output.
    - All returned variants are distinct strings.

    Recognized transformations:

    12-digit UPC-A (valid check digit):
        → 11-digit: strip check digit (last character).
          Rationale: AdvEntPOS catalog stores many UPCs as 11-digit
          (UPC-A without check digit).
        → If starts with '0': also produce 10-digit by stripping the
          leading zero and check digit (upc[1:11]).

    13-digit EAN-13 (valid check digit, starts with '0'):
        → Strip leading '0' → candidate 12-digit UPC-A.
          Only added if the candidate also has a valid UPC-A check digit.
        → If the 12-digit candidate is valid, also add the 11-digit
          variant (strip its check digit).

    Non-numeric, blank, or unrecognized-length input → [].
    Invalid check digit → [].

    Callers MUST treat any match found via a variant as REVIEW, not MATCHED.

    >>> generate_upc_variants("012345678905")  # valid 12-digit, starts with 0
    ['01234567890', '1234567890']
    >>> generate_upc_variants("712345678904")  # valid 12-digit, no leading zero
    ['71234567890']
    >>> generate_upc_variants("012345678904")  # invalid check digit
    []
    >>> generate_upc_variants("HOUSE-001")     # non-numeric
    []
    >>> generate_upc_variants("")
    []
    """
    if not upc or not upc.isdigit():
        return []

    variants: list[str] = []
    n = len(upc)

    if n == 12 and validate_upc_a_check_digit(upc):
        # 11-digit: strip check digit
        variants.append(upc[:11])
        # 10-digit: strip leading zero + check digit (only if starts with '0')
        if upc[0] == "0":
            variants.append(upc[1:11])

    elif n == 11:
        # 12-digit: prepend '0' and validate the resulting UPC-A check digit.
        # Only included when the padded value is a valid UPC-A — this avoids
        # speculative variants for 11-digit strings whose padded form would
        # have an incorrect check digit.
        candidate_12 = "0" + upc
        if validate_upc_a_check_digit(candidate_12):
            variants.append(candidate_12)

    elif n == 13 and validate_ean13_check_digit(upc) and upc[0] == "0":
        candidate_12 = upc[1:]  # strip leading zero → 12-digit
        if validate_upc_a_check_digit(candidate_12):
            variants.append(candidate_12)
            variants.append(candidate_12[:11])  # 11-digit from the UPC-A

    return variants


# ── Text normalization ────────────────────────────────────────────────────────

_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)
_WHITESPACE_RE = re.compile(r"\s+")

# Stop words for beverage product name tokenization.
# Intentionally minimal — over-stripping removes meaningful match signals.
_STOP_WORDS: frozenset[str] = frozenset({"THE", "A", "AN"})

# Canonical unit labels. Keys are uppercase normalized unit strings.
# Multi-word keys ("FL OZ") are looked up after the unit string is stripped.
_SIZE_UNIT_MAP: dict[str, str] = {
    "ML":     "ML",
    "CL":     "CL",
    "OZ":     "OZ",
    "FL OZ":  "OZ",
    "FLOZ":   "OZ",
    "L":      "L",
    "LT":     "L",
    "LTR":    "L",
    "LITER":  "L",
    "LITRE":  "L",
    "LITERS": "L",
    "LITRES": "L",
}

# Matches: "750ML", "750 ML", "1.75 Lt", "12 Oz", "50ml", "1.5 Liters", etc.
# Group 1: numeric part (integer or decimal, e.g. "750", "1.75")
# Group 2: unit part (letters and spaces, stripped after capture)
_SIZE_RE = re.compile(
    r"^\s*(\d+(?:\.\d+)?)\s*([a-zA-Z][a-zA-Z\s]*)\s*$"
)


def normalize_product_name(raw: Optional[str]) -> str:
    """
    Normalize a product name string for matching.

    Steps applied in order:
        1. Return "" for None or blank input.
        2. Unicode NFC normalization (compose accented characters).
        3. Uppercase.
        4. Remove all punctuation (keep alphanumeric and whitespace).
        5. Collapse all runs of whitespace to a single space.
        6. Strip leading and trailing whitespace.

    The result is suitable as input to tokenize_name().

    >>> normalize_product_name("Baileys Irish Cream")
    'BAILEYS IRISH CREAM'
    >>> normalize_product_name("  GREY GOOSE®  ")
    'GREY GOOSE'
    >>> normalize_product_name("Jack Daniel's Old No. 7")
    'JACK DANIELS OLD NO 7'
    >>> normalize_product_name("Moët & Chandon")
    'MOET CHANDON'
    >>> normalize_product_name(None)
    ''
    >>> normalize_product_name("   ")
    ''
    """
    if not raw or not raw.strip():
        return ""
    text = unicodedata.normalize("NFC", raw)
    text = text.upper()
    # Remove apostrophes without inserting a space so that possessives merge:
    # "DANIEL'S" → "DANIELS", "BAILEY'S" → "BAILEYS".
    # Both straight apostrophe (U+0027) and right single quotation mark
    # (U+2019, the "smart quote" common in OCR output) are handled.
    text = text.replace("\u2019", "").replace("'", "")
    # Replace all remaining punctuation with a space.
    text = _PUNCT_RE.sub(" ", text)
    text = _WHITESPACE_RE.sub(" ", text)
    return text.strip()


def normalize_size(raw: Optional[str]) -> Optional[str]:
    """
    Normalize a size string to canonical "{number} {UNIT}" format.

    The numeric part is preserved exactly as printed (no float conversion,
    no rounding). The unit is mapped to a canonical uppercase abbreviation.

    Returns None if the input is None, blank, or uses an unrecognized unit.
    Unrecognized units (e.g. "CAN", "BTL", "PKG") return None — they are
    package types, not volume measures, and cannot be compared reliably.

    >>> normalize_size("750ML")
    '750 ML'
    >>> normalize_size("750 ml")
    '750 ML'
    >>> normalize_size("750 Ml")
    '750 ML'
    >>> normalize_size("1.75 Lt")
    '1.75 L'
    >>> normalize_size("12 Oz")
    '12 OZ'
    >>> normalize_size("50ml")
    '50 ML'
    >>> normalize_size("1 Liter")
    '1 L'
    >>> normalize_size("1.5 Liters")
    '1.5 L'
    >>> normalize_size("N/A") is None
    True
    >>> normalize_size("PKG") is None
    True
    >>> normalize_size("") is None
    True
    >>> normalize_size(None) is None
    True
    """
    if not raw or not raw.strip():
        return None

    m = _SIZE_RE.match(raw)
    if not m:
        return None

    number = m.group(1)
    unit_raw = m.group(2).strip().upper()

    canonical = _SIZE_UNIT_MAP.get(unit_raw)
    if canonical is None:
        return None

    return f"{number} {canonical}"


def tokenize_name(normalized: str) -> frozenset[str]:
    """
    Split a normalized product name into an order-independent set of tokens.

    Input must already be processed by normalize_product_name(). Single-
    character tokens and stop words (_STOP_WORDS) are removed. The result
    is a frozenset so that comparisons are order-independent.

    >>> "BAILEYS" in tokenize_name("BAILEYS IRISH CREAM")
    True
    >>> "IRISH" in tokenize_name("BAILEYS IRISH CREAM")
    True
    >>> "THE" in tokenize_name("THE DALMORE WHISKY")
    False
    >>> "A" in tokenize_name("OPUS A")
    False
    >>> tokenize_name("") == frozenset()
    True
    >>> len(tokenize_name("GREY GOOSE VODKA")) == 3
    True
    """
    if not normalized:
        return frozenset()
    tokens = normalized.split()
    return frozenset(
        t for t in tokens
        if t not in _STOP_WORDS and len(t) > 1
    )
