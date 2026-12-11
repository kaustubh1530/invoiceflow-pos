"""
Field-level normalization functions for catalog CSV values.

All functions are pure (no side effects, no I/O) and operate on a single
raw string value read from the CSV. They return a cleaned Python value or
None if the input is absent, blank, or non-parseable.

Rules:
- Blank strings, common NA markers, and whitespace-only values → None.
- Monetary fields: validated as numeric but returned as the original
  stripped string to preserve exact decimal representation.
- Integer fields: negative values are valid and preserved. Non-integer
  floats ("12.9") are rejected → None. Exact-integer floats ("12.0") → 12.
- No value is ever defaulted to zero, "UNKNOWN", or any other sentinel.
- Callers must never invent values for fields that could not be parsed.
"""

from typing import Optional

# Case-insensitive set of values that represent "not present".
# "0" is intentionally excluded: zero inventory is a valid state.
_NA_MARKERS: frozenset[str] = frozenset(
    {"", "n/a", "na", "none", "null", "-", "--", "?"}
)


def normalize_string(value: Optional[str]) -> Optional[str]:
    """
    Normalize a string field.

    Returns:
        The stripped string if non-empty and not an NA marker.
        None if the value is None, blank, or an NA marker.

    >>> normalize_string("  BAILEYS  ")
    'BAILEYS'
    >>> normalize_string("N/A") is None
    True
    >>> normalize_string("") is None
    True
    >>> normalize_string(None) is None
    True
    >>> normalize_string("0")
    '0'
    """
    if value is None:
        return None
    stripped = value.strip()
    if stripped.lower() in _NA_MARKERS:
        return None
    return stripped if stripped else None


def normalize_monetary(value: Optional[str]) -> Optional[str]:
    """
    Normalize a monetary field.

    Validates that the value is numeric (passes float()), then returns
    the original stripped string to preserve decimal precision.
    Non-numeric values (including "-", "?", "N/A") become None.

    Returns:
        The stripped numeric string (e.g. "98.00", "0.99", "-1.00").
        None if the value is absent, blank, an NA marker, or non-numeric.

    >>> normalize_monetary("98.00")
    '98.00'
    >>> normalize_monetary("  12.99  ")
    '12.99'
    >>> normalize_monetary("?") is None
    True
    >>> normalize_monetary("N/A") is None
    True
    >>> normalize_monetary("-1.00")
    '-1.00'
    """
    s = normalize_string(value)
    if s is None:
        return None
    try:
        float(s)
        return s
    except ValueError:
        return None


def normalize_integer(value: Optional[str]) -> Optional[int]:
    """
    Normalize an integer field (e.g. TotalQty_Multi).

    Negative values are valid and preserved. Exact-integer float strings
    such as "12.0" are accepted and converted to int. Non-integer floats
    ("12.9") and non-numeric strings are rejected → None.

    Returns:
        The integer value, which may be negative or zero.
        None if the value is absent, blank, an NA marker, or non-parseable.

    >>> normalize_integer("12")
    12
    >>> normalize_integer("-5")
    -5
    >>> normalize_integer("0")
    0
    >>> normalize_integer("12.0")
    12
    >>> normalize_integer("12.9") is None
    True
    >>> normalize_integer("N/A") is None
    True
    >>> normalize_integer("") is None
    True
    """
    s = normalize_string(value)
    if s is None:
        return None

    # Try direct integer parse first.
    try:
        return int(s)
    except ValueError:
        pass

    # Accept exact-integer float strings like "12.0".
    try:
        f = float(s)
        if f == int(f):
            return int(f)
    except ValueError:
        pass

    return None
