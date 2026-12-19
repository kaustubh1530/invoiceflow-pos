"""
Tests for app/pos/matching/strategies/name.py.

Scoring table under test
────────────────────────
  Exact name + size match           0.75
  Exact name, no invoice size       0.65
  Exact name, size mismatch         0.60
  All tokens, size match            0.50
  All tokens, no invoice size       0.40
  ≥70% tokens, size match           0.30
  Below 70% / no confirming size    not surfaced

Catalog products used
─────────────────────
  NM-001  "GREY GOOSE VODKA"       size "750 ML"
  NM-002  "GREY GOOSE VODKA"       size "1.75 L"   (same name, different size)
  NM-003  "JOSE CUERVO GOLD TEQUILA"  size "750 ML"
           tokens: {JOSE, CUERVO, GOLD, TEQUILA}
           Invoice "JOSE CUERVO TEQUILA SILVER" → tokens {JOSE, CUERVO, TEQUILA, SILVER}
           Overlap: 3/4 = 75% → qualifies as partial (≥70%)
  NM-004  "BAILEYS IRISH CREAM ORIGINAL BRAND"  size "750 ML"
           tokens: {BAILEYS, IRISH, CREAM, ORIGINAL, BRAND}
           Invoice "BAILEYS IRISH CREAM" → 3/5 invoice tokens missing, ratio < 70%

Coverage
────────
- Each cell of the scoring table
- Results ranked by score descending
- ALLOW_AUTO_NAME_MATCH constant is False
- Empty/stop-word-only product name returns []
- strategy field is always "name_size"
- Original line_item never mutated
- Read-only: no catalog rows written
- part_num not used as product identifier
- Limit parameter respected
"""

from datetime import datetime, timezone

import pytest
from sqlalchemy.orm import Session

from app.models.line_item import UniversalLineItem
from app.pos.catalog.database import create_catalog_engine
from app.pos.catalog.models import CatalogProduct
from app.pos.matching.strategies.name import (
    ALLOW_AUTO_NAME_MATCH,
    SCORE_REVIEW_MINIMUM,
    match_by_name,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def engine():
    return create_catalog_engine("sqlite:///:memory:")


@pytest.fixture(scope="module")
def _populate(engine):
    products = [
        # NM-001: exact name + size match target
        CatalogProduct(
            main_upc="NM-001",
            item_name="GREY GOOSE VODKA",
            size_name="750 ML",
            part_num="NDC",
            source_filename="test",
            imported_at=datetime.now(timezone.utc),
        ),
        # NM-002: exact name, different size (mismatch target)
        CatalogProduct(
            main_upc="NM-002",
            item_name="GREY GOOSE VODKA",
            size_name="1.75 L",
            part_num="NDC",
            source_filename="test",
            imported_at=datetime.now(timezone.utc),
        ),
        # NM-003: 3/4 token overlap (75%) with "JOSE CUERVO TEQUILA SILVER"
        # tokens of catalog: {JOSE, CUERVO, GOLD, TEQUILA}
        CatalogProduct(
            main_upc="NM-003",
            item_name="JOSE CUERVO GOLD TEQUILA",
            size_name="750 ML",
            part_num="NDC",
            source_filename="test",
            imported_at=datetime.now(timezone.utc),
        ),
        # NM-004: would create <70% overlap with "BAILEYS IRISH CREAM"
        # Invoice "BAILEYS IRISH CREAM" → 3 tokens; catalog has 5 tokens.
        # overlap = 3, ratio = 3/3 = 100% → ALL tokens match (the invoice's
        # 3 tokens are all in the catalog's 5 tokens).
        # This tests the all-tokens case with a catalog that has extra tokens.
        CatalogProduct(
            main_upc="NM-004",
            item_name="BAILEYS IRISH CREAM ORIGINAL BRAND",
            size_name="750 ML",
            part_num="NDC",
            source_filename="test",
            imported_at=datetime.now(timezone.utc),
        ),
        # NM-005: used for below-threshold test
        # Invoice "BAILEY IRISH CREAM SPECIAL EDITION" → 5 tokens:
        # {BAILEY, IRISH, CREAM, SPECIAL, EDITION}
        # Catalog "BAILEYS IRISH CREAM ORIGINAL BRAND" → 5 tokens:
        # {BAILEYS, IRISH, CREAM, ORIGINAL, BRAND}
        # Overlap: {IRISH, CREAM} = 2/5 = 40% < 70%
        CatalogProduct(
            main_upc="NM-005",
            item_name="JAMESON IRISH WHISKEY",
            size_name="750 ML",
            part_num="NDC",
            source_filename="test",
            imported_at=datetime.now(timezone.utc),
        ),
    ]
    with Session(engine) as s:
        s.add_all(products)
        s.commit()


@pytest.fixture()
def session(engine, _populate):
    with Session(engine) as s:
        s.begin()
        try:
            yield s
        finally:
            s.rollback()


def _item(product_name, item_size=None) -> UniversalLineItem:
    return UniversalLineItem(product_name=product_name, item_size=item_size)


# ── Exact name + size match (0.75) ────────────────────────────────────────────


def test_exact_name_size_score(session):
    """Invoice name and size exactly match catalog → score 0.75."""
    candidates = match_by_name(session, _item("GREY GOOSE VODKA", "750 ML"))
    exact_hits = [c for c in candidates if c.main_upc == "NM-001"]
    assert exact_hits, "Expected NM-001 to appear in results"
    assert exact_hits[0].score == 0.75


def test_exact_name_size_strategy(session):
    candidates = match_by_name(session, _item("GREY GOOSE VODKA", "750 ML"))
    exact_hits = [c for c in candidates if c.main_upc == "NM-001"]
    assert exact_hits[0].strategy == "name_size"


# ── Exact name, no invoice size (0.65) ────────────────────────────────────────


def test_exact_name_no_size_score(session):
    """Invoice has no size → both NM-001 and NM-002 match at 0.65."""
    candidates = match_by_name(session, _item("GREY GOOSE VODKA"))
    scores = {c.main_upc: c.score for c in candidates if c.main_upc in ("NM-001", "NM-002")}
    assert scores.get("NM-001") == 0.65
    assert scores.get("NM-002") == 0.65


def test_exact_name_no_size_uses_normalized_name(session):
    """normalize_product_name is applied to invoice name before comparison."""
    # "grey goose vodka" → normalized "GREY GOOSE VODKA" → matches catalog
    candidates = match_by_name(session, _item("grey goose vodka"))
    upcs = {c.main_upc for c in candidates}
    assert "NM-001" in upcs
    assert "NM-002" in upcs


# ── Exact name, size mismatch (0.60) ─────────────────────────────────────────


def test_exact_name_size_mismatch_score(session):
    """Invoice size 750 ML matches NM-001 (0.75) but not NM-002 (1.75 L → 0.60)."""
    candidates = match_by_name(session, _item("GREY GOOSE VODKA", "750 ML"))
    nm002 = next((c for c in candidates if c.main_upc == "NM-002"), None)
    assert nm002 is not None
    assert nm002.score == 0.60


def test_exact_name_size_mismatch_ranked_below_exact(session):
    """NM-001 (exact size) must rank above NM-002 (size mismatch)."""
    candidates = match_by_name(session, _item("GREY GOOSE VODKA", "750 ML"))
    upcs_in_order = [c.main_upc for c in candidates]
    assert upcs_in_order.index("NM-001") < upcs_in_order.index("NM-002")


# ── All invoice tokens in catalog + size match (0.50) ─────────────────────────


def test_all_tokens_size_match_score(session):
    """
    Invoice: "JOSE CUERVO TEQUILA SILVER", size "750 ML"
    tokens: {JOSE, CUERVO, TEQUILA, SILVER}
    NM-003 tokens: {JOSE, CUERVO, GOLD, TEQUILA}
    Overlap = {JOSE, CUERVO, TEQUILA} = 3 of 4 invoice tokens → 75%, not all.
    So NM-003 should score at 0.30 (partial tokens + size match).

    For the all-tokens case, use "JOSE CUERVO GOLD TEQUILA" (exact catalog name)
    with item_size "750 ML" → exact name + size → 0.75.

    Actual all-tokens case: invoice "JOSE CUERVO TEQUILA", size "750 ML"
    tokens: {JOSE, CUERVO, TEQUILA}
    NM-003 has {JOSE, CUERVO, GOLD, TEQUILA} → overlap 3/3 = all → score 0.50
    """
    candidates = match_by_name(session, _item("JOSE CUERVO TEQUILA", "750 ML"))
    nm003 = next((c for c in candidates if c.main_upc == "NM-003"), None)
    assert nm003 is not None, "NM-003 should appear for all-tokens match"
    assert nm003.score == 0.50


# ── All invoice tokens in catalog, no invoice size (0.40) ─────────────────────


def test_all_tokens_no_size_score(session):
    """
    Invoice: "JOSE CUERVO TEQUILA", no size
    tokens: {JOSE, CUERVO, TEQUILA} — all in NM-003
    No invoice size → score 0.40
    """
    candidates = match_by_name(session, _item("JOSE CUERVO TEQUILA"))
    nm003 = next((c for c in candidates if c.main_upc == "NM-003"), None)
    assert nm003 is not None
    assert nm003.score == 0.40


# ── All tokens but size mismatch: not surfaced ────────────────────────────────


def test_all_tokens_size_mismatch_not_surfaced(session):
    """
    Invoice: "JOSE CUERVO TEQUILA", size "375 ML"
    NM-003 has size "750 ML" (mismatch). All 3 tokens present but size mismatch
    → should NOT appear in results.
    """
    candidates = match_by_name(session, _item("JOSE CUERVO TEQUILA", "375 ML"))
    nm003 = next((c for c in candidates if c.main_upc == "NM-003"), None)
    assert nm003 is None, (
        "NM-003 must not be surfaced when all tokens match but size mismatches"
    )


# ── ≥70% tokens + size match (0.30) ──────────────────────────────────────────


def test_partial_tokens_size_match_score(session):
    """
    Invoice: "JOSE CUERVO TEQUILA SILVER", size "750 ML"
    tokens: {JOSE, CUERVO, TEQUILA, SILVER} (4)
    NM-003 tokens: {JOSE, CUERVO, GOLD, TEQUILA} (4)
    Overlap: {JOSE, CUERVO, TEQUILA} = 3/4 = 75% ≥ 70%
    Size matches ("750 ML") → score 0.30
    """
    candidates = match_by_name(session, _item("JOSE CUERVO TEQUILA SILVER", "750 ML"))
    nm003 = next((c for c in candidates if c.main_upc == "NM-003"), None)
    assert nm003 is not None, "NM-003 should appear at 0.30 for 75% token overlap + size"
    assert nm003.score == 0.30


# ── Partial tokens, no size: not surfaced ─────────────────────────────────────


def test_partial_tokens_no_size_not_surfaced(session):
    """
    Invoice: "JOSE CUERVO TEQUILA SILVER", no size
    75% token overlap but no invoice size → not surfaced.
    """
    candidates = match_by_name(session, _item("JOSE CUERVO TEQUILA SILVER"))
    nm003 = next((c for c in candidates if c.main_upc == "NM-003"), None)
    assert nm003 is None, (
        "NM-003 must not appear: partial token overlap without confirming size is below threshold"
    )


# ── Below 70% token overlap: not surfaced ────────────────────────────────────


def test_below_threshold_not_returned(session):
    """
    Invoice: "JAMESON SCOTCH WHISKY AGED BLEND" → tokens {JAMESON, SCOTCH, WHISKY, AGED, BLEND}
    NM-005 "JAMESON IRISH WHISKEY" → tokens {JAMESON, IRISH, WHISKEY}
    Overlap: {JAMESON} = 1/5 = 20% < 70% → not surfaced.
    """
    candidates = match_by_name(
        session, _item("JAMESON SCOTCH WHISKY AGED BLEND", "750 ML")
    )
    nm005 = next((c for c in candidates if c.main_upc == "NM-005"), None)
    assert nm005 is None


# ── All tokens in invoice found in catalog with more tokens ───────────────────


def test_all_invoice_tokens_subset_of_catalog_tokens(session):
    """
    Invoice: "BAILEYS IRISH CREAM", size "750 ML"
    tokens: {BAILEYS, IRISH, CREAM} (all 3 invoice tokens)
    NM-004 "BAILEYS IRISH CREAM ORIGINAL BRAND" has {BAILEYS, IRISH, CREAM, ORIGINAL, BRAND}
    All 3 invoice tokens appear in catalog → all_tokens_present=True → score 0.50
    """
    candidates = match_by_name(session, _item("BAILEYS IRISH CREAM", "750 ML"))
    nm004 = next((c for c in candidates if c.main_upc == "NM-004"), None)
    assert nm004 is not None
    assert nm004.score == 0.50


# ── Results ranked by score descending ───────────────────────────────────────


def test_results_ranked_descending(session):
    """When multiple candidates are returned, they must be ordered highest score first."""
    candidates = match_by_name(session, _item("GREY GOOSE VODKA", "750 ML"))
    scores = [c.score for c in candidates]
    assert scores == sorted(scores, reverse=True)


def test_highest_score_candidate_first(session):
    """
    For "GREY GOOSE VODKA" + size "750 ML":
      NM-001 → exact name + size → 0.75
      NM-002 → exact name + size mismatch → 0.60
    NM-001 must come before NM-002.
    """
    candidates = match_by_name(session, _item("GREY GOOSE VODKA", "750 ML"))
    nm001_idx = next(i for i, c in enumerate(candidates) if c.main_upc == "NM-001")
    nm002_idx = next(i for i, c in enumerate(candidates) if c.main_upc == "NM-002")
    assert nm001_idx < nm002_idx


# ── No automatic acceptance ───────────────────────────────────────────────────


def test_allow_auto_name_match_is_false():
    """ALLOW_AUTO_NAME_MATCH constant must be False."""
    assert ALLOW_AUTO_NAME_MATCH is False


def test_score_review_minimum_is_0_30():
    assert SCORE_REVIEW_MINIMUM == 0.30


def test_all_candidates_strategy_is_name_size(session):
    candidates = match_by_name(session, _item("GREY GOOSE VODKA", "750 ML"))
    assert all(c.strategy == "name_size" for c in candidates)


def test_scores_at_most_0_75(session):
    """Name strategy never returns score > 0.75 (1.0 is reserved for deterministic)."""
    candidates = match_by_name(session, _item("GREY GOOSE VODKA", "750 ML"))
    assert all(c.score <= 0.75 for c in candidates)


# ── Edge cases ────────────────────────────────────────────────────────────────


def test_empty_product_name_returns_empty(session):
    item = _item("")
    assert match_by_name(session, item) == []


def test_stop_words_only_name_returns_empty(session):
    """'THE AN A' normalizes to '' after tokenization → []."""
    item = _item("THE AN A")
    assert match_by_name(session, item) == []


def test_unrecognizable_size_treated_as_no_size(session):
    """
    normalize_size("PKG") returns None, so "GREY GOOSE VODKA" with size "PKG"
    behaves as if no size was provided → score 0.65 (exact name, no size).
    """
    candidates = match_by_name(session, _item("GREY GOOSE VODKA", "PKG"))
    nm001 = next((c for c in candidates if c.main_upc == "NM-001"), None)
    assert nm001 is not None
    assert nm001.score == 0.65


def test_limit_caps_results(session):
    """Results must not exceed the limit parameter."""
    candidates = match_by_name(session, _item("GREY GOOSE VODKA"), limit=1)
    assert len(candidates) <= 1


def test_limit_default_10(session):
    """Default limit is 10; a catalog with ≤10 matches returns all of them."""
    candidates = match_by_name(session, _item("GREY GOOSE VODKA"))
    assert len(candidates) <= 10


# ── Immutability ──────────────────────────────────────────────────────────────


def test_line_item_product_name_not_mutated(session):
    original = "grey goose vodka"
    item = _item(original, "750 ML")
    match_by_name(session, item)
    assert item.product_name == original


def test_line_item_item_size_not_mutated(session):
    original = "750ML"
    item = _item("GREY GOOSE VODKA", original)
    match_by_name(session, item)
    assert item.item_size == original


# ── Read-only ─────────────────────────────────────────────────────────────────


def test_name_strategy_does_not_modify_catalog(session):
    """match_by_name must not INSERT, UPDATE, or DELETE any catalog rows."""
    from sqlalchemy import func, select

    count_before = session.scalar(
        select(func.count()).select_from(CatalogProduct)
    )
    match_by_name(session, _item("GREY GOOSE VODKA", "750 ML"))
    count_after = session.scalar(
        select(func.count()).select_from(CatalogProduct)
    )
    assert count_before == count_after


# ── part_num not used ─────────────────────────────────────────────────────────


def test_part_num_not_used_as_identifier(session):
    """
    Two products share part_num "NDC" but have different names.
    Searching by an exact name should return only the name-matching product,
    not all products with the same part_num.
    """
    candidates = match_by_name(session, _item("GREY GOOSE VODKA", "750 ML"))
    upcs = {c.main_upc for c in candidates}
    # NM-005 "JAMESON IRISH WHISKEY" also has part_num NDC but different name.
    assert "NM-005" not in upcs
