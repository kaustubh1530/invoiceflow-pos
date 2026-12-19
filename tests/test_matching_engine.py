"""
Tests for app/pos/matching/engine.py — ProductMatcher.

Catalog layout (module-scoped in-memory SQLite)
────────────────────────────────────────────────
  product_alpha    ALPHA-001       "ALPHA VODKA"      "750 ML"   (non-numeric UPC)
  product_beta     012345678905    "BETA VODKA"       "750 ML"   (valid 12-digit exact)
  product_gamma    01234567890     "GAMMA VODKA"      "750 ML"   (11-digit variant of beta)
  product_delta    DELTA-001       "DELTA WHISKEY"    "750 ML"   (name-matchable)
  product_delta_b  DELTA-BIG-001   "DELTA WHISKEY"    "1.75 L"   (same name, diff size)
  product_sole     SOLE-001        "SOLE BRANDY"      "750 ML"   (unique name)
  product_twin1    TWIN-001        "TWIN VODKA"       "750 ML"   (identical to twin2)
  product_twin2    TWIN-002        "TWIN VODKA"       "750 ML"   (identical to twin1)

Supplier mappings (module-scoped)
──────────────────────────────────
  "breakthru" / "ITEM-ALPHA"  → product_alpha   (supplier-map-only tests)
  "breakthru" / "ITEM-BETA"   → product_beta    (map + exact-UPC agree)
  "southern"  / "ITEM-DELTA"  → product_delta   (different-supplier isolation)

Decision paths covered
──────────────────────
  Step 1  — exact UPC + map, same product      → MATCHED  "supplier_map+upc_exact"
  Step 2  — exact UPC + map, diff products     → CONFLICT "conflict"
  Step 3  — exact UPC only                     → MATCHED  "upc_exact"
  Step 4  — map only, no variants              → MATCHED  "supplier_map"
  Step 4b — map + variants, all agree          → MATCHED  "supplier_map"
  Step 4c — map + variants, any differ         → REVIEW   "supplier_map+upc_variant_review"
  Step 5  — variants only                      → REVIEW   "upc_variant"
  Step 6a — name, single candidate             → REVIEW   "name_size"
  Step 6b — name, multiple, gap > 0.05         → REVIEW   "name_size"
  Step 6c — name, multiple, gap ≤ 0.05         → AMBIGUOUS "name_size"
  Step 6d — name, no candidates                → NO_MATCH
"""

from datetime import datetime, timezone
from unittest.mock import patch

import pytest
from sqlalchemy.orm import Session

from app.models.line_item import UniversalLineItem
from app.pos.catalog.database import create_catalog_engine
from app.pos.catalog.models import CatalogProduct
from app.pos.matching.engine import SCORE_AMBIGUOUS_GAP, ProductMatcher
from app.pos.matching.models import MatchCandidate, MatchStatus
from app.pos.matching.supplier_map.repository import create_mapping
from app.pos.matching.strategies.upc import SCORE_UPC_VARIANT


# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def engine():
    return create_catalog_engine("sqlite:///:memory:")


@pytest.fixture(scope="module")
def _populate(engine):
    """
    Insert all catalog products and supplier mappings into the module engine.
    Uses a committed transaction so all function-scoped sessions can read them.
    """
    with Session(engine) as s:
        now = datetime.now(timezone.utc)

        # UPC-matchable products
        alpha = CatalogProduct(
            main_upc="ALPHA-001", item_name="ALPHA VODKA",
            size_name="750 ML", part_num=None,
            source_filename="test", imported_at=now,
        )
        beta = CatalogProduct(
            main_upc="012345678905", item_name="BETA VODKA",
            size_name="750 ML", part_num=None,
            source_filename="test", imported_at=now,
        )
        gamma = CatalogProduct(
            main_upc="01234567890", item_name="GAMMA VODKA",
            size_name="750 ML", part_num=None,
            source_filename="test", imported_at=now,
        )

        # Name-matchable products
        delta = CatalogProduct(
            main_upc="DELTA-001", item_name="DELTA WHISKEY",
            size_name="750 ML", part_num=None,
            source_filename="test", imported_at=now,
        )
        delta_big = CatalogProduct(
            main_upc="DELTA-BIG-001", item_name="DELTA WHISKEY",
            size_name="1.75 L", part_num=None,
            source_filename="test", imported_at=now,
        )
        sole = CatalogProduct(
            main_upc="SOLE-001", item_name="SOLE BRANDY",
            size_name="750 ML", part_num=None,
            source_filename="test", imported_at=now,
        )
        twin1 = CatalogProduct(
            main_upc="TWIN-001", item_name="TWIN VODKA",
            size_name="750 ML", part_num=None,
            source_filename="test", imported_at=now,
        )
        twin2 = CatalogProduct(
            main_upc="TWIN-002", item_name="TWIN VODKA",
            size_name="750 ML", part_num=None,
            source_filename="test", imported_at=now,
        )

        s.add_all([alpha, beta, gamma, delta, delta_big, sole, twin1, twin2])
        s.flush()

        # Supplier mappings
        create_mapping(s, supplier_id="breakthru", supplier_item_num="ITEM-ALPHA",
                       catalog_product_id=alpha.id, verified_by="test_setup")
        create_mapping(s, supplier_id="breakthru", supplier_item_num="ITEM-BETA",
                       catalog_product_id=beta.id, verified_by="test_setup")
        create_mapping(s, supplier_id="southern", supplier_item_num="ITEM-DELTA",
                       catalog_product_id=delta.id, verified_by="test_setup")

        s.commit()


@pytest.fixture()
def session(engine, _populate):
    with Session(engine) as s:
        s.begin()
        try:
            yield s
        finally:
            s.rollback()


def _item(
    *,
    product_name: str = "TEST PRODUCT",
    upc: str | None = None,
    supplier_item_number: str | None = None,
    item_size: str | None = None,
) -> UniversalLineItem:
    return UniversalLineItem(
        product_name=product_name,
        upc_or_barcode=upc,
        supplier_item_number=supplier_item_number,
        item_size=item_size,
    )


def _matcher(session) -> ProductMatcher:
    return ProductMatcher(session)


# ── Step 3: exact UPC only ────────────────────────────────────────────────────


def test_exact_upc_only_returns_matched(session):
    item = _item(upc="012345678905")
    result = _matcher(session).match(item)
    assert result.status == MatchStatus.MATCHED


def test_exact_upc_only_strategy(session):
    item = _item(upc="012345678905")
    result = _matcher(session).match(item)
    assert result.strategy_used == "upc_exact"


def test_exact_upc_only_matched_candidate_set(session):
    item = _item(upc="012345678905")
    result = _matcher(session).match(item)
    assert result.matched_candidate is not None
    assert result.matched_candidate.main_upc == "012345678905"
    assert result.matched_candidate.item_name == "BETA VODKA"


def test_exact_upc_only_score_is_1(session):
    item = _item(upc="012345678905")
    result = _matcher(session).match(item)
    assert result.matched_candidate.score == 1.0


def test_exact_upc_matched_no_conflict_or_review_candidates(session):
    item = _item(upc="012345678905")
    result = _matcher(session).match(item)
    assert result.conflict_candidates == []
    assert result.review_candidates == []


def test_exact_upc_matched_when_supplier_id_provided_but_no_mapping(session):
    """
    supplier_id is provided, but the invoice's supplier_item_number has no
    registered mapping.  The map strategy returns None; the engine must still
    return MATCHED via the exact UPC path.

    This covers the realistic case where UPC resolution is available before
    a supplier mapping has been created for a given item number.
    """
    item = _item(upc="012345678905", supplier_item_number="NONEXISTENT-XYZ")
    result = _matcher(session).match(item, supplier_id="breakthru")
    assert result.status == MatchStatus.MATCHED
    assert result.strategy_used == "upc_exact"
    assert result.matched_candidate.main_upc == "012345678905"


# ── Step 4: supplier map only ─────────────────────────────────────────────────


def test_supplier_map_only_returns_matched(session):
    item = _item(supplier_item_number="ITEM-ALPHA")
    result = _matcher(session).match(item, supplier_id="breakthru")
    assert result.status == MatchStatus.MATCHED


def test_supplier_map_only_strategy(session):
    item = _item(supplier_item_number="ITEM-ALPHA")
    result = _matcher(session).match(item, supplier_id="breakthru")
    assert result.strategy_used == "supplier_map"


def test_supplier_map_only_matched_candidate_set(session):
    item = _item(supplier_item_number="ITEM-ALPHA")
    result = _matcher(session).match(item, supplier_id="breakthru")
    assert result.matched_candidate is not None
    assert result.matched_candidate.main_upc == "ALPHA-001"
    assert result.matched_candidate.item_name == "ALPHA VODKA"


def test_supplier_map_matched_no_conflict_or_review_candidates(session):
    item = _item(supplier_item_number="ITEM-ALPHA")
    result = _matcher(session).match(item, supplier_id="breakthru")
    assert result.conflict_candidates == []
    assert result.review_candidates == []


# ── Step 1: exact UPC + map agree (same product) ──────────────────────────────


def test_exact_upc_and_map_agree_returns_matched(session):
    # Invoice has UPC "012345678905" (product_beta) AND
    # supplier item "ITEM-BETA" which also maps to product_beta.
    item = _item(upc="012345678905", supplier_item_number="ITEM-BETA")
    result = _matcher(session).match(item, supplier_id="breakthru")
    assert result.status == MatchStatus.MATCHED


def test_exact_upc_and_map_agree_strategy(session):
    item = _item(upc="012345678905", supplier_item_number="ITEM-BETA")
    result = _matcher(session).match(item, supplier_id="breakthru")
    assert result.strategy_used == "supplier_map+upc_exact"


def test_exact_upc_and_map_agree_candidate_is_correct_product(session):
    item = _item(upc="012345678905", supplier_item_number="ITEM-BETA")
    result = _matcher(session).match(item, supplier_id="breakthru")
    assert result.matched_candidate is not None
    assert result.matched_candidate.main_upc == "012345678905"


def test_exact_upc_and_map_agree_no_conflict_candidates(session):
    item = _item(upc="012345678905", supplier_item_number="ITEM-BETA")
    result = _matcher(session).match(item, supplier_id="breakthru")
    assert result.conflict_candidates == []
    assert result.review_candidates == []


# ── Step 2: exact UPC + map disagree (different products) → CONFLICT ──────────


def test_conflict_status(session):
    # UPC "012345678905" → product_beta; "ITEM-ALPHA" map → product_alpha.
    item = _item(upc="012345678905", supplier_item_number="ITEM-ALPHA")
    result = _matcher(session).match(item, supplier_id="breakthru")
    assert result.status == MatchStatus.CONFLICT


def test_conflict_strategy(session):
    item = _item(upc="012345678905", supplier_item_number="ITEM-ALPHA")
    result = _matcher(session).match(item, supplier_id="breakthru")
    assert result.strategy_used == "conflict"


def test_conflict_has_two_candidates(session):
    item = _item(upc="012345678905", supplier_item_number="ITEM-ALPHA")
    result = _matcher(session).match(item, supplier_id="breakthru")
    assert len(result.conflict_candidates) == 2


def test_conflict_matched_candidate_is_none(session):
    item = _item(upc="012345678905", supplier_item_number="ITEM-ALPHA")
    result = _matcher(session).match(item, supplier_id="breakthru")
    assert result.matched_candidate is None


def test_conflict_review_candidates_empty(session):
    item = _item(upc="012345678905", supplier_item_number="ITEM-ALPHA")
    result = _matcher(session).match(item, supplier_id="breakthru")
    assert result.review_candidates == []


def test_conflict_map_candidate_is_first(session):
    """conflict_candidates[0] must be the supplier-map hit."""
    item = _item(upc="012345678905", supplier_item_number="ITEM-ALPHA")
    result = _matcher(session).match(item, supplier_id="breakthru")
    assert result.conflict_candidates[0].strategy == "supplier_map"


def test_conflict_upc_candidate_is_second(session):
    """conflict_candidates[1] must be the exact-UPC hit."""
    item = _item(upc="012345678905", supplier_item_number="ITEM-ALPHA")
    result = _matcher(session).match(item, supplier_id="breakthru")
    assert result.conflict_candidates[1].strategy == "upc_exact"


def test_conflict_candidates_have_distinct_product_ids(session):
    item = _item(upc="012345678905", supplier_item_number="ITEM-ALPHA")
    result = _matcher(session).match(item, supplier_id="breakthru")
    ids = {c.catalog_product_id for c in result.conflict_candidates}
    assert len(ids) == 2


def test_conflict_does_not_silently_prefer_either_source(session):
    """
    Both conflicting sources must be preserved in conflict_candidates.
    Neither should appear in matched_candidate, ensuring no silent auto-selection.
    """
    item = _item(upc="012345678905", supplier_item_number="ITEM-ALPHA")
    result = _matcher(session).match(item, supplier_id="breakthru")
    assert result.matched_candidate is None
    upcs = {c.main_upc for c in result.conflict_candidates}
    assert "012345678905" in upcs  # UPC hit preserved
    assert "ALPHA-001" in upcs     # map hit preserved


# ── Step 4c: map + UPC variant disagree → REVIEW (new rule) ──────────────────


@pytest.fixture(scope="module")
def _engine_4c():
    """
    Fresh engine: product_alpha (ALPHA-001) and product_gamma (01234567890).
    Map: "breakthru"/"SHARED" → product_alpha.
    "012345678905" (12-digit) is NOT in catalog; its variant "01234567890" = product_gamma.
    """
    eng = create_catalog_engine("sqlite:///:memory:")
    with Session(eng) as s:
        now = datetime.now(timezone.utc)
        alpha = CatalogProduct(
            main_upc="ALPHA-001", item_name="ALPHA VODKA", size_name="750 ML",
            part_num=None, source_filename="test", imported_at=now,
        )
        gamma = CatalogProduct(
            main_upc="01234567890", item_name="GAMMA VODKA", size_name="750 ML",
            part_num=None, source_filename="test", imported_at=now,
        )
        s.add_all([alpha, gamma])
        s.flush()
        create_mapping(s, supplier_id="breakthru", supplier_item_num="SHARED",
                       catalog_product_id=alpha.id, verified_by="test_setup")
        s.commit()
    return eng


def test_map_variant_disagree_returns_review(_engine_4c):
    item = _item(upc="012345678905", supplier_item_number="SHARED")
    with Session(_engine_4c) as s:
        result = ProductMatcher(s).match(item, supplier_id="breakthru")
    assert result.status == MatchStatus.REVIEW


def test_map_variant_disagree_strategy(_engine_4c):
    item = _item(upc="012345678905", supplier_item_number="SHARED")
    with Session(_engine_4c) as s:
        result = ProductMatcher(s).match(item, supplier_id="breakthru")
    assert result.strategy_used == "supplier_map+upc_variant_review"


def test_map_variant_disagree_matched_candidate_is_none(_engine_4c):
    item = _item(upc="012345678905", supplier_item_number="SHARED")
    with Session(_engine_4c) as s:
        result = ProductMatcher(s).match(item, supplier_id="breakthru")
    assert result.matched_candidate is None


def test_map_variant_disagree_review_candidates_contains_both(_engine_4c):
    """Map candidate first, then UPC variant — both preserved with correct strategy labels."""
    item = _item(upc="012345678905", supplier_item_number="SHARED")
    with Session(_engine_4c) as s:
        result = ProductMatcher(s).match(item, supplier_id="breakthru")
    assert len(result.review_candidates) == 2
    upcs = [c.main_upc for c in result.review_candidates]
    assert upcs[0] == "ALPHA-001"      # map candidate first
    assert upcs[1] == "01234567890"    # variant second
    # Explicit strategy labels so the UI can render source attribution correctly.
    assert result.review_candidates[0].strategy == "supplier_map"
    assert result.review_candidates[1].strategy == "upc_variant"


def test_map_variant_disagree_is_not_conflict(_engine_4c):
    """CONFLICT is reserved for two deterministic sources; this case must be REVIEW."""
    item = _item(upc="012345678905", supplier_item_number="SHARED")
    with Session(_engine_4c) as s:
        result = ProductMatcher(s).match(item, supplier_id="breakthru")
    assert result.status != MatchStatus.CONFLICT
    assert result.conflict_candidates == []


def test_map_variant_disagree_conflict_candidates_empty(_engine_4c):
    item = _item(upc="012345678905", supplier_item_number="SHARED")
    with Session(_engine_4c) as s:
        result = ProductMatcher(s).match(item, supplier_id="breakthru")
    assert result.conflict_candidates == []


# ── Step 4c: map + multiple disagreeing UPC variants ─────────────────────────


@pytest.fixture(scope="module")
def _engine_4c_multi():
    """
    Fresh engine: product_alpha (ALPHA-002) + two variant products.
    Map: "breakthru"/"MULTI" → product_alpha.
    "012345678905" is NOT in catalog; both its variants are:
      "01234567890" (11-digit) → different product
      "1234567890"  (10-digit) → different product
    Both variants differ from product_alpha → REVIEW with 3 review_candidates.
    """
    eng = create_catalog_engine("sqlite:///:memory:")
    with Session(eng) as s:
        now = datetime.now(timezone.utc)
        alpha = CatalogProduct(
            main_upc="ALPHA-002", item_name="ALPHA VODKA 2", size_name="750 ML",
            part_num=None, source_filename="test", imported_at=now,
        )
        g11 = CatalogProduct(
            main_upc="01234567890", item_name="GAMMA 11", size_name="750 ML",
            part_num=None, source_filename="test", imported_at=now,
        )
        g10 = CatalogProduct(
            main_upc="1234567890", item_name="GAMMA 10", size_name="750 ML",
            part_num=None, source_filename="test", imported_at=now,
        )
        s.add_all([alpha, g11, g10])
        s.flush()
        create_mapping(s, supplier_id="breakthru", supplier_item_num="MULTI",
                       catalog_product_id=alpha.id, verified_by="test_setup")
        s.commit()
    return eng


def test_map_multiple_variants_disagree_returns_review(_engine_4c_multi):
    item = _item(upc="012345678905", supplier_item_number="MULTI")
    with Session(_engine_4c_multi) as s:
        result = ProductMatcher(s).match(item, supplier_id="breakthru")
    assert result.status == MatchStatus.REVIEW
    assert result.strategy_used == "supplier_map+upc_variant_review"


def test_map_multiple_variants_disagree_all_preserved(_engine_4c_multi):
    """
    Map candidate + all 2 variants must all be in review_candidates, in order.
    Map is first (strategy="supplier_map"), then both variants (strategy="upc_variant").
    """
    item = _item(upc="012345678905", supplier_item_number="MULTI")
    with Session(_engine_4c_multi) as s:
        result = ProductMatcher(s).match(item, supplier_id="breakthru")
    assert len(result.review_candidates) == 3  # 1 map + 2 variants
    assert result.review_candidates[0].strategy == "supplier_map"
    assert result.review_candidates[0].main_upc == "ALPHA-002"
    variant_strategies = {c.strategy for c in result.review_candidates[1:]}
    assert variant_strategies == {"upc_variant"}


def test_map_multiple_variants_disagree_no_matched_candidate(_engine_4c_multi):
    item = _item(upc="012345678905", supplier_item_number="MULTI")
    with Session(_engine_4c_multi) as s:
        result = ProductMatcher(s).match(item, supplier_id="breakthru")
    assert result.matched_candidate is None
    assert result.conflict_candidates == []


# ── Step 4b: map + UPC variants all agree → MATCHED ──────────────────────────


@pytest.fixture(scope="module")
def _engine_4b():
    """
    Fresh engine: ONLY product_gamma (01234567890).
    "012345678905" (12-digit exact) is NOT in catalog.
    Map: "breakthru"/"ITEM-G" → product_gamma.
    Invoice UPC "012345678905" → variant "01234567890" = product_gamma.
    Map and variant identify the same product → MATCHED.
    """
    eng = create_catalog_engine("sqlite:///:memory:")
    with Session(eng) as s:
        gamma = CatalogProduct(
            main_upc="01234567890", item_name="GAMMA VODKA", size_name="750 ML",
            part_num=None, source_filename="test",
            imported_at=datetime.now(timezone.utc),
        )
        s.add(gamma)
        s.flush()
        create_mapping(s, supplier_id="breakthru", supplier_item_num="ITEM-G",
                       catalog_product_id=gamma.id, verified_by="test_setup")
        s.commit()
    return eng


def test_map_variant_agree_returns_matched(_engine_4b):
    item = _item(upc="012345678905", supplier_item_number="ITEM-G")
    with Session(_engine_4b) as s:
        result = ProductMatcher(s).match(item, supplier_id="breakthru")
    assert result.status == MatchStatus.MATCHED


def test_map_variant_agree_strategy(_engine_4b):
    item = _item(upc="012345678905", supplier_item_number="ITEM-G")
    with Session(_engine_4b) as s:
        result = ProductMatcher(s).match(item, supplier_id="breakthru")
    assert result.strategy_used == "supplier_map"


def test_map_variant_agree_matched_candidate_set(_engine_4b):
    item = _item(upc="012345678905", supplier_item_number="ITEM-G")
    with Session(_engine_4b) as s:
        result = ProductMatcher(s).match(item, supplier_id="breakthru")
    assert result.matched_candidate is not None
    assert result.matched_candidate.main_upc == "01234567890"
    # matched_candidate comes from the verified supplier map (score=1.0).
    assert result.matched_candidate.score == 1.0


def test_map_variant_agree_no_review_or_conflict_candidates(_engine_4b):
    item = _item(upc="012345678905", supplier_item_number="ITEM-G")
    with Session(_engine_4b) as s:
        result = ProductMatcher(s).match(item, supplier_id="breakthru")
    assert result.conflict_candidates == []
    assert result.review_candidates == []


# ── Step 5: UPC variants only ─────────────────────────────────────────────────


def test_upc_variant_only_returns_review():
    # Use a 12-digit UPC whose exact form is NOT in catalog but whose 11-digit
    # variant IS: "712345678904" → "71234567890".
    eng = create_catalog_engine("sqlite:///:memory:")
    with Session(eng) as s:
        s.add(CatalogProduct(
            main_upc="71234567890", item_name="DELTA VODKA",
            size_name="750 ML", part_num=None,
            source_filename="test", imported_at=datetime.now(timezone.utc),
        ))
        s.commit()
    with Session(eng) as s:
        item = _item(upc="712345678904")
        result = ProductMatcher(s).match(item)
    assert result.status == MatchStatus.REVIEW


def test_upc_variant_only_strategy():
    eng = create_catalog_engine("sqlite:///:memory:")
    with Session(eng) as s:
        s.add(CatalogProduct(
            main_upc="71234567890", item_name="DELTA VODKA",
            size_name="750 ML", part_num=None,
            source_filename="test", imported_at=datetime.now(timezone.utc),
        ))
        s.commit()
    with Session(eng) as s:
        result = ProductMatcher(s).match(_item(upc="712345678904"))
    assert result.strategy_used == "upc_variant"


def test_upc_variant_only_matched_candidate_is_none():
    eng = create_catalog_engine("sqlite:///:memory:")
    with Session(eng) as s:
        s.add(CatalogProduct(
            main_upc="71234567890", item_name="DELTA VODKA",
            size_name="750 ML", part_num=None,
            source_filename="test", imported_at=datetime.now(timezone.utc),
        ))
        s.commit()
    with Session(eng) as s:
        result = ProductMatcher(s).match(_item(upc="712345678904"))
    assert result.matched_candidate is None


def test_upc_variant_candidate_score():
    eng = create_catalog_engine("sqlite:///:memory:")
    with Session(eng) as s:
        s.add(CatalogProduct(
            main_upc="71234567890", item_name="DELTA VODKA",
            size_name="750 ML", part_num=None,
            source_filename="test", imported_at=datetime.now(timezone.utc),
        ))
        s.commit()
    with Session(eng) as s:
        result = ProductMatcher(s).match(_item(upc="712345678904"))
    assert len(result.review_candidates) == 1
    assert result.review_candidates[0].score == SCORE_UPC_VARIANT
    assert result.review_candidates[0].score < 1.0


def test_multiple_upc_variants_all_in_review():
    """
    "012345678905" has two variants: "01234567890" (11-digit) and "1234567890" (10-digit).
    Use a fresh engine so both variants are in catalog but the exact 12-digit form is not.
    """
    eng = create_catalog_engine("sqlite:///:memory:")
    with Session(eng) as s:
        s.add_all([
            CatalogProduct(
                main_upc="01234567890", item_name="VODKA 11",
                size_name="750 ML", part_num=None,
                source_filename="test", imported_at=datetime.now(timezone.utc),
            ),
            CatalogProduct(
                main_upc="1234567890", item_name="VODKA 10",
                size_name="750 ML", part_num=None,
                source_filename="test", imported_at=datetime.now(timezone.utc),
            ),
        ])
        s.commit()
    with Session(eng) as s:
        result = ProductMatcher(s).match(_item(upc="012345678905"))
    assert result.status == MatchStatus.REVIEW
    assert len(result.review_candidates) == 2
    strategies = {c.strategy for c in result.review_candidates}
    assert strategies == {"upc_variant"}


# ── Step 6a: name — single candidate → REVIEW ────────────────────────────────


def test_name_single_candidate_returns_review(session):
    item = _item(product_name="SOLE BRANDY", item_size="750 ML")
    result = _matcher(session).match(item)
    assert result.status == MatchStatus.REVIEW


def test_name_single_candidate_strategy(session):
    item = _item(product_name="SOLE BRANDY", item_size="750 ML")
    result = _matcher(session).match(item)
    assert result.strategy_used == "name_size"


def test_name_single_candidate_matched_candidate_is_none(session):
    item = _item(product_name="SOLE BRANDY", item_size="750 ML")
    result = _matcher(session).match(item)
    assert result.matched_candidate is None


def test_name_single_candidate_in_review_candidates(session):
    item = _item(product_name="SOLE BRANDY", item_size="750 ML")
    result = _matcher(session).match(item)
    assert len(result.review_candidates) == 1
    assert result.review_candidates[0].main_upc == "SOLE-001"


# ── Step 6b: name — multiple candidates, gap > SCORE_AMBIGUOUS_GAP → REVIEW ───


def test_name_multiple_large_gap_returns_review(session):
    """
    "DELTA WHISKEY" "750 ML":
      product_delta     → 0.75  (exact name + exact size)
      product_delta_big → 0.60  (exact name, size mismatch)
      gap = 0.15 > 0.05 → REVIEW
    """
    item = _item(product_name="DELTA WHISKEY", item_size="750 ML")
    result = _matcher(session).match(item)
    assert result.status == MatchStatus.REVIEW


def test_name_multiple_large_gap_top_candidate_first(session):
    item = _item(product_name="DELTA WHISKEY", item_size="750 ML")
    result = _matcher(session).match(item)
    assert result.review_candidates[0].score >= result.review_candidates[1].score


def test_name_multiple_large_gap_no_matched_candidate(session):
    item = _item(product_name="DELTA WHISKEY", item_size="750 ML")
    result = _matcher(session).match(item)
    assert result.matched_candidate is None


# ── Step 6c: name — multiple candidates, gap ≤ SCORE_AMBIGUOUS_GAP → AMBIGUOUS


def test_name_ambiguous_status(session):
    """
    "TWIN VODKA" "750 ML":
      product_twin1 → 0.75 (exact name + exact size)
      product_twin2 → 0.75 (exact name + exact size)
      gap = 0.0 ≤ 0.05 → AMBIGUOUS
    """
    item = _item(product_name="TWIN VODKA", item_size="750 ML")
    result = _matcher(session).match(item)
    assert result.status == MatchStatus.AMBIGUOUS


def test_name_ambiguous_strategy(session):
    item = _item(product_name="TWIN VODKA", item_size="750 ML")
    result = _matcher(session).match(item)
    assert result.strategy_used == "name_size"


def test_name_ambiguous_matched_candidate_is_none(session):
    item = _item(product_name="TWIN VODKA", item_size="750 ML")
    result = _matcher(session).match(item)
    assert result.matched_candidate is None


def test_name_ambiguous_has_multiple_review_candidates(session):
    item = _item(product_name="TWIN VODKA", item_size="750 ML")
    result = _matcher(session).match(item)
    assert len(result.review_candidates) >= 2


def test_name_ambiguous_equal_scores(session):
    """
    Two catalog products with identical names and the same invoice size both score
    0.75.  gap = 0.0 ≤ SCORE_AMBIGUOUS_GAP → AMBIGUOUS.

    Note on the exact 0.05 boundary: the name strategy's discrete scoring levels
    are 0.75, 0.65, 0.60, 0.50, 0.40, 0.30.  To produce a gap of exactly 0.05
    we would need one candidate at 0.65 (exact name, no parseable invoice size)
    and one at 0.60 (exact name, parseable but mismatching size) — but those
    require contradictory invoice-size conditions on the same line item.  The
    boundary between ≤ and < is validated separately via
    test_ambiguous_gap_uses_lte_comparison below.
    """
    eng = create_catalog_engine("sqlite:///:memory:")
    with Session(eng) as s:
        now = datetime.now(timezone.utc)
        s.add_all([
            CatalogProduct(
                main_upc="X-001", item_name="BOUNDARY VODKA",
                size_name="750 ML", part_num=None,
                source_filename="test", imported_at=now,
            ),
            CatalogProduct(
                main_upc="X-002", item_name="BOUNDARY VODKA",
                size_name="750 ML", part_num=None,
                source_filename="test", imported_at=now,
            ),
        ])
        s.commit()
    with Session(eng) as s:
        # Both products score 0.75 (exact name + exact size).  gap = 0.0 → AMBIGUOUS.
        result = ProductMatcher(s).match(_item(product_name="BOUNDARY VODKA",
                                               item_size="750 ML"))
    assert result.status == MatchStatus.AMBIGUOUS


def test_ambiguous_gap_uses_lte_comparison(session):
    """
    Verify that the ambiguity check uses ≤ SCORE_AMBIGUOUS_GAP, not <, and that
    the gap rounding in the engine neutralises IEEE 754 floating-point noise.

    Background: 0.65 - 0.60 evaluates to 0.050000000000000044 in IEEE 754
    double precision — just above the threshold.  Without rounding, this would
    incorrectly produce REVIEW instead of AMBIGUOUS for the adjacent tiers
    0.65 / 0.60.  The engine rounds the gap to 2 decimal places before comparing,
    giving exactly 0.05 ≤ 0.05 → AMBIGUOUS.

    Because the name strategy cannot produce a gap of exactly 0.05 on a real
    invoice item (see test_name_ambiguous_equal_scores for the explanation),
    we patch match_by_name to inject controlled candidates.  This avoids
    exposing any private engine API while directly validating the ≤ boundary
    and the rounding fix.
    """
    def _cand(pid: int, score: float) -> MatchCandidate:
        return MatchCandidate(
            catalog_product_id=pid,
            main_upc=f"TST-{pid:03d}",
            item_name=f"TEST PRODUCT {pid}",
            size_name="750 ML",
            score=score,
            strategy="name_size",
            explanation=f"synthetic candidate score={score}",
        )

    item = _item(product_name="ANYTHING THAT HAS NO UPC OR MAP")

    # gap == SCORE_AMBIGUOUS_GAP (0.65 - 0.60 = 0.05 after rounding) → AMBIGUOUS.
    # Without rounding, raw subtraction gives 0.050000000000000044 > 0.05 → REVIEW.
    candidates_at_boundary = [_cand(1, 0.65), _cand(2, 0.60)]
    with patch("app.pos.matching.engine.match_by_name",
               return_value=candidates_at_boundary):
        result_boundary = _matcher(session).match(item)
    assert result_boundary.status == MatchStatus.AMBIGUOUS, (
        "gap == SCORE_AMBIGUOUS_GAP (after rounding) must be AMBIGUOUS (≤, not <)"
    )

    # gap == 0.10 (0.70 - 0.60) → must be REVIEW (gap > SCORE_AMBIGUOUS_GAP).
    candidates_above = [_cand(1, 0.70), _cand(2, 0.60)]
    with patch("app.pos.matching.engine.match_by_name",
               return_value=candidates_above):
        result_above = _matcher(session).match(item)
    assert result_above.status == MatchStatus.REVIEW, (
        "gap > SCORE_AMBIGUOUS_GAP should be REVIEW"
    )


# ── Step 6d: no name candidates → NO_MATCH ───────────────────────────────────


def test_no_evidence_returns_no_match(session):
    item = _item(product_name="COMPLETELY UNKNOWN PRODUCT ZZZ")
    result = _matcher(session).match(item)
    assert result.status == MatchStatus.NO_MATCH


def test_no_match_all_candidate_lists_empty(session):
    item = _item(product_name="COMPLETELY UNKNOWN PRODUCT ZZZ")
    result = _matcher(session).match(item)
    assert result.matched_candidate is None
    assert result.conflict_candidates == []
    assert result.review_candidates == []


def test_no_match_strategy_used_is_none(session):
    item = _item(product_name="COMPLETELY UNKNOWN PRODUCT ZZZ")
    result = _matcher(session).match(item)
    assert result.strategy_used is None


def test_blank_product_name_tokens_returns_no_match(session):
    """tokenize_name returns empty frozenset → name scan returns [] → NO_MATCH."""
    item = _item(product_name="A")  # single-char token is filtered out
    result = _matcher(session).match(item)
    assert result.status == MatchStatus.NO_MATCH


# ── Supplier ID handling ──────────────────────────────────────────────────────


def test_none_supplier_id_skips_map_strategy(session):
    """With supplier_id=None the map strategy is skipped; UPC/name still run."""
    # Only UPC evidence → MATCHED if UPC found.
    item = _item(upc="012345678905", supplier_item_number="ITEM-BETA")
    result = _matcher(session).match(item, supplier_id=None)
    # Map is skipped → no CONFLICT possible, UPC exact → MATCHED.
    assert result.status == MatchStatus.MATCHED
    assert result.strategy_used == "upc_exact"


def test_blank_supplier_id_skips_map_strategy(session):
    item = _item(upc="012345678905", supplier_item_number="ITEM-BETA")
    result = _matcher(session).match(item, supplier_id="")
    assert result.status == MatchStatus.MATCHED
    assert result.strategy_used == "upc_exact"


def test_whitespace_supplier_id_skips_map_strategy(session):
    item = _item(upc="012345678905", supplier_item_number="ITEM-BETA")
    result = _matcher(session).match(item, supplier_id="   ")
    assert result.status == MatchStatus.MATCHED
    assert result.strategy_used == "upc_exact"


def test_valid_supplier_id_no_mapping_falls_through(session):
    """Valid supplier_id but no mapping registered → engine continues to name."""
    item = _item(product_name="SOLE BRANDY", item_size="750 ML",
                 supplier_item_number="NONEXISTENT-ITEM")
    result = _matcher(session).match(item, supplier_id="breakthru")
    # No UPC, no map hit → name scan → REVIEW (sole brandy matches one product).
    assert result.status == MatchStatus.REVIEW
    assert result.strategy_used == "name_size"


def test_no_upc_falls_through_to_map_then_name(session):
    """Line item with no upc_or_barcode — UPC strategies return early; map + name run."""
    item = _item(product_name="SOLE BRANDY", item_size="750 ML")
    result = _matcher(session).match(item)
    # No UPC, no map → name scan → REVIEW.
    assert result.status == MatchStatus.REVIEW


# ── Name scan not run when deterministic match established ────────────────────


def test_name_scan_bypassed_by_exact_upc(session):
    """
    When exact UPC returns MATCHED the name scan must NOT run.
    Behavioral proof: invoice product_name would match by name ("BETA VODKA"),
    but the final status is MATCHED (not REVIEW), confirming name was bypassed.
    """
    # "BETA VODKA" is in catalog by name and by UPC.
    item = _item(upc="012345678905", product_name="BETA VODKA", item_size="750 ML")
    result = _matcher(session).match(item)
    assert result.status == MatchStatus.MATCHED
    assert result.strategy_used == "upc_exact"
    assert result.review_candidates == []


def test_name_scan_bypassed_by_supplier_map(session):
    """
    When supplier map returns MATCHED the name scan must NOT run.
    Behavioral proof: invoice product_name would name-match ("ALPHA VODKA"),
    but the final status is MATCHED (not REVIEW), confirming name was bypassed.
    """
    item = _item(product_name="ALPHA VODKA", item_size="750 ML",
                 supplier_item_number="ITEM-ALPHA")
    result = _matcher(session).match(item, supplier_id="breakthru")
    assert result.status == MatchStatus.MATCHED
    assert result.strategy_used == "supplier_map"
    assert result.review_candidates == []


# ── Immutability ──────────────────────────────────────────────────────────────


def test_line_item_not_mutated(session):
    original_upc = "012345678905"
    original_name = "BETA VODKA"
    item = _item(upc=original_upc, product_name=original_name)
    _matcher(session).match(item)
    assert item.upc_or_barcode == original_upc
    assert item.product_name == original_name
    assert item.matched_pos_sku is None
    assert item.matched_pos_product_id is None


def test_line_item_in_result_is_same_object(session):
    item = _item(upc="012345678905")
    result = _matcher(session).match(item)
    assert result.line_item is item


# ── Read-only ─────────────────────────────────────────────────────────────────


def test_no_catalog_rows_created(session):
    from sqlalchemy import func, select
    count_before = session.scalar(select(func.count()).select_from(CatalogProduct))
    _matcher(session).match(_item(upc="012345678905"))
    _matcher(session).match(_item(product_name="SOLE BRANDY", item_size="750 ML"))
    _matcher(session).match(_item(product_name="COMPLETELY UNKNOWN ZZZ"))
    count_after = session.scalar(select(func.count()).select_from(CatalogProduct))
    assert count_before == count_after


def test_no_supplier_map_rows_created(session):
    from sqlalchemy import func, select
    from app.pos.matching.supplier_map.models import SupplierProductMap
    count_before = session.scalar(select(func.count()).select_from(SupplierProductMap))
    _matcher(session).match(_item(upc="012345678905", supplier_item_number="ITEM-ALPHA"),
                             supplier_id="breakthru")
    _matcher(session).match(_item(product_name="TWIN VODKA", item_size="750 ML"))
    count_after = session.scalar(select(func.count()).select_from(SupplierProductMap))
    assert count_before == count_after


# ── SCORE_AMBIGUOUS_GAP constant ──────────────────────────────────────────────


def test_score_ambiguous_gap_value():
    assert SCORE_AMBIGUOUS_GAP == 0.05


def test_score_ambiguous_gap_is_float():
    assert isinstance(SCORE_AMBIGUOUS_GAP, float)
