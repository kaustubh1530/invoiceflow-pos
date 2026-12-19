"""
Tests for app/pos/matching/models.py.

Covers:
- MatchStatus enum values and string identity
- MatchCandidate construction and field access
- MatchResult construction across all five statuses
- Immutability: UniversalLineItem is never mutated by wrapping in MatchResult
- Correct use of model_copy() to populate matched fields without mutation
"""

import pytest

from app.models.line_item import UniversalLineItem
from app.pos.matching.models import MatchCandidate, MatchResult, MatchStatus


# ── Helpers ───────────────────────────────────────────────────────────────────


def make_candidate(
    catalog_product_id: int = 1,
    main_upc: str = "01234567890",
    item_name: str = "GREY GOOSE VODKA",
    size_name: str | None = "750 ML",
    score: float = 1.0,
    strategy: str = "upc_exact",
    explanation: str = "Exact UPC match.",
) -> MatchCandidate:
    return MatchCandidate(
        catalog_product_id=catalog_product_id,
        main_upc=main_upc,
        item_name=item_name,
        size_name=size_name,
        score=score,
        strategy=strategy,
        explanation=explanation,
    )


def make_line_item(product_name: str = "GREY GOOSE VODKA") -> UniversalLineItem:
    return UniversalLineItem(product_name=product_name)


# ── Group 1: MatchStatus ──────────────────────────────────────────────────────


class TestMatchStatus:
    def test_matched_value(self):
        assert MatchStatus.MATCHED == "matched"

    def test_conflict_value(self):
        assert MatchStatus.CONFLICT == "conflict"

    def test_ambiguous_value(self):
        assert MatchStatus.AMBIGUOUS == "ambiguous"

    def test_review_value(self):
        assert MatchStatus.REVIEW == "review"

    def test_no_match_value(self):
        assert MatchStatus.NO_MATCH == "no_match"

    def test_all_five_statuses_exist(self):
        statuses = {s.value for s in MatchStatus}
        assert statuses == {"matched", "conflict", "ambiguous", "review", "no_match"}

    def test_is_string_enum(self):
        assert isinstance(MatchStatus.MATCHED, str)

    def test_comparison_with_string(self):
        assert MatchStatus.MATCHED == "matched"
        assert MatchStatus.NO_MATCH != "matched"


# ── Group 2: MatchCandidate ───────────────────────────────────────────────────


class TestMatchCandidate:
    def test_construction_stores_all_fields(self):
        c = make_candidate(
            catalog_product_id=42,
            main_upc="01234567890",
            item_name="TEST VODKA",
            size_name="750 ML",
            score=1.0,
            strategy="upc_exact",
            explanation="Matched on exact UPC.",
        )
        assert c.catalog_product_id == 42
        assert c.main_upc == "01234567890"
        assert c.item_name == "TEST VODKA"
        assert c.size_name == "750 ML"
        assert c.score == 1.0
        assert c.strategy == "upc_exact"
        assert c.explanation == "Matched on exact UPC."

    def test_size_name_can_be_none(self):
        c = make_candidate(size_name=None)
        assert c.size_name is None

    def test_score_can_be_fractional(self):
        c = make_candidate(score=0.75)
        assert c.score == 0.75

    def test_leading_zero_upc_preserved(self):
        c = make_candidate(main_upc="00051307289")
        assert c.main_upc == "00051307289"
        assert c.main_upc.startswith("000")

    def test_non_numeric_upc_preserved(self):
        c = make_candidate(main_upc="HOUSE-001")
        assert c.main_upc == "HOUSE-001"

    def test_strategy_upc_variant_allowed(self):
        c = make_candidate(strategy="upc_variant")
        assert c.strategy == "upc_variant"


# ── Group 3: MatchResult — MATCHED ───────────────────────────────────────────


class TestMatchResultMatched:
    def test_matched_status(self):
        item = make_line_item()
        candidate = make_candidate()
        result = MatchResult(
            line_item=item,
            status=MatchStatus.MATCHED,
            matched_candidate=candidate,
            strategy_used="upc_exact",
        )
        assert result.status == MatchStatus.MATCHED

    def test_matched_candidate_is_set(self):
        item = make_line_item()
        candidate = make_candidate()
        result = MatchResult(
            line_item=item,
            status=MatchStatus.MATCHED,
            matched_candidate=candidate,
            strategy_used="upc_exact",
        )
        assert result.matched_candidate is candidate

    def test_matched_conflict_candidates_empty(self):
        result = MatchResult(
            line_item=make_line_item(),
            status=MatchStatus.MATCHED,
            matched_candidate=make_candidate(),
        )
        assert result.conflict_candidates == []

    def test_matched_review_candidates_empty(self):
        result = MatchResult(
            line_item=make_line_item(),
            status=MatchStatus.MATCHED,
            matched_candidate=make_candidate(),
        )
        assert result.review_candidates == []

    def test_strategy_used_stored(self):
        result = MatchResult(
            line_item=make_line_item(),
            status=MatchStatus.MATCHED,
            matched_candidate=make_candidate(),
            strategy_used="supplier_map+upc_exact",
        )
        assert result.strategy_used == "supplier_map+upc_exact"


# ── Group 4: MatchResult — CONFLICT ──────────────────────────────────────────


class TestMatchResultConflict:
    def test_conflict_status(self):
        result = MatchResult(
            line_item=make_line_item(),
            status=MatchStatus.CONFLICT,
            conflict_candidates=[make_candidate(catalog_product_id=1),
                                  make_candidate(catalog_product_id=2)],
        )
        assert result.status == MatchStatus.CONFLICT

    def test_conflict_has_two_candidates(self):
        c1 = make_candidate(catalog_product_id=1, strategy="supplier_map")
        c2 = make_candidate(catalog_product_id=2, strategy="upc_exact")
        result = MatchResult(
            line_item=make_line_item(),
            status=MatchStatus.CONFLICT,
            conflict_candidates=[c1, c2],
        )
        assert len(result.conflict_candidates) == 2

    def test_conflict_matched_candidate_is_none(self):
        result = MatchResult(
            line_item=make_line_item(),
            status=MatchStatus.CONFLICT,
            conflict_candidates=[make_candidate(catalog_product_id=1),
                                  make_candidate(catalog_product_id=2)],
        )
        assert result.matched_candidate is None

    def test_conflict_candidates_contain_distinct_product_ids(self):
        c1 = make_candidate(catalog_product_id=10)
        c2 = make_candidate(catalog_product_id=20)
        result = MatchResult(
            line_item=make_line_item(),
            status=MatchStatus.CONFLICT,
            conflict_candidates=[c1, c2],
        )
        ids = {c.catalog_product_id for c in result.conflict_candidates}
        assert len(ids) == 2


# ── Group 5: MatchResult — REVIEW ────────────────────────────────────────────


class TestMatchResultReview:
    def test_review_status(self):
        result = MatchResult(
            line_item=make_line_item(),
            status=MatchStatus.REVIEW,
            review_candidates=[make_candidate(score=0.75, strategy="name_size")],
            strategy_used="name_size",
        )
        assert result.status == MatchStatus.REVIEW

    def test_review_matched_candidate_is_none(self):
        result = MatchResult(
            line_item=make_line_item(),
            status=MatchStatus.REVIEW,
            review_candidates=[make_candidate(score=0.75)],
        )
        assert result.matched_candidate is None

    def test_review_upc_variant_uses_review_not_matched(self):
        # UPC variant matches must produce REVIEW, not MATCHED.
        variant_candidate = make_candidate(score=1.0, strategy="upc_variant")
        result = MatchResult(
            line_item=make_line_item(),
            status=MatchStatus.REVIEW,
            review_candidates=[variant_candidate],
            strategy_used="upc_variant",
        )
        assert result.status == MatchStatus.REVIEW
        assert result.matched_candidate is None
        assert result.review_candidates[0].strategy == "upc_variant"


# ── Group 6: MatchResult — AMBIGUOUS ─────────────────────────────────────────


class TestMatchResultAmbiguous:
    def test_ambiguous_status(self):
        result = MatchResult(
            line_item=make_line_item(),
            status=MatchStatus.AMBIGUOUS,
            review_candidates=[
                make_candidate(catalog_product_id=1, score=0.75),
                make_candidate(catalog_product_id=2, score=0.72),
            ],
            strategy_used="name_size",
        )
        assert result.status == MatchStatus.AMBIGUOUS

    def test_ambiguous_has_multiple_review_candidates(self):
        result = MatchResult(
            line_item=make_line_item(),
            status=MatchStatus.AMBIGUOUS,
            review_candidates=[
                make_candidate(catalog_product_id=1, score=0.75),
                make_candidate(catalog_product_id=2, score=0.72),
            ],
        )
        assert len(result.review_candidates) >= 2

    def test_ambiguous_matched_candidate_is_none(self):
        result = MatchResult(
            line_item=make_line_item(),
            status=MatchStatus.AMBIGUOUS,
            review_candidates=[make_candidate(score=0.75),
                                make_candidate(score=0.72)],
        )
        assert result.matched_candidate is None


# ── Group 7: MatchResult — NO_MATCH ──────────────────────────────────────────


class TestMatchResultNoMatch:
    def test_no_match_status(self):
        result = MatchResult(
            line_item=make_line_item(),
            status=MatchStatus.NO_MATCH,
        )
        assert result.status == MatchStatus.NO_MATCH

    def test_no_match_all_candidate_lists_empty(self):
        result = MatchResult(
            line_item=make_line_item(),
            status=MatchStatus.NO_MATCH,
        )
        assert result.matched_candidate is None
        assert result.conflict_candidates == []
        assert result.review_candidates == []

    def test_no_match_strategy_used_is_none(self):
        result = MatchResult(
            line_item=make_line_item(),
            status=MatchStatus.NO_MATCH,
        )
        assert result.strategy_used is None


# ── Group 8: Immutability ─────────────────────────────────────────────────────


class TestImmutability:
    def test_line_item_not_mutated_by_match_result(self):
        item = UniversalLineItem(product_name="GREY GOOSE VODKA")
        assert item.matched_pos_sku is None
        assert item.matched_pos_product_id is None

        # Wrapping in MatchResult must not change the original item.
        MatchResult(
            line_item=item,
            status=MatchStatus.MATCHED,
            matched_candidate=make_candidate(catalog_product_id=99),
        )

        assert item.matched_pos_sku is None
        assert item.matched_pos_product_id is None

    def test_model_copy_creates_new_instance(self):
        item = UniversalLineItem(product_name="GREY GOOSE VODKA")
        enriched = item.model_copy(update={
            "matched_pos_sku": "GGV-750",
            "matched_pos_product_id": 42,
        })

        # Original unchanged.
        assert item.matched_pos_sku is None
        assert item.matched_pos_product_id is None

        # New instance has the values.
        assert enriched.matched_pos_sku == "GGV-750"
        assert enriched.matched_pos_product_id == 42

    def test_model_copy_preserves_original_extraction_fields(self):
        item = UniversalLineItem(
            product_name="GREY GOOSE VODKA",
            upc_or_barcode="012345678905",
            bottle_quantity=12,
        )
        enriched = item.model_copy(update={"matched_pos_sku": "GGV-750"})

        assert enriched.product_name == "GREY GOOSE VODKA"
        assert enriched.upc_or_barcode == "012345678905"
        assert enriched.bottle_quantity == 12

    def test_line_item_in_result_is_same_object(self):
        item = make_line_item()
        result = MatchResult(line_item=item, status=MatchStatus.NO_MATCH)
        assert result.line_item is item
