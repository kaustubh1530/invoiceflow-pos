"""
Data models for the Phase 3 product matching engine.

Design rules:
- MatchResult wraps the original UniversalLineItem and is never mutated.
  Downstream callers that need matched_pos_sku / matched_pos_product_id
  populated must create a new UniversalLineItem via:
      item.model_copy(update={"matched_pos_sku": ..., "matched_pos_product_id": ...})
- score is an ordinal ranking signal, not a calibrated probability.
  score=1.0 is reserved for deterministic (exact) matches only.
- matched_candidate is set only when status is MATCHED.
- conflict_candidates holds exactly two candidates when status is CONFLICT.
- review_candidates holds all candidates above SCORE_REVIEW_MINIMUM,
  ranked highest score first, for REVIEW and AMBIGUOUS results.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from app.models.line_item import UniversalLineItem


class MatchStatus(str, Enum):
    """
    Result classification returned by the matching engine.

    MATCHED   — Single deterministic result. Exact UPC hit or confirmed
                supplier map hit with no identifier conflict.
                Auto-acceptance is eligible only for this status.

    CONFLICT  — The verified supplier map and the exact UPC both resolved,
                but to different catalog products. Always requires human
                resolution before use.

    AMBIGUOUS — Multiple name-based candidates are within SCORE_AMBIGUOUS_GAP
                of each other. Human selection required.

    REVIEW    — One name-based candidate above SCORE_REVIEW_MINIMUM, or a
                UPC variant (non-exact) match. Human confirmation required.
                UPC variant matches always produce REVIEW, never MATCHED.

    NO_MATCH  — No candidates above SCORE_REVIEW_MINIMUM were found.
    """

    MATCHED   = "matched"
    CONFLICT  = "conflict"
    AMBIGUOUS = "ambiguous"
    REVIEW    = "review"
    NO_MATCH  = "no_match"


@dataclass
class MatchCandidate:
    """
    One catalog product candidate produced by a matching strategy.

    Fields:
        catalog_product_id  Internal PK from catalog_products.id.
        main_upc            Catalog MainUPC value (string, leading zeros preserved).
        item_name           Catalog ItemName value.
        size_name           Catalog SizeName value, or None if absent.
        score               Ordinal ranking signal in [0.0, 1.0].
                            score=1.0 means deterministic (exact) match only.
                            Lower scores are heuristic — do not treat as probabilities.
        strategy            Identifier for the strategy that produced this candidate:
                            "upc_exact", "upc_variant", "supplier_map",
                            "supplier_map+upc_exact", "name_size".
        explanation         Human-readable description of what matched and what
                            did not (e.g. which variant was used, which tokens
                            matched). Shown in the review UI.
    """

    catalog_product_id: int
    main_upc: str
    item_name: str
    size_name: Optional[str]
    score: float
    strategy: str
    explanation: str


@dataclass
class MatchResult:
    """
    Result of matching one UniversalLineItem against the catalog.

    The original line_item is never mutated by the engine. All matching
    metadata lives in this wrapper.

    Fields:
        line_item            The original extracted line item. Read-only.
        status               One of the five MatchStatus values.
        matched_candidate    Set when status=MATCHED; None otherwise.
        conflict_candidates  Set when status=CONFLICT; contains both conflicting
                             candidates (map hit and UPC hit). Empty otherwise.
        review_candidates    Set when status=REVIEW or AMBIGUOUS; ranked highest
                             score first. Empty for MATCHED, CONFLICT, NO_MATCH.
        strategy_used        The strategy key that produced the final status,
                             or None for NO_MATCH.
    """

    line_item: UniversalLineItem
    status: MatchStatus
    matched_candidate: Optional[MatchCandidate] = None
    conflict_candidates: list[MatchCandidate] = field(default_factory=list)
    review_candidates: list[MatchCandidate] = field(default_factory=list)
    strategy_used: Optional[str] = None
