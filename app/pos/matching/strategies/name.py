"""
Product name and size matching strategy.

Scores every catalog product against the invoice line item using normalized
token overlap and size comparison.  Returns all candidates whose score meets
or exceeds SCORE_REVIEW_MINIMUM, ranked highest score first.

Scoring table
─────────────
All name matches are REVIEW-only.  ALLOW_AUTO_NAME_MATCH is always False.
Scores are ordinal ranking signals, not calibrated probabilities.

    Exact normalized name + size match             0.75
    Exact name, invoice size unavailable           0.65
    Exact name, size mismatch                      0.60
    All invoice tokens in catalog + size match     0.50
    All invoice tokens in catalog, no inv. size    0.40
    ≥70% invoice tokens + size match               0.30
    Below 70% token overlap                        not surfaced

Scoring notes
─────────────
- "With size" (scores 0.50 and 0.30) requires the invoice to carry a
  recognizable size AND that size to match the catalog's normalized size.
  A size present on the invoice that does not match catalog is not surfaced
  for token-overlap rows (the mismatch is a negative signal at that
  confidence level).
- CatalogProduct.part_num is a supplier routing code (NDC, WWL, …) and is
  never read or used here.
- The original line_item is never mutated.
"""

from __future__ import annotations

from typing import Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.line_item import UniversalLineItem
from app.pos.catalog.models import CatalogProduct
from app.pos.matching.models import MatchCandidate
from app.pos.matching.normalizer import (
    normalize_product_name,
    normalize_size,
    tokenize_name,
)

# Public constants
SCORE_REVIEW_MINIMUM: float = 0.30
ALLOW_AUTO_NAME_MATCH: bool = False

# Internal scoring thresholds
_SCORE_EXACT_NAME_SIZE: float = 0.75
_SCORE_EXACT_NAME_NO_SIZE: float = 0.65
_SCORE_EXACT_NAME_SIZE_MISMATCH: float = 0.60
_SCORE_ALL_TOKENS_SIZE: float = 0.50
_SCORE_ALL_TOKENS_NO_SIZE: float = 0.40
_SCORE_PARTIAL_TOKENS_SIZE: float = 0.30

_TOKEN_OVERLAP_MINIMUM: float = 0.70


def _score_candidate(
    inv_norm_name: str,
    inv_tokens: frozenset[str],
    inv_size: Optional[str],
    catalog_name: str,
    catalog_size: Optional[str],
) -> Optional[float]:
    """
    Compute the name/size score for one catalog row against the invoice fields.

    Args:
        inv_norm_name:  normalize_product_name() of the invoice product_name.
        inv_tokens:     tokenize_name() of inv_norm_name (must be non-empty).
        inv_size:       normalize_size() of the invoice item_size, or None.
        catalog_name:   CatalogProduct.item_name (raw, normalized internally).
        catalog_size:   CatalogProduct.size_name (raw, normalized internally).

    Returns:
        A score in [SCORE_REVIEW_MINIMUM, 0.75], or None if below threshold.
    """
    cat_norm_name = normalize_product_name(catalog_name)
    cat_norm_size = normalize_size(catalog_size)

    # ── Exact name ───────────────────────────────────────────────────────────
    if inv_norm_name == cat_norm_name:
        if inv_size is None:
            return _SCORE_EXACT_NAME_NO_SIZE         # 0.65
        if inv_size == cat_norm_size:
            return _SCORE_EXACT_NAME_SIZE            # 0.75
        return _SCORE_EXACT_NAME_SIZE_MISMATCH       # 0.60

    # ── Token-overlap scoring ────────────────────────────────────────────────
    cat_tokens = tokenize_name(cat_norm_name)
    overlap_count = len(inv_tokens & cat_tokens)
    if overlap_count == 0:
        return None

    overlap_ratio = overlap_count / len(inv_tokens)
    all_tokens_present = overlap_count == len(inv_tokens)

    if all_tokens_present:
        if inv_size is None:
            return _SCORE_ALL_TOKENS_NO_SIZE         # 0.40
        if inv_size == cat_norm_size:
            return _SCORE_ALL_TOKENS_SIZE            # 0.50
        # All tokens but size mismatch — not surfaced (negative signal).
        return None

    if overlap_ratio >= _TOKEN_OVERLAP_MINIMUM:
        # Partial overlap only reaches the threshold with a confirming size match.
        if inv_size is not None and inv_size == cat_norm_size:
            return _SCORE_PARTIAL_TOKENS_SIZE        # 0.30

    return None


def match_by_name(
    session: Session,
    line_item: UniversalLineItem,
    *,
    limit: int = 10,
) -> list[MatchCandidate]:
    """
    Score all catalog products by name and size similarity to the line item.

    Returns candidates with score >= SCORE_REVIEW_MINIMUM, ranked highest
    score first, capped at `limit`.  The list may be empty.

    ALLOW_AUTO_NAME_MATCH is always False.  Callers must not automatically
    accept any candidate from this strategy.

    Args:
        session:    Open Session. Never committed or rolled back internally.
        line_item:  The invoice line item. product_name and item_size are read;
                    never mutated.
        limit:      Maximum candidates to return (default 10).

    Returns:
        list[MatchCandidate] with strategy="name_size", ranked by score desc.
    """
    inv_norm_name = normalize_product_name(line_item.product_name)
    inv_tokens = tokenize_name(inv_norm_name)
    if not inv_tokens:
        return []

    inv_size = normalize_size(line_item.item_size)

    # Load only the columns needed for scoring; avoids full ORM object hydration
    # across the full catalog.
    rows = session.execute(
        select(
            CatalogProduct.id,
            CatalogProduct.main_upc,
            CatalogProduct.item_name,
            CatalogProduct.size_name,
        )
    ).all()

    scored: list[tuple[float, MatchCandidate]] = []

    for catalog_id, catalog_upc, catalog_name, catalog_size in rows:
        score = _score_candidate(
            inv_norm_name, inv_tokens, inv_size,
            catalog_name, catalog_size,
        )
        if score is None:
            continue

        # Build a human-readable explanation.
        cat_norm_name = normalize_product_name(catalog_name)
        cat_norm_size = normalize_size(catalog_size)
        if inv_norm_name == cat_norm_name:
            if inv_size is None:
                explanation = (
                    f"Exact name match '{cat_norm_name}'; "
                    f"no invoice size to compare. Score={score}."
                )
            elif inv_size == cat_norm_size:
                explanation = (
                    f"Exact name and size match '{cat_norm_name}' / "
                    f"'{inv_size}'. Score={score}."
                )
            else:
                explanation = (
                    f"Exact name match '{cat_norm_name}'; size mismatch "
                    f"(invoice: {inv_size!r}, catalog: {cat_norm_size!r}). "
                    f"Score={score}."
                )
        else:
            cat_tokens = tokenize_name(cat_norm_name)
            overlap = sorted(inv_tokens & cat_tokens)
            total = len(inv_tokens)
            explanation = (
                f"Token overlap {len(overlap)}/{total} "
                f"({100 * len(overlap) / total:.0f}%): {overlap}. "
                f"Score={score}."
            )

        scored.append(
            (
                score,
                MatchCandidate(
                    catalog_product_id=catalog_id,
                    main_upc=catalog_upc,
                    item_name=catalog_name,
                    size_name=catalog_size,
                    score=score,
                    strategy="name_size",
                    explanation=explanation,
                ),
            )
        )

    scored.sort(key=lambda t: t[0], reverse=True)
    return [c for _, c in scored[:limit]]
