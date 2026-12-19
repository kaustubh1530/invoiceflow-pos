"""
Phase 3 – Stage D: Product Matching Engine.

Accepts a UniversalLineItem and optional supplier context, runs the appropriate
strategies in a fixed priority order, combines their evidence, and returns a
MatchResult with a consistent status.

Decision order
──────────────
Exact-UPC and supplier-map lookups are always run first (both are needed to
detect CONFLICT before any fallback is attempted).  The name scan only runs
when no UPC exact match, supplier-map hit, or UPC variant evidence is available.

Decision table
──────────────
Step  upc_exact   map_candidate   upc_variants         Outcome
  1      ✓            ✓        same catalog_product  → MATCHED  ("supplier_map+upc_exact")
  2      ✓            ✓        diff catalog_product  → CONFLICT ("conflict")
  3      ✓            —                              → MATCHED  ("upc_exact")
  4      —            ✓        none                  → MATCHED  ("supplier_map")
  4b     —            ✓        all same product      → MATCHED  ("supplier_map")
  4c     —            ✓        any diff product      → REVIEW   ("supplier_map+upc_variant_review")
  5      —            —        one or more           → REVIEW   ("upc_variant")
  6      —            —        none                  → name scan → REVIEW / AMBIGUOUS / NO_MATCH

Step 4c rationale
─────────────────
CONFLICT is reserved for disagreement between two *deterministic* sources
(exact UPC and verified supplier map).  A UPC variant is non-deterministic —
it requires human confirmation even when it matches.  When a verified supplier
map and a UPC variant identify different products, the result is REVIEW with
all evidence preserved rather than CONFLICT, to avoid over-escalating uncertain
evidence to the same severity as a true deterministic conflict.

SCORE_AMBIGUOUS_GAP
───────────────────
Two name candidates are AMBIGUOUS when their score gap is at or below 0.05.
Justification: the name strategy's minimum inter-tier gap is exactly 0.05
(between the 0.65 "exact name, no size" tier and the 0.60 "exact name, size
mismatch" tier).  A gap ≤ 0.05 means the two candidates scored at the same
tier or the two closest adjacent tiers — the rubric cannot distinguish them.
A gap > 0.05 means the top candidate sits at a meaningfully higher tier.
"""

from __future__ import annotations

from typing import Optional

from sqlalchemy.orm import Session

from app.models.line_item import UniversalLineItem
from app.pos.matching.models import MatchCandidate, MatchResult, MatchStatus
from app.pos.matching.strategies.name import match_by_name
from app.pos.matching.strategies.supplier_map import match_by_supplier_map
from app.pos.matching.strategies.upc import match_by_upc

# Two name candidates are AMBIGUOUS when their score gap is at or below this value.
SCORE_AMBIGUOUS_GAP: float = 0.05


class ProductMatcher:
    """
    Central matching engine for one invoice line item.

    Usage::

        matcher = ProductMatcher(session)
        result  = matcher.match(line_item, supplier_id="breakthru")

    The session is never committed or rolled back internally.  All operations
    are read-only SELECT queries.  The original line_item is never mutated.

    supplier_id note
    ────────────────
    UniversalInvoice.supplier_name is a free-text field (e.g. "Breakthru
    Beverage").  The engine requires a normalised supplier_id (e.g.
    "breakthru") as a separate parameter.  The caller is responsible for
    mapping supplier_name → supplier_id before calling match().
    Passing None or blank supplier_id silently skips the supplier-map strategy.
    """

    def __init__(self, session: Session) -> None:
        self._session = session

    def match(
        self,
        line_item: UniversalLineItem,
        supplier_id: Optional[str] = None,
    ) -> MatchResult:
        """
        Match one invoice line item against the catalog.

        Args:
            line_item:    The extracted invoice line item.  Never mutated.
            supplier_id:  Normalised supplier identifier (e.g. "breakthru").
                          None or blank → supplier-map strategy is skipped.

        Returns:
            MatchResult with status, candidates, and strategy_used populated.
        """
        # ── Run both deterministic strategies unconditionally ─────────────────
        # Both are needed before any decision is made, so that CONFLICT is
        # detected even when the first strategy alone would have returned MATCHED.
        upc_candidates = match_by_upc(self._session, line_item)
        # match_by_upc guarantees mutual exclusion: if an exact match is found,
        # variant generation is short-circuited (strategies/upc.py Phase 1 returns
        # immediately). These two lists therefore cannot both be non-empty.
        upc_exact: Optional[MatchCandidate] = next(
            (c for c in upc_candidates if c.strategy == "upc_exact"), None
        )
        upc_variants: list[MatchCandidate] = [
            c for c in upc_candidates if c.strategy == "upc_variant"
        ]

        map_candidate: Optional[MatchCandidate] = match_by_supplier_map(
            self._session, line_item, supplier_id
        )

        # ── Steps 1 & 2: exact UPC + supplier map both found ──────────────────
        if upc_exact is not None and map_candidate is not None:
            if upc_exact.catalog_product_id == map_candidate.catalog_product_id:
                # Same product — both deterministic sources agree.
                # Return upc_exact as matched_candidate: both candidates reference
                # the same catalog product; the UPC candidate is the canonical
                # carrier because UPC is the catalog's primary identifier.
                # The supplier-map corroboration is reflected in strategy_used.
                return MatchResult(
                    line_item=line_item,
                    status=MatchStatus.MATCHED,
                    matched_candidate=upc_exact,
                    strategy_used="supplier_map+upc_exact",
                )
            # Different products — deterministic conflict.
            # Preserve both; map candidate first, UPC second.
            return MatchResult(
                line_item=line_item,
                status=MatchStatus.CONFLICT,
                conflict_candidates=[map_candidate, upc_exact],
                strategy_used="conflict",
            )

        # ── Step 3: exact UPC only ────────────────────────────────────────────
        if upc_exact is not None:
            return MatchResult(
                line_item=line_item,
                status=MatchStatus.MATCHED,
                matched_candidate=upc_exact,
                strategy_used="upc_exact",
            )

        # ── Steps 4 / 4b / 4c: supplier map found, no exact UPC ──────────────
        if map_candidate is not None:
            if not upc_variants:
                # Step 4: map only — no variant evidence to consider.
                return MatchResult(
                    line_item=line_item,
                    status=MatchStatus.MATCHED,
                    matched_candidate=map_candidate,
                    strategy_used="supplier_map",
                )

            all_agree = all(
                v.catalog_product_id == map_candidate.catalog_product_id
                for v in upc_variants
            )
            if all_agree:
                # Step 4b: map + all variants identify the same product.
                # Verified map is the authoritative source; variants corroborate.
                return MatchResult(
                    line_item=line_item,
                    status=MatchStatus.MATCHED,
                    matched_candidate=map_candidate,
                    strategy_used="supplier_map",
                )

            # Step 4c: map + at least one variant identify different products.
            # REVIEW (not CONFLICT) — variants are non-deterministic.
            # Map candidate first, then all variants, for review ordering.
            return MatchResult(
                line_item=line_item,
                status=MatchStatus.REVIEW,
                review_candidates=[map_candidate] + upc_variants,
                strategy_used="supplier_map+upc_variant_review",
            )

        # ── Step 5: UPC variants only ─────────────────────────────────────────
        if upc_variants:
            return MatchResult(
                line_item=line_item,
                status=MatchStatus.REVIEW,
                review_candidates=upc_variants,
                strategy_used="upc_variant",
            )

        # ── Step 6: fall through to name/size scan ────────────────────────────
        return self._decide_name(line_item)

    # ── Private helpers ───────────────────────────────────────────────────────

    def _decide_name(self, line_item: UniversalLineItem) -> MatchResult:
        """
        Run the name/size strategy and produce REVIEW, AMBIGUOUS, or NO_MATCH.

        Called only when no UPC or supplier-map evidence was found.
        """
        candidates = match_by_name(self._session, line_item)

        if not candidates:
            return MatchResult(
                line_item=line_item,
                status=MatchStatus.NO_MATCH,
            )

        if len(candidates) == 1:
            return MatchResult(
                line_item=line_item,
                status=MatchStatus.REVIEW,
                review_candidates=candidates,
                strategy_used="name_size",
            )

        # Multiple candidates: AMBIGUOUS when top two are indistinguishable.
        # Round to 2 decimal places before comparing: score constants are defined
        # as exact two-decimal-place values (0.30, 0.40, … 0.75), but IEEE 754
        # subtraction can produce tiny noise (e.g. 0.65 - 0.60 = 0.050000…0044
        # instead of exactly 0.05), which would incorrectly flip a boundary gap
        # from AMBIGUOUS to REVIEW.
        gap = round(candidates[0].score - candidates[1].score, 2)
        status = MatchStatus.AMBIGUOUS if gap <= SCORE_AMBIGUOUS_GAP else MatchStatus.REVIEW
        return MatchResult(
            line_item=line_item,
            status=status,
            review_candidates=candidates,
            strategy_used="name_size",
        )
