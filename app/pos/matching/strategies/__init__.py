"""
Phase 3 product matching strategies.

Each module exposes a single public function that queries the catalog and
returns MatchCandidate objects.  Strategies are read-only: they never create
or modify database records.

Public surface
──────────────
    upc.match_by_upc(session, line_item)
        → list[MatchCandidate]

    supplier_map.match_by_supplier_map(session, line_item, supplier_id)
        → Optional[MatchCandidate]

    name.match_by_name(session, line_item)
        → list[MatchCandidate]

The combined matching engine (Stage D) is responsible for assembling
individual strategy results into a MatchResult.
"""
