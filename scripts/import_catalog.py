"""
CLI script for importing an AdvEntPOS product catalog CSV into the local
catalog database.

Usage:
    # Dry run (default) — validates and reports counts, does NOT persist:
    .venv/bin/python scripts/import_catalog.py data/pos_catalog.csv

    # Committed import — persists changes to data/catalog.db:
    .venv/bin/python scripts/import_catalog.py data/pos_catalog.csv --commit

    # Using the default CSV path (data/pos_catalog.csv):
    .venv/bin/python scripts/import_catalog.py --commit

Rules:
- The original CSV is never modified or deleted.
- Existing catalog records not present in the CSV are never deleted.
- Without --commit, no changes are written to the database.
- With --commit, an upsert is performed: new products are inserted,
  existing products (matched by MainUPC) are updated.
"""

import argparse
import sys
from pathlib import Path

# Allow running as a script from the project root without installing the package.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from app.pos.catalog.database import catalog_session, create_catalog_engine
from app.pos.catalog.importer import import_catalog
from app.pos.catalog.models import CatalogProduct
from sqlalchemy import func, select


DEFAULT_CSV = _PROJECT_ROOT / "data" / "pos_catalog.csv"
_MAX_ERRORS_SHOWN = 20  # cap displayed errors to avoid flooding the terminal


def _count_products(session) -> int:
    return session.scalar(select(func.count()).select_from(CatalogProduct))


def run_import(csv_path: Path, commit: bool) -> int:
    """
    Core import logic used by both the CLI and tests.

    Args:
        csv_path: Path to the catalog CSV file.
        commit:   If True, persist changes; if False, dry run.

    Returns:
        Exit code: 0 on success, 1 on error.
    """
    if not csv_path.exists():
        print(f"ERROR: CSV file not found: {csv_path}", file=sys.stderr)
        return 1

    if not csv_path.is_file():
        print(f"ERROR: Path is not a file: {csv_path}", file=sys.stderr)
        return 1

    mode_label = "COMMITTED IMPORT" if commit else "DRY RUN (no changes will be saved)"
    print(f"{'=' * 60}")
    print(f"  AdvEntPOS Catalog Import — {mode_label}")
    print(f"{'=' * 60}")
    print(f"  CSV  : {csv_path}")

    engine = create_catalog_engine()

    with catalog_session(engine) as session:
        # Capture pre-import product count for committed runs.
        count_before = _count_products(session) if commit else None

        result = import_catalog(csv_path, session)

        print(f"\n  Rows read    : {result.rows_total}")
        print(f"  Inserted     : {result.rows_inserted}")
        print(f"  Updated      : {result.rows_updated}")
        print(f"  Skipped      : {result.rows_skipped}")

        if result.errors:
            shown = result.errors[:_MAX_ERRORS_SHOWN]
            print(f"\n  Errors ({len(result.errors)} total"
                  f"{', showing first ' + str(_MAX_ERRORS_SHOWN) if len(result.errors) > _MAX_ERRORS_SHOWN else ''}):")
            for err in shown:
                print(f"    {err}")

        if commit:
            session.commit()
            count_after = _count_products(session)
            net = count_after - count_before
            print(f"\n  Database products before : {count_before}")
            print(f"  Database products after  : {count_after}")
            print(f"  Net change               : {'+' if net >= 0 else ''}{net}")
            print(f"\n  Changes committed to database.")
        else:
            print(f"\n  Dry run complete — no changes written.")
            print(f"  Re-run with --commit to persist.")

    print(f"{'=' * 60}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Import an AdvEntPOS catalog CSV into the local catalog database.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  dry run (default):  python scripts/import_catalog.py data/pos_catalog.csv\n"
            "  commit changes:     python scripts/import_catalog.py data/pos_catalog.csv --commit\n"
            "  default CSV path:   python scripts/import_catalog.py --commit"
        ),
    )
    parser.add_argument(
        "csv_path",
        nargs="?",
        type=Path,
        default=DEFAULT_CSV,
        help=f"Path to the catalog CSV file (default: {DEFAULT_CSV.relative_to(_PROJECT_ROOT)})",
    )
    parser.add_argument(
        "--commit",
        action="store_true",
        default=False,
        help="Persist changes to the database. Without this flag the import is a dry run.",
    )

    args = parser.parse_args()
    return run_import(args.csv_path, args.commit)


if __name__ == "__main__":
    sys.exit(main())
