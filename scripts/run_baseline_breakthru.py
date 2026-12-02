"""
Baseline extraction runner for the Breakthru Vision extractor.

Usage (from project root):
    python scripts/run_baseline_breakthru.py

What this script does:
1. Loads the verified ground-truth fixture as a raw JSON dict.
2. Calls extract_breakthru_invoice_from_image() on section_1_test.jpg.
3. Saves the complete extraction JSON to a timestamped output directory.
4. Runs compare_extraction_to_ground_truth() against the fixture.
5. Saves the comparison report JSON to the same directory.
6. Prints a human-readable summary to stdout.

Output files (never overwritten — each run gets its own directory):
    outputs/baseline/<YYYYMMDD_HHMMSS>/extraction_section_1.json
    outputs/baseline/<YYYYMMDD_HHMMSS>/report_section_1.json
    outputs/baseline/<YYYYMMDD_HHMMSS>/diagnostic_section_1.json  (only on error)

No changes are made to any application code, fixtures, or existing tests.
"""

import json
import sys
from datetime import datetime
from pathlib import Path

# ---------------------------------------------------------------------------
# Path constants — all relative to the project root (CWD when invoked)
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

IMAGE_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "inspection"
    / "breakthru_optimized"
    / "section_1_test.jpg"
)

FIXTURE_PATH = (
    PROJECT_ROOT
    / "tests"
    / "fixtures"
    / "breakthru_section_1_ground_truth.json"
)

BASELINE_DIR = PROJECT_ROOT / "outputs" / "baseline"


# ---------------------------------------------------------------------------
# Imports from the application (after path constants so errors are clear)
# ---------------------------------------------------------------------------

# Insert project root onto sys.path so the script can be run directly
# with `python scripts/run_baseline_breakthru.py` from any working directory.
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from openai import LengthFinishReasonError  # noqa: E402

from app.suppliers.breakthru.vision_extractor import (  # noqa: E402
    extract_breakthru_invoice_from_image,
)
from tests.test_breakthru_models import (  # noqa: E402
    compare_extraction_to_ground_truth,
)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    # --- Validate inputs exist before spending an API token ----------------
    if not IMAGE_PATH.exists():
        print(f"ERROR: Invoice image not found:\n  {IMAGE_PATH}", file=sys.stderr)
        sys.exit(1)

    if not FIXTURE_PATH.exists():
        print(f"ERROR: Ground-truth fixture not found:\n  {FIXTURE_PATH}", file=sys.stderr)
        sys.exit(1)

    # --- Create timestamped output directory --------------------------------
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir = BASELINE_DIR / timestamp
    run_dir.mkdir(parents=True, exist_ok=False)

    extraction_path = run_dir / "extraction_section_1.json"
    report_path = run_dir / "report_section_1.json"
    diagnostic_path = run_dir / "diagnostic_section_1.json"

    print(f"Run directory : {run_dir}")
    print(f"Image         : {IMAGE_PATH}")
    print(f"Fixture       : {FIXTURE_PATH}")
    print()

    # --- Step 1: Load fixture as raw dict -----------------------------------
    print("Loading ground-truth fixture...")
    with FIXTURE_PATH.open(encoding="utf-8") as fh:
        fixture = json.load(fh)

    fixture_row_count = len(fixture["line_items"])
    print(f"  Fixture rows : {fixture_row_count}")
    print()

    # --- Step 2: Call extractor ---------------------------------------------
    print("Calling extract_breakthru_invoice_from_image()...")
    print("  (This makes one live OpenAI API call.)")
    try:
        invoice = extract_breakthru_invoice_from_image(str(IMAGE_PATH))
    except LengthFinishReasonError as e:
        c = e.completion
        choice = c.choices[0] if c.choices else None
        diagnostic = {
            "error_type": type(e).__name__,
            "model": c.model,
            "finish_reason": choice.finish_reason if choice else None,
            "usage": c.usage.model_dump() if c.usage else None,
            "system_fingerprint": c.system_fingerprint,
            "message_content_length": (
                len(choice.message.content)
                if choice and choice.message.content
                else 0
            ),
        }
        diagnostic_path.write_text(json.dumps(diagnostic, indent=2), encoding="utf-8")
        print(f"Diagnostic saved : {diagnostic_path}", file=sys.stderr)
        print(
            f"ERROR: LengthFinishReasonError — finish_reason=length, "
            f"completion_tokens={diagnostic['usage']['completion_tokens'] if diagnostic['usage'] else 'unknown'}",
            file=sys.stderr,
        )
        raise
    print()

    # --- Step 3: Save extraction JSON (nulls preserved) ---------------------
    extraction_json = invoice.model_dump_json(indent=2)
    extraction_path.write_text(extraction_json, encoding="utf-8")
    print(f"Extraction saved : {extraction_path}")

    # --- Step 4: Run comparison ---------------------------------------------
    report = compare_extraction_to_ground_truth(invoice, fixture)

    # --- Step 5: Save report JSON -------------------------------------------
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Report saved     : {report_path}")
    print()

    # --- Step 6: Print summary ----------------------------------------------
    status = "PASSED" if report["passed"] else "FAILED"
    print("=" * 60)
    print(f"  RESULT        : {status}")
    print(f"  Expected rows : {report['fixture_row_count']}")
    print(f"  Extracted rows: {report['extracted_row_count']}")
    print(f"  Failures      : {len(report['failures'])}")
    print("=" * 60)

    if report["failures"]:
        print()
        print("Failures:")
        for i, failure in enumerate(report["failures"], start=1):
            print(f"  {i:2d}. {failure}")

    print()
    print("Per-row summary:")
    for row_result in report["rows"]:
        name = row_result["product_name"]
        item_num = row_result["item_number"]
        fields = row_result.get("fields", {})

        if "_row" in fields and not fields["_row"].get("match"):
            print(f"  MISSING  [{item_num}] {name}")
            continue

        mismatches = [
            fname
            for fname, outcome in fields.items()
            if isinstance(outcome, dict) and not outcome.get("match", True)
        ]

        if mismatches:
            print(f"  FAIL     [{item_num}] {name}")
            for fname in mismatches:
                outcome = fields[fname]
                print(
                    f"             {fname}: "
                    f"expected={outcome['expected']!r}  "
                    f"actual={outcome['actual']!r}"
                )
        else:
            print(f"  OK       [{item_num}] {name}")


if __name__ == "__main__":
    main()
