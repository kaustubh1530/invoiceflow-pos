"""
Tests for scripts/import_catalog.py CLI logic.

These tests exercise the run_import() function directly (bypassing argparse)
to verify dry-run vs. committed behavior and error handling.

No real catalog data. No network requests. No OpenAI API calls.
"""

import sys
from pathlib import Path

import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session

# Ensure the project root is on sys.path so the script's own path insertion
# does not cause a double-import when tests run from the project root.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from app.pos.catalog.database import catalog_session, create_catalog_engine
from app.pos.catalog.models import CatalogProduct
from scripts.import_catalog import run_import

FIXTURE_CSV = Path(__file__).parent / "fixtures" / "sample_catalog.csv"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_engine(tmp_path):
    db_file = tmp_path / "cli_test.db"
    return create_catalog_engine(f"sqlite:///{db_file}")


def _product_count(engine) -> int:
    with Session(engine) as s:
        return s.scalar(select(func.count()).select_from(CatalogProduct))


# ---------------------------------------------------------------------------
# Group 1 — missing CSV guard
# ---------------------------------------------------------------------------


class TestMissingCSV:
    def test_missing_csv_returns_exit_code_1(self, tmp_path, capsys):
        code = run_import(tmp_path / "nonexistent.csv", commit=False)
        assert code == 1

    def test_missing_csv_prints_error_message(self, tmp_path, capsys):
        run_import(tmp_path / "nonexistent.csv", commit=False)
        captured = capsys.readouterr()
        assert "ERROR" in captured.err
        assert "not found" in captured.err.lower()

    def test_directory_path_returns_exit_code_1(self, tmp_path, capsys):
        code = run_import(tmp_path, commit=False)
        assert code == 1


# ---------------------------------------------------------------------------
# Group 2 — dry-run behavior
# ---------------------------------------------------------------------------


class TestDryRun:
    def test_dry_run_returns_exit_code_0(self, tmp_path, monkeypatch, capsys):
        engine = _make_engine(tmp_path)
        monkeypatch.setattr("scripts.import_catalog.create_catalog_engine", lambda: engine)
        code = run_import(FIXTURE_CSV, commit=False)
        assert code == 0

    def test_dry_run_does_not_persist_any_products(self, tmp_path, monkeypatch, capsys):
        engine = _make_engine(tmp_path)
        monkeypatch.setattr("scripts.import_catalog.create_catalog_engine", lambda: engine)
        run_import(FIXTURE_CSV, commit=False)
        assert _product_count(engine) == 0

    def test_dry_run_output_mentions_dry_run(self, tmp_path, monkeypatch, capsys):
        engine = _make_engine(tmp_path)
        monkeypatch.setattr("scripts.import_catalog.create_catalog_engine", lambda: engine)
        run_import(FIXTURE_CSV, commit=False)
        out = capsys.readouterr().out
        assert "dry run" in out.lower()

    def test_dry_run_output_does_not_mention_committed(self, tmp_path, monkeypatch, capsys):
        engine = _make_engine(tmp_path)
        monkeypatch.setattr("scripts.import_catalog.create_catalog_engine", lambda: engine)
        run_import(FIXTURE_CSV, commit=False)
        out = capsys.readouterr().out
        assert "committed to database" not in out.lower()

    def test_dry_run_displays_inserted_count(self, tmp_path, monkeypatch, capsys):
        engine = _make_engine(tmp_path)
        monkeypatch.setattr("scripts.import_catalog.create_catalog_engine", lambda: engine)
        run_import(FIXTURE_CSV, commit=False)
        out = capsys.readouterr().out
        # fixture CSV produces 12 valid rows
        assert "12" in out

    def test_dry_run_displays_skipped_count(self, tmp_path, monkeypatch, capsys):
        engine = _make_engine(tmp_path)
        monkeypatch.setattr("scripts.import_catalog.create_catalog_engine", lambda: engine)
        run_import(FIXTURE_CSV, commit=False)
        out = capsys.readouterr().out
        # fixture CSV skips 3 rows (blank UPC, blank ItemName, duplicate UPC)
        assert "3" in out


# ---------------------------------------------------------------------------
# Group 3 — committed import behavior
# ---------------------------------------------------------------------------


class TestCommittedImport:
    def test_committed_import_returns_exit_code_0(self, tmp_path, monkeypatch, capsys):
        engine = _make_engine(tmp_path)
        monkeypatch.setattr("scripts.import_catalog.create_catalog_engine", lambda: engine)
        code = run_import(FIXTURE_CSV, commit=True)
        assert code == 0

    def test_committed_import_persists_products(self, tmp_path, monkeypatch, capsys):
        engine = _make_engine(tmp_path)
        monkeypatch.setattr("scripts.import_catalog.create_catalog_engine", lambda: engine)
        run_import(FIXTURE_CSV, commit=True)
        assert _product_count(engine) == 12

    def test_committed_import_output_mentions_committed(self, tmp_path, monkeypatch, capsys):
        engine = _make_engine(tmp_path)
        monkeypatch.setattr("scripts.import_catalog.create_catalog_engine", lambda: engine)
        run_import(FIXTURE_CSV, commit=True)
        out = capsys.readouterr().out
        assert "committed" in out.lower()

    def test_committed_import_shows_product_count_after(self, tmp_path, monkeypatch, capsys):
        engine = _make_engine(tmp_path)
        monkeypatch.setattr("scripts.import_catalog.create_catalog_engine", lambda: engine)
        run_import(FIXTURE_CSV, commit=True)
        out = capsys.readouterr().out
        assert "after" in out.lower()

    def test_committed_import_does_not_modify_csv(self, tmp_path, monkeypatch, capsys):
        engine = _make_engine(tmp_path)
        monkeypatch.setattr("scripts.import_catalog.create_catalog_engine", lambda: engine)
        content_before = FIXTURE_CSV.read_text()
        run_import(FIXTURE_CSV, commit=True)
        assert FIXTURE_CSV.read_text() == content_before

    def test_second_commit_updates_not_inserts(self, tmp_path, monkeypatch, capsys):
        engine = _make_engine(tmp_path)
        monkeypatch.setattr("scripts.import_catalog.create_catalog_engine", lambda: engine)
        run_import(FIXTURE_CSV, commit=True)
        capsys.readouterr()  # discard first run output
        run_import(FIXTURE_CSV, commit=True)
        out = capsys.readouterr().out
        # second run: 0 inserted, 12 updated
        assert "Updated      : 12" in out
        assert "Inserted     : 0" in out

    def test_second_commit_does_not_grow_database(self, tmp_path, monkeypatch, capsys):
        engine = _make_engine(tmp_path)
        monkeypatch.setattr("scripts.import_catalog.create_catalog_engine", lambda: engine)
        run_import(FIXTURE_CSV, commit=True)
        capsys.readouterr()
        run_import(FIXTURE_CSV, commit=True)
        assert _product_count(engine) == 12


# ---------------------------------------------------------------------------
# Group 4 — dry run does not affect a subsequent committed import
# ---------------------------------------------------------------------------


class TestDryRunThenCommit:
    def test_dry_run_followed_by_commit_persists_correctly(self, tmp_path, monkeypatch, capsys):
        engine = _make_engine(tmp_path)
        monkeypatch.setattr("scripts.import_catalog.create_catalog_engine", lambda: engine)
        run_import(FIXTURE_CSV, commit=False)
        assert _product_count(engine) == 0
        run_import(FIXTURE_CSV, commit=True)
        assert _product_count(engine) == 12
