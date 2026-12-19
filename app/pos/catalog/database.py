"""
Engine factory and session helpers for the local catalog database.

Usage — development (SQLite):
    engine = create_catalog_engine()
    with catalog_session(engine) as session:
        result = import_catalog(csv_path, session)
        session.commit()

Usage — alternative database (PostgreSQL, etc.):
    engine = create_catalog_engine("postgresql+psycopg2://user:pw@host/db")
    ...

The only change needed to switch from SQLite to PostgreSQL is the
connection URL passed to create_catalog_engine(). No ORM changes required.
"""

from contextlib import contextmanager
from pathlib import Path
from typing import Generator

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from app.pos.catalog.models import Base

# Register all tables that share this Base before create_all() runs.
# SupplierProductMap lives in the matching package but uses the same Base
# so that both tables are created in a single create_all() call.
import app.pos.matching.supplier_map.models  # noqa: F401, E402

# Default SQLite path: <project_root>/data/catalog.db
# database.py lives at app/pos/catalog/database.py → 4 parents up = project root
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
DEFAULT_DB_URL = f"sqlite:///{_PROJECT_ROOT / 'data' / 'catalog.db'}"


def _sqlite_set_fk_pragma(dbapi_conn, _connection_record) -> None:
    """
    Enable foreign-key enforcement for a single SQLite DBAPI connection.

    SQLite ignores FK constraints by default; `PRAGMA foreign_keys=ON` must
    be issued once per connection to activate enforcement. This function is
    registered as a SQLAlchemy `connect` event listener by
    `create_catalog_engine()` only when the engine dialect is SQLite, so it
    is never called for PostgreSQL or other backends.

    Args:
        dbapi_conn:         Raw DBAPI connection object (sqlite3.Connection).
        _connection_record: SQLAlchemy connection record (unused).
    """
    dbapi_conn.execute("PRAGMA foreign_keys=ON")


def create_catalog_engine(db_url: str | None = None) -> Engine:
    """
    Create a SQLAlchemy engine and ensure all catalog tables exist.

    For SQLite engines, foreign-key enforcement is enabled on every
    connection via a `connect` event listener registered before
    `create_all()` runs.  Non-SQLite engines (e.g. PostgreSQL) are left
    unchanged — they enforce FKs at the server level without a pragma.

    Args:
        db_url: SQLAlchemy connection URL. Defaults to SQLite at
                data/catalog.db relative to the project root.
                Pass "sqlite:///:memory:" for in-process testing.

    Returns:
        A configured Engine with catalog tables created.
    """
    url = db_url if db_url is not None else DEFAULT_DB_URL
    engine = create_engine(url)

    # Register the FK pragma listener before create_all() so that the
    # connections opened during table-creation also have FKs enforced.
    if engine.dialect.name == "sqlite":
        event.listen(engine, "connect", _sqlite_set_fk_pragma)

    Base.metadata.create_all(engine)
    return engine


@contextmanager
def catalog_session(engine: Engine) -> Generator[Session, None, None]:
    """
    Context manager that yields an open Session and rolls back on exception.

    The caller is responsible for calling session.commit(). This function
    never commits automatically, keeping the importer testable in isolation.

    Example:
        with catalog_session(engine) as session:
            result = import_catalog(path, session)
            session.commit()
    """
    with Session(engine) as session:
        try:
            yield session
        except Exception:
            session.rollback()
            raise
