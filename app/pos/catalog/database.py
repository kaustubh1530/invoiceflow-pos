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

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from app.pos.catalog.models import Base

# Default SQLite path: <project_root>/data/catalog.db
# database.py lives at app/pos/catalog/database.py → 4 parents up = project root
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
DEFAULT_DB_URL = f"sqlite:///{_PROJECT_ROOT / 'data' / 'catalog.db'}"


def create_catalog_engine(db_url: str | None = None) -> Engine:
    """
    Create a SQLAlchemy engine and ensure all catalog tables exist.

    Args:
        db_url: SQLAlchemy connection URL. Defaults to SQLite at
                data/catalog.db relative to the project root.
                Pass "sqlite:///:memory:" for in-process testing.

    Returns:
        A configured Engine with catalog tables created.
    """
    url = db_url if db_url is not None else DEFAULT_DB_URL
    engine = create_engine(url)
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
