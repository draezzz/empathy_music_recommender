from pathlib import Path

from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from . import config

if config.DATABASE_URL.startswith("sqlite:///"):
    Path(config.DATABASE_URL.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(config.DATABASE_URL, connect_args={"check_same_thread": False})

    @event.listens_for(engine, "connect")
    def _sqlite_pragmas(dbapi_conn, _):
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA journal_mode=WAL")   # concurrent readers while participants write events
        cur.execute("PRAGMA foreign_keys=ON")
        cur.close()
else:
    engine = create_engine(config.DATABASE_URL, pool_pre_ping=True)

SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db():
    from . import models  # noqa: F401  (registers tables)
    Base.metadata.create_all(engine)
    _add_missing_columns()


# Columns added after the first deployment. create_all() does not alter existing tables, so add them here.
# (table, column, SQL type + default) — append only, never remove.
_MIGRATIONS = [
    ("users", "baseline_by_context", "TEXT"),   # NULL is read as {}
    ("decisions", "queue_kept", "BOOLEAN DEFAULT 0"),
    ("sessions", "last_active_at", "TIMESTAMP"),      # NULL -> started_at is used
    ("tracks", "youtube_id", "VARCHAR(32)"),    # NULL/"" = self-hosted audio (FMA / dev pool)
    ("tracks", "origin", "VARCHAR(16)"),
]


def _add_missing_columns():
    insp = inspect(engine)
    with engine.begin() as conn:
        for table, col, ddl in _MIGRATIONS:
            if col not in {c["name"] for c in insp.get_columns(table)}:
                conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {col} {ddl}"))
