"""SQLAlchemy database setup."""

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from app.config import DATA_DIR, get_settings

DATA_DIR.mkdir(parents=True, exist_ok=True)

engine = create_engine(
    get_settings().database_url,
    connect_args={"check_same_thread": False},
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


class Base(DeclarativeBase):
    pass


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db():
    from app import models  # noqa: F401

    Base.metadata.create_all(bind=engine)
    _migrate_columns()


def _migrate_columns():
    """Add columns to existing SQLite tables when models evolve."""
    from sqlalchemy import inspect, text

    insp = inspect(engine)
    if "worksheets" not in insp.get_table_names():
        return
    cols = {c["name"] for c in insp.get_columns("worksheets")}
    if "thumbnail_path" not in cols:
        with engine.begin() as conn:
            conn.execute(text("ALTER TABLE worksheets ADD COLUMN thumbnail_path VARCHAR(512)"))
