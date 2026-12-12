from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from db.models import Base


def _add_missing_columns(engine) -> None:
    """Base.metadata.create_all only creates tables that don't exist yet — it
    never alters an existing table's columns. A database created before a
    column existed needs it added by hand, or every query against that column
    raises "no such column"."""
    if engine.dialect.name != "sqlite":
        return
    with engine.connect() as conn:
        business_columns = {
            row[1] for row in conn.exec_driver_sql("PRAGMA table_info(businesses)")
        }
        if "user_id" not in business_columns:
            conn.exec_driver_sql("ALTER TABLE businesses ADD COLUMN user_id INTEGER REFERENCES users(id)")
        if "queries" not in business_columns:
            conn.exec_driver_sql("ALTER TABLE businesses ADD COLUMN queries TEXT DEFAULT ''")
        if "custom_competitors" not in business_columns:
            conn.exec_driver_sql("ALTER TABLE businesses ADD COLUMN custom_competitors TEXT DEFAULT ''")

        user_columns = {row[1] for row in conn.exec_driver_sql("PRAGMA table_info(users)")}
        if "business_name" not in user_columns:
            conn.exec_driver_sql("ALTER TABLE users ADD COLUMN business_name TEXT DEFAULT ''")

        conn.commit()


def make_session_factory(db_url: str = "sqlite:///geo_dss.db") -> sessionmaker:
    engine = create_engine(db_url)
    Base.metadata.create_all(engine)
    _add_missing_columns(engine)
    return sessionmaker(bind=engine)
