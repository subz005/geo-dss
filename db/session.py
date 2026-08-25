from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from db.models import Base


def make_session_factory(db_url: str = "sqlite:///geo_dss.db") -> sessionmaker:
    engine = create_engine(db_url)
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine)
