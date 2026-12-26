from sqlalchemy.orm import sessionmaker
from sqlalchemy import create_engine

from ragdologist.models.registry.doc_record import AppDeclarativeBase

def get_sessionmaker(db_url: str):
    # sinon SQLite refuser que deux threads distincts utilisent le meme sessionmaker
    # or FastAPI delegue le processing des routes à des worker threads
    connect_args = (
        {"check_same_thread": False} if db_url.startswith("sqlite") else {}
    )
    engine = create_engine(db_url, connect_args=connect_args)
    # conditional, will not overwrite if tables already exist
    AppDeclarativeBase.metadata.create_all(engine)
    return sessionmaker(autocommit=False, autoflush=False, bind=engine)
