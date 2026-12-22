from enum import StrEnum

from sqlalchemy import Column, MetaData, String, Table, text
from sqlalchemy.orm import Session

# on ne relie rien à la AppDeclarativeBase car
# toute table reliée à la déclarative base sera créée comme table réelle/classique,
# or nous souhaitons une table virtuelle FTS5, et SQLAlchemy ne sait pas en manipuler.

fts_metadata = MetaData()

class FTSTableName(StrEnum):
    LOGS = "logs_fts"
    DOCS = "docs_fts"


def get_records_fts_table(table_name: FTSTableName) -> Table:
    if table_name.value in fts_metadata.tables:
        return fts_metadata.tables[table_name.value]

    return Table(
        table_name.value,
        fts_metadata,
        Column("record_id", String),
        Column("doc_id", String),
        Column("raw_text", String),
        Column("tokenized_text", String),
        Column("metadata_json", String),
    )


def create_records_fts_table(session: Session, table_name: FTSTableName) -> Table:
    session.execute(
        # unicode61 : pas de preprocessing linguistique (stemming, etc)
        # tokenchars : pour que les ., _ et - ne soient pas supprimés des tokens
        # seule la colonne tokenized_text est indexée BM25
        text(f"""
            CREATE VIRTUAL TABLE IF NOT EXISTS {table_name.value} USING fts5(
                record_id UNINDEXED,
                doc_id UNINDEXED,
                raw_text UNINDEXED,
                tokenized_text,
                metadata_json UNINDEXED,
                tokenize = "unicode61 tokenchars '._-'"
            )
        """),
    )
    session.commit()
    return get_records_fts_table(table_name)
