import logging
import sys
from contextlib import asynccontextmanager
from io import BytesIO
from typing import Annotated

from fastapi import FastAPI, File, Form, UploadFile
from sqlalchemy.exc import SQLAlchemyError

from ragdologist.api.v1.router import main_router
from ragdologist.core.config import get_settings
from ragdologist.core.exceptions import (
    AppException,
    handle_app_exception,
    handle_sql_exception,
)
from ragdologist.core.sqldb import get_sessionmaker
from ragdologist.models.registry.fts_record import FTSTableName
from ragdologist.services.generator_llm import get_generator
from ragdologist.services.rag import RagEngine
from ragdologist.services.retriever import get_retriever
from ragdologist.types import DocumentType

# logger config
logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-6s | %(name)s:%(funcName)s:%(lineno)d - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)

# app startup & close
@asynccontextmanager
async def lifespan(app: FastAPI):
    if get_settings().log_retriever_db_path == get_settings().docs_retriever_db_path:
        raise ValueError("""Init error : log and docs retriever cannot use the same ChromaDB storage path. 
                         The ChromaDB clients will be unified later, but in the meantime, please use separate storage paths.""")
    
    try:
        app.state.sql_session_maker = get_sessionmaker(
            db_url = get_settings().sql_db_url
        )
        app.state.log_retriever = get_retriever(
            doc_type = DocumentType.LOGS,
            retriever_type = get_settings().log_retriever_type,
            db_path = get_settings().log_retriever_db_path,
            collection_name = get_settings().log_retriever_collection_name,
            sessionmaker = app.state.sql_session_maker,
            fts_table_name = FTSTableName.LOGS
        )
        app.state.docs_retriever = get_retriever(
            doc_type = DocumentType.DOCS,
            retriever_type = get_settings().docs_retriever_type,
            db_path = get_settings().docs_retriever_db_path,
            collection_name = get_settings().docs_retriever_collection_name,
            sessionmaker = app.state.sql_session_maker,
            fts_table_name = FTSTableName.DOCS
        )
        generator = get_generator(get_settings().rag_llm)
        app.state.rag_engine = RagEngine(
            log_retriever=app.state.log_retriever, 
            docs_retriever=app.state.docs_retriever,
            generator=generator,
            context_token_limit=get_settings().context_limit,
            agent_enabled=get_settings().agent_enabled,
            max_agent_loop_iterations=get_settings().agent_loop_max_iterations
        )

        if get_settings().ragas_llm:
            pass 
    except Exception as err:
        logger.exception('Error during app init : ')
        raise RuntimeError(f"App init failed : {err}") from err

    yield

    logger.info("Closing RAG API...")

# app creation
app = FastAPI(
    title = "Ragdologist",
    description = "RAG incident diagnosis project",
    version = "0.0.2",
    lifespan = lifespan
)

# exception handlers
app.add_exception_handler(AppException, handle_app_exception)
app.add_exception_handler(SQLAlchemyError, handle_sql_exception)

# binding main router
app.include_router(main_router, prefix="/api/v1")