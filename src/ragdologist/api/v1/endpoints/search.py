from io import BytesIO
from typing import Annotated
import logging
from fastapi import APIRouter, File, Form, UploadFile, status

from ragdologist.models.api.search import SearchRequest, SearchResElement
from ragdologist.api.deps import RagEngineDep, SqlSessionDep
from ragdologist.types import DocumentType
from ragdologist.utils import clean_name

logger = logging.getLogger(__name__)

router = APIRouter()

# search contextual informations based on query
@router.post(
    "/logs",
    response_model = list[SearchResElement]
)
async def search_logs(
    rag_engine: RagEngineDep,
    session: SqlSessionDep,
    req: SearchRequest
):
    return rag_engine.search(req.query, req.top_k, type=DocumentType.LOGS)

@router.post(
    "/docs",
    response_model = list[SearchResElement]
)
async def search_docs(
    rag_engine: RagEngineDep,
    session: SqlSessionDep,
    req: SearchRequest
):
    return rag_engine.search(req.query, req.top_k, type=DocumentType.DOCS)