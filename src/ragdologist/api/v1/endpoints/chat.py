from fastapi import APIRouter

from ragdologist.models.api.chat import ChatRequest, ChatResponse
from ragdologist.api.deps import RagEngineDep, SqlSessionDep
from ragdologist.types import DocumentType

router = APIRouter()

# RAG query
@router.post("/logs", response_model = ChatResponse, tags = ["RAG"])
def ask_about_logs(request: ChatRequest, rag_engine: RagEngineDep, sql_session: SqlSessionDep) -> ChatResponse:
    res = rag_engine.ask_question(request.question, request.top_k, sql_session, about_what=DocumentType.LOGS)
    return res

@router.post("/docs", response_model = ChatResponse, tags = ["RAG"])
def ask_about_docs(request: ChatRequest, rag_engine: RagEngineDep, sql_session: SqlSessionDep) -> ChatResponse:
    res = rag_engine.ask_question(request.question, request.top_k, sql_session, about_what=DocumentType.DOCS)
    return res