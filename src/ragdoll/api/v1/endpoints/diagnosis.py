from fastapi import APIRouter

from ragdoll.models.api.chat import ChatRequest, ChatResponse
from ragdoll.api.deps import RagEngineDep, SqlSessionDep
from ragdoll.models.api.diagnosis import DiagnosisRequest, IncidentDiagnosis
from ragdoll.types import DocumentType

router = APIRouter()

# diagnosis request
@router.post("", response_model = IncidentDiagnosis, tags = ["RAG"])
def diagnosis(request: DiagnosisRequest, rag_engine: RagEngineDep, sql_session: SqlSessionDep) -> IncidentDiagnosis:
    res = rag_engine.generate_diagnosis(
        request.question, 
        request.top_k, 
        sql_session,
        metadata_filters=request.metadata_filters,
        start_time=request.start_time,
        end_time=request.end_time
    )
    return res.diagnosis