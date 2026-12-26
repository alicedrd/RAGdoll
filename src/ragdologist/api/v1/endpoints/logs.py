import logging
from typing import Annotated

from fastapi import APIRouter, File, UploadFile, status

from ragdologist.api.deps import RagEngineDep, SqlSessionDep
from ragdologist.core.exceptions import EmptyFilenameError
from ragdologist.models.api.logs import AddLogsResponse

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post(
    "",
    status_code=status.HTTP_201_CREATED,
)
async def ingest_logs(
    rag_engine: RagEngineDep,
    session: SqlSessionDep,
    file: Annotated[
        UploadFile,
        File(description="JSON log file to ingest")
    ],
) -> AddLogsResponse:
    content = await file.read()
    if not file.filename:
        raise EmptyFilenameError()
        
    return rag_engine.ingest_logs(session, content, filename=file.filename)
