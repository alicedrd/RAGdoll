from fastapi import APIRouter

from ragdologist.api.v1.endpoints import admin, chat, diagnosis, documents, logs, search

main_router = APIRouter()

main_router.include_router(admin.router, prefix="/admin", tags=["Admin"])
main_router.include_router(chat.router, prefix="/chat", tags=["Chat"])
main_router.include_router(diagnosis.router, prefix="/diagnosis", tags=["Diagnosis"])
main_router.include_router(documents.router, prefix="/documents", tags=["Documents"])
main_router.include_router(logs.router, prefix="/logs", tags=["Logs"])
main_router.include_router(search.router, prefix="/search", tags=["Search"])