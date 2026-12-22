from datetime import datetime
from xml.dom.minidom import Document
from sqlalchemy import DateTime, Enum, Integer, String, func
from sqlalchemy.orm import Mapped, mapped_column

from ragdoll.types import DocumentType

from .decl_base import AppDeclarativeBase

class DocRecord(AppDeclarativeBase):
    __tablename__ = "documents"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    doc_name: Mapped[str] = mapped_column(String, nullable=False)
    content_type: Mapped[str] = mapped_column(String, nullable=False)
    size_in_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    chunk_count: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    doc_type: Mapped[DocumentType] = mapped_column(
        Enum(
            DocumentType,
            name="doc_type",
            values_callable=lambda obj: [str(m.value) for m in obj],
        ),
        nullable=False
    )

