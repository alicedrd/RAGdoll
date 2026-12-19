from enum import StrEnum


class PipelineType(StrEnum):
    """
    Represents an ingestion pipeline strategy type.
    Stored in query records & golden eval run records for comparing 
    Ragas metrics between strategies.
    """
    
    V1 = "v1_rawparsing"
    V2 = "v2_pymupdf4llm"