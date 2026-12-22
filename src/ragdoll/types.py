from enum import StrEnum

# all possible value types for a json key
JsonValue = str | int | float | bool
JSON_VALUE_TYPES = (str, int, float, bool)

# document type (used across the project)
class DocumentType(StrEnum):
    LOGS = "logs"
    DOCS = "docs"