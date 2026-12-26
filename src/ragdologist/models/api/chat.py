from pydantic import BaseModel, Field

from ragdologist.core.config import get_settings

# RAG Query models
class ChatRequest(BaseModel):
    question: str = Field(
        ...,
        min_length = 3,
        max_length = get_settings().chat_query_max_length,
        description = "The question you want to ask the RAG",
        examples = ["What do the docs say about payment ?"]
    )
    top_k: int = Field(
        default = 3,
        ge = 1, # min. 1,
        le = 15, # max. 15
        description = "Number of chunks of contexts to use to answer the question"
    )

class ChatResponse(BaseModel):
    answer: str
    sources: list[str]
