from functools import lru_cache
from tkinter.tix import Tree

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from ragdologist.models.embed_config.embed_config import EmbeddingConfig
from ragdologist.models.llm_config.llm_config import LLMConfig
from ragdologist.services.retriever import RetrieverType


class RagSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file = ".env",
        env_nested_delimiter = "__",
        env_file_encoding = "utf-8"
    )

    # SQLite settings (used by doc registry and BM25 retrieval)
    sql_db_url: str = Field(default = ...)
    
    # evaluation settings
    ragas_llm: LLMConfig | None = None
    ragas_embedding: EmbeddingConfig | None = None
    manual_judge_llm: LLMConfig | None = None
    eval_golden_dataset_path: str = "./eval_data/golden_dataset.json"
    
    # pdf parsing settings
    chunk_size: int = 800
    chunk_overlap: int = 100
    
    # pdf retrieval settings
    docs_retriever_type: RetrieverType = RetrieverType.HYBRID
    docs_retriever_db_path: str = "./storage/chromadb/docs"
    docs_retriever_collection_name: str = "docs"
    
    # log retrieval settings
    log_retriever_type: RetrieverType = RetrieverType.HYBRID
    log_retriever_db_path: str = "./storage/chromadb/logs"
    log_retriever_collection_name: str = "logs"

    # generation settings
    rag_llm: LLMConfig = Field(default = ...)
    context_limit: int = 4000
    
    # agent settings
    agent_enabled: bool = True
    agent_loop_max_iterations: int = 5
    
    # query settings
    chat_query_max_length: int = 2000

# plutot que d'instancier settings à l'import,
# ce qui forcerait pydantic à lire le .env et ne permettrait
# pas d'utiliser monkeypatch dans les tests
@lru_cache
def get_settings() -> RagSettings:
    return RagSettings()