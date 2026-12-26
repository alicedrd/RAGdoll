from typing import cast

from ragas.embeddings import (
    BaseRagasEmbedding,
    HuggingFaceEmbeddings,
    LangchainEmbeddingsWrapper
)
from ragas.embeddings.base import embedding_factory


from ragdologist.models.embed_config.embed_config import EmbeddingConfig


def get_hf_embedding(config: EmbeddingConfig) -> BaseRagasEmbedding:
    return cast(
        # interface="modern" renverra toujours un BaseRagasEmbedding,
        # pas un BaseRagasEmbeddings
        BaseRagasEmbedding,
        embedding_factory(
            provider="huggingface",
            model=config.model,
            interface="modern",
        ),
    )
