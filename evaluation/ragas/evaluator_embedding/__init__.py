from collections.abc import Callable

from ragas.embeddings import BaseRagasEmbedding

from ragdologist.models.embed_config.embed_config import EmbeddingConfig
from ragdologist.models.embed_config.embed_provider_type import EmbeddingProviderType

from .hf_local_eval_embed import get_hf_embedding

_RAGAS_EVAL_EMBED_FACTORIES: dict[EmbeddingProviderType, Callable[[EmbeddingConfig], BaseRagasEmbedding]] = {
    EmbeddingProviderType.HUGGING_FACE: get_hf_embedding
}

def get_evaluator_embedding(config: EmbeddingConfig) -> BaseRagasEmbedding:
    factory = _RAGAS_EVAL_EMBED_FACTORIES.get(config.provider)
    if factory is None:
        raise ValueError(f"Unknown embedding provider type: {config.provider}")
    return factory(config)

__all__ = ["get_evaluator_embedding"]