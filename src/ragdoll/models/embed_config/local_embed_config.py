from typing import Literal

from pydantic import BaseModel

from .embed_provider_type import EmbeddingProviderType


class LocalEmbeddingConfig(BaseModel):
  provider: Literal[EmbeddingProviderType.HUGGING_FACE] = EmbeddingProviderType.HUGGING_FACE
  # modèle par défaut
  model: str = "BAAI/bge-small-en-v1.5"