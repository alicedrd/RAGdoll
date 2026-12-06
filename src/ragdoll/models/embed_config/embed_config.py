from enum import StrEnum
from typing import Annotated, Union

from pydantic import Field

from .local_embed_config import LocalEmbeddingConfig

EmbeddingConfig = Annotated[
    LocalEmbeddingConfig,
    # pydantic va déteminer par le champ "provider" quel model utiliser (grâce au Literal)
    Field(discriminator="provider"),
]