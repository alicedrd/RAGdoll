from dataclasses import dataclass

from ragdologist.models.api.search import SearchResElement


@dataclass
class BuiltContext:
    system_prompt: str
    user_prompt: str
    used_results: list[SearchResElement]
    token_count: int