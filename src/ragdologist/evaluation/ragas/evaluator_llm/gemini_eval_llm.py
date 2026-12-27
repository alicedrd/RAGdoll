import logging
from openai import AsyncOpenAI
from ragas.llms import llm_factory

from ragdologist.models.llm_config.llm_config import LLMConfig

logger = logging.getLogger(__name__)


def get_gemini_eval_llm(config: LLMConfig):
    client = AsyncOpenAI(
        api_key=config.api_key.get_secret_value(),
        base_url=config.base_url_for_ragas,
        max_retries=5,
    )

    original_create = client.chat.completions.create

    async def logged_create(*args, **kwargs):
        response = await original_create(*args, **kwargs)

        logger.debug(
            "Gemini raw response:\n%s",
            response.model_dump_json(indent=2),
        )

        return response

    client.chat.completions.create = logged_create

    return llm_factory(
        model=config.model,
        client=client,
        adapter="instructor",
        max_tokens=8192,
    )