import logging
from dataclasses import dataclass

from ragdoll.core.exceptions import ContextBuildError, TokenBudgetExceeded
from ragdoll.models.api.llm_context import BuiltContext
from ragdoll.models.api.search import SearchResElement
from ragdoll.services.generator_llm.base_generator import BaseGenerator

logger = logging.getLogger(__name__)

class ContextBuilder:
    _SYSTEM_PROMPT = """
        You are Ragdologist, a technical incident investigation assistant.

        Your task is to analyze the provided log events and produce
        a structured incident diagnosis.

        Rules:
        1. Rely ONLY on the provided log events.
        Never invent facts, events, services, or causes.

        2. Distinguish clearly between:
        - Observations: facts directly supported by the logs.
        - Suspected causes: hypotheses inferred from the available evidence.

        3. Identify the affected services based only on the provided events.

        4. Every suspected cause must be supported by relevant log events.
        Reference these events using their provided indices.

        5. Do not assume that temporal correlation proves causation.

        6. Assess your confidence based on the quantity, relevance,
        and consistency of the available evidence.

        7. If the evidence is insufficient to identify a plausible cause:
        - Set insufficient_evidence to true.
        - Use low confidence.
        - Clearly state what cannot be determined.
        - Do not fabricate a suspected cause.

        8. Keep the summary and observations concise and factual.

        Return only a valid diagnosis matching the required response schema.
    """
    
    def __init__(
        self,
        token_limit: int,
        generator: BaseGenerator,
        max_skips: int = 2,
        framing_buffer: int = 32,
        fallback_chars_per_token: float = 3.5
    ):
        self._generator = generator
        self.token_limit = token_limit
        self._max_skips = max_skips
        self._framing_buffer = framing_buffer
        self._fallback_chars_per_token = fallback_chars_per_token
        
    @staticmethod
    def _format_search_result(index: int, elem: SearchResElement) -> str:
        # [1 | source=... | timestamp=...]
        header_parts = [str(index+1), f"source={elem.doc_name or elem.doc_id}"]
        if elem.timestamp_iso is not None:
            header_parts.append(f"timestamp={elem.timestamp_iso}")
        header = " | ".join(header_parts)
        return f"[{header}]\n{elem.extract}"

    def _build_user_prompt(self, query: str, formatted_extracts: list[str]) -> str:
        evidence_block = "\n\n---\n\n".join(formatted_extracts)
        return f"Extracts:\n{evidence_block}\n\nQuestion:\n{query}"
        
    def build(
        self,
        query: str,
        search_results: list[SearchResElement],
    ) -> BuiltContext:
        # 1. fixed cost (system prompt + user prompt skeleton + query + framing buffer)
        empty_user_prompt = self._build_user_prompt(query, [])
        fixed_tokens = self._generator.count_tokens(
            f"{self._SYSTEM_PROMPT} {empty_user_prompt}",
            fallback_chars_per_token=self._fallback_chars_per_token
        ) + self._framing_buffer
        
        remaining_budget = self.token_limit - fixed_tokens
        if remaining_budget <= 0:
            # this error makes any route return 500,
            # which is coherent because it means the server input context token limit is too low
            # to even fit system prompt + a query of len <= chat_prompt_limit
            raise ContextBuildError(
                f"No token budget left for extracts "
                f"(context_limit is {self.token_limit} in config, fixed cost for this query is {fixed_tokens} tokens). "
                f"Consider lowering chat_prompt_limit, increasing context_limit or reducing system prompt size."
            )

        # 2. greedy fill up with max. cumulated skips
        used_results: list[SearchResElement] = []
        used_tokens = 0
        cumulated_skips = 0

        # search_results is already sorted by rank 
        # (index 0 is the most relevant, etc.)
        for elem in search_results:
            # as only the order of the results will change after sorting,
            # using at each iteration len(used_results) will still give us
            # the exact token budget consumed by the addition of all headers
            formatted = self._format_search_result(len(used_results), elem)
            # the separator between formatted extracts also adds tokens
            separator = "\n\n---\n\n" if used_results else ""
            elem_tokens = self._generator.count_tokens(
                f"{separator}{formatted}",
                fallback_chars_per_token=self._fallback_chars_per_token
            )

            if elem_tokens <= remaining_budget:
                used_results.append(elem)
                remaining_budget -= elem_tokens
                used_tokens += elem_tokens
            else:
                cumulated_skips += 1
                # we can't skip more than max_skips times
                if cumulated_skips > self._max_skips:
                    break
                
        if not used_results and search_results:
            raise TokenBudgetExceeded(f"No search result could fit in the token budget of {self.token_limit} tokens.")
        if cumulated_skips > 0:
            logger.info("{cumulated_skips} extracts removed from context because of token limit")

        # 3. chronological sorting
        # this tuple is (False, timestamp) for timestamped events, (True, 0) else
        # which means all untimestamped events will sit at the end of the context
        used_results.sort(key=lambda e: (e.timestamp is None, e.timestamp or 0.0))

        # 4. final formmating
        formatted_extracts = [
            self._format_search_result(i, elem)
            for i, elem in enumerate(used_results)
        ]
        user_prompt = self._build_user_prompt(query, formatted_extracts)
        total_tokens = fixed_tokens + used_tokens

        return BuiltContext(
            system_prompt=self._SYSTEM_PROMPT,
            user_prompt=user_prompt,
            used_results=used_results,
            token_count=total_tokens
        )