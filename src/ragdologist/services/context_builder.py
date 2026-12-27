from itertools import zip_longest
import logging
from dataclasses import dataclass

from ragdologist.core.exceptions import ContextBuildError, TokenBudgetExceeded
from ragdologist.models.api.llm_context import BuiltContext
from ragdologist.models.api.search import SearchResElement
from ragdologist.services.generator_llm.base_generator import BaseGenerator
from ragdologist.utils import current_timestamp_str

logger = logging.getLogger(__name__)

class ContextBuilder:
    _SYSTEM_PROMPT = """
        You are Ragdologist, a technical incident investigation assistant.

        Your task is to analyze the provided log events and produce
        a structured incident diagnosis.

        Rules:
        1. Rely ONLY on the provided log events and .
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
        Include exact timestamps, error codes, versions, and key numeric values
        in observations when relevant to the question.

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
        
    _REDUNDANT_METADATA_KEYS: frozenset[str] = frozenset({
        "timestamp",
        "timestamp_iso",
        "service",
        "severity",
        "doc_id",
        "record_id",
        "doc_name",
        "created_at",
    })
    _MAX_METADATA_VALUE_CHARS = 80
    _MAX_METADATA_LINE_CHARS = 200

    @classmethod
    def _format_metadata(cls, metadata: dict) -> str:
        parts: list[str] = []
        total_len = 0
        for key, value in metadata.items():
            if key in cls._REDUNDANT_METADATA_KEYS:
                continue
            text_val = str(value)
            if len(text_val) > cls._MAX_METADATA_VALUE_CHARS:
                text_val = f"{text_val[: cls._MAX_METADATA_VALUE_CHARS - 3]}..."
            entry = f"{key}={text_val}"
            projected = total_len + len(entry) + (2 if parts else 0)
            if projected > cls._MAX_METADATA_LINE_CHARS:
                if not parts:
                    parts.append(f"{entry[: cls._MAX_METADATA_LINE_CHARS - 3]}...")
                else:
                    parts.append("...")
                break
            parts.append(entry)
            total_len = projected
        return ", ".join(parts)

    @classmethod
    def _format_search_result(cls, index: int, elem: SearchResElement) -> str:
        # [1 | source=... | timestamp=...]
        header_parts = [str(index+1), f"source={elem.doc_name or elem.doc_id}"]
        if elem.timestamp_iso is not None:
            header_parts.append(f"timestamp={elem.timestamp_iso}")
        header = " | ".join(header_parts)
        meta_line = cls._format_metadata(elem.metadata) if elem.metadata else ""
        if meta_line:
            return f"[{header}]\n{elem.extract}\nMetadata: {meta_line}"
        return f"[{header}]\n{elem.extract}"

    def _build_user_prompt(self, query: str, formatted_extracts: list[str]) -> str:
        evidence_block = "\n\n---\n\n".join(formatted_extracts)
        return (
            f"Extracts:\n{evidence_block}\n\n"
            # for queries like "what happened with payment yesterday",
            # the LLM needs to know which log events timestamps "yesterday"
            # is related to
            f"Current date (UTC):\n{current_timestamp_str()}\n\n"
            f"Question:\n{query}"
        )
        
    def build(
        self,
        query: str,
        evidence_logs: list[SearchResElement],
        evidence_docs: list[SearchResElement] | None = None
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

        # 2. greedy fill up with max. cumulated skips for each source
        used_results: list[SearchResElement] = []
        used_tokens = 0
        cumulated_skips_logs = 0
        cumulated_skips_docs = 0
        
        def _count_token_for_evidence(e: SearchResElement) -> int:
            # as only the order of the results will change after sorting,
            # using at each iteration len(used_results) will still give us
            # the exact token budget consumed by the addition of all headers
            formatted = self._format_search_result(len(used_results), e)
            # the separator between formatted extracts also adds tokens
            separator = "\n\n---\n\n" if used_results else ""
            return self._generator.count_tokens(
                f"{separator}{formatted}",
                fallback_chars_per_token=self._fallback_chars_per_token
            )

        # evidences are already sorted by rank 
        # (index 0 is the most relevant, etc.)
        # zip_longest allows us to keep iterating on the longest list
        # even when one of the two is already finished
        for log, doc in zip_longest(evidence_logs, evidence_docs or []):
            # we try to add a log,
            # unless we skipped too many 
            if log is not None and cumulated_skips_logs <= self._max_skips:
                log_tokens = _count_token_for_evidence(log)
                if log_tokens <= remaining_budget:
                    used_results.append(log)
                    remaining_budget -= log_tokens
                    used_tokens += log_tokens
                else:
                    cumulated_skips_logs += 1
                
            # we try to add a doc extract,
            # unless we skipped too many 
            if doc is not None and cumulated_skips_docs <= self._max_skips:
                doc_tokens = _count_token_for_evidence(doc)
                if doc_tokens <= remaining_budget:
                    used_results.append(doc)
                    remaining_budget -= doc_tokens
                    used_tokens += doc_tokens
                else:
                    cumulated_skips_docs += 1
            
            # if both aren't over and we skipped more than max_skips for both, we stop
            # if both are over, we stop
            # if only one is over and we skipped too much for the other one, we also stop
            logs_done = log is None or cumulated_skips_logs > self._max_skips
            docs_done = doc is None or cumulated_skips_docs > self._max_skips
            if logs_done and docs_done:
                break
            
        if not used_results and (evidence_logs or evidence_docs):
            raise TokenBudgetExceeded(f"No search result could fit in the token budget of {self.token_limit} tokens.")
        if cumulated_skips_logs > 0:
            logger.info(f"{cumulated_skips_logs} log events removed from context because of token limit")
        if cumulated_skips_docs > 0:
            logger.info(f"{cumulated_skips_docs} docs extracts removed from context because of token limit")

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