import logging
from math import ceil
from typing import override

from fastapi import status
from google import genai
from google.genai import errors
from google.genai.local_tokenizer import LocalTokenizer
from pydantic import BaseModel, ValidationError

from ragdologist.core.exceptions import (
    AppException,
    BlacklistViolationError,
    GenerationExhaustedError,
    OtherGeneratorError,
    PolicyViolatedError,
    RemoteFailureError,
    RemoteTimeoutError,
    ServiceOverloadError,
)
from ragdologist.models.agent.agent_state import AgentMessage, MessageRole
from ragdologist.models.agent.response import AgentResponse
from ragdologist.models.agent.tools import ToolCall, ToolDefinition
from ragdologist.models.api.diagnosis import RawLLMIncidentDiagnosis
from ragdologist.models.api.llm_context import BuiltContext
from ragdologist.models.llm_config.gemini_config import GeminiConfig
from ragdologist.services.generator_llm.base_generator import BaseGenerator

from .retry_policy import global_retry_policy

logger = logging.getLogger(__name__)

class GeminiGenerator(BaseGenerator):
    def __init__(self, config: GeminiConfig):
        logger.info('Initializing Gemini API client')
        self._client = genai.Client(api_key = config.api_key.get_secret_value())
        self._model = config.model
        self.tokenizer = LocalTokenizer(model_name=config.model)
        self._TEMPERATURE = config.temperature

    # build exception from a blocked prompt/halted generation response
    def _build_exception_from_response(self, prompt: str, res: genai.types.GenerateContentResponse) -> AppException:
        # API may have blocked the prompt without even an attempt to generate a response
        if not res.candidates or len(res.candidates) == 0:
            block_reason = getattr(res.prompt_feedback, "block_reason", "EMPTY_REASON")
            if block_reason == "BLOCKLIST":
                logger.warning(f"Input prompt violated blocklist. Full prompt : {prompt}")
                return BlacklistViolationError("Prompt violated internal blocklist")
            else:
                logger.warning(f"Input prompt or context violates Gemini content policy ({block_reason}).\nFull input prompt : {prompt}", exc_info=True)
                return PolicyViolatedError("Input prompt or context violates Gemini content policy")

        # text generation halted during generation
        finish_reason = getattr(res.candidates[0], "finish_reason", "UNKNOWN")
        if finish_reason in ["SAFETY", "RECITATION"]:
            logger.warning(f"During generation, response violated Gemini content/copyright policy ({finish_reason}). Full prompt: {prompt}", exc_info=True)
            return PolicyViolatedError("Gemini content or copyright policy violated during generation. This is probably imputable to prompt")
        elif finish_reason == "MAX_TOKENS":
            logger.critical(f"During generation, response exceed token limit. Prompt: {prompt}")
            return OtherGeneratorError()
        else:
            logger.warning("Generation halted for unknown reasons")
            return RemoteFailureError()
    
    # count Gemini tokens
    @override
    def count_tokens(
        self, 
        text: str,
        fallback_chars_per_token: float
    ) -> int:
        try:
            result = self.tokenizer.count_tokens(text)
            return int(result.total_tokens)
        except Exception as e:
            logger.warning(f"local tokenizer raised {e!s}\nusing fallback naive token count({fallback_chars_per_token} chars per token)")
            estimate = ceil(len(text) / fallback_chars_per_token)
            return estimate

    # reusable generate_content call helper
    def _call_generate_content(
        self,
        contents: str | list[genai.types.Content],
        config: genai.types.GenerateContentConfig,
    ) -> genai.types.GenerateContentResponse:
        logger.info(f"Sending query to model {self._model}")
        
        @global_retry_policy
        def _call_with_retry() -> genai.types.GenerateContentResponse:
            return self._client.models.generate_content(
                model=self._model,
                contents=contents,
                config=config,
            )
            
        try:
            return _call_with_retry()
        except errors.APIError as e:
            if e.code == status.HTTP_429_TOO_MANY_REQUESTS:
                logger.critical(f"Gemini API resource exhausted : {e.message}", exc_info=True)
                raise ServiceOverloadError("Too many requests or service overload : retry later.") from e
            elif e.code == status.HTTP_401_UNAUTHORIZED:
                logger.critical(f"Auth failure in Gemini API call ; check API key. {e.message}", exc_info=True)
                raise OtherGeneratorError() from e
            elif e.code == status.HTTP_400_BAD_REQUEST:
                logger.warning(f"Prompt returned Invalid argument error from Gemini API. May refer to use of a forbidden parameter or context overflow. {e.message}", exc_info=True)
                raise OtherGeneratorError() from e
            elif (
                e.code == status.HTTP_500_INTERNAL_SERVER_ERROR
                or e.code == status.HTTP_503_SERVICE_UNAVAILABLE
            ):
                logger.warning(f"Gemini API unavailable : {e.message}", exc_info=True)
                raise RemoteFailureError() from e
            elif e.code == status.HTTP_504_GATEWAY_TIMEOUT:
                logger.warning(f"Gemini API call exceed timeout : {e.message}", exc_info=True)
                raise RemoteTimeoutError() from e
            else:
                logger.critical(f"Unknown error returned from Gemini API without attempt of text generation : {e.code}, {e.message}", exc_info=True)
                raise OtherGeneratorError() from e
            
    #### text-expecting calls

    # send a traditional prompt to Gemini (waiting for test, not a tool call)
    def _send_and_expect_text(
        self,
        context: BuiltContext,
        response_schema: type[BaseModel] | None = None,
        temperature: float | None = None,
    ) -> str:
        config = genai.types.GenerateContentConfig(
            system_instruction=context.system_prompt,
            temperature=self._TEMPERATURE if temperature is None else temperature,
            automatic_function_calling=genai.types.AutomaticFunctionCallingConfig(disable=True),
            **(
                {"response_mime_type": "application/json", "response_schema": response_schema}
                if response_schema is not None
                else {}
            ),
        )

        res = self._call_generate_content(contents=context.user_prompt, config=config)
        try:
            if not res.text:
                raise self._build_exception_from_response(context.user_prompt, res)
            return res.text
        except ValueError as e:
            raise self._build_exception_from_response(context.user_prompt, res) from e
        
    # basic ask (no response chema)
    @override
    def ask(self, context: BuiltContext) -> str:
        return self._send_and_expect_text(context)
    
    # generic structured Pydantic output generation
    @override
    def generate_structured[TModel: BaseModel](
        self,
        context: BuiltContext,
        response_schema: type[TModel],
        *,
        temperature: float | None = None,
    ) -> TModel:
        raw = self._send_and_expect_text(
            context,
            response_schema=response_schema,
            temperature=temperature,
        )
        try:
            return response_schema.model_validate_json(raw)
        except ValidationError as e:
            logger.warning(
                f"model returned invalid JSON schema for {response_schema.__name__}: {raw}",
                exc_info=True,
            )
            raise RemoteFailureError(
                f"Model returned an invalid {response_schema.__name__} format"
            ) from e

    # asking for diagnosis
    @override
    def generate_diagnosis(self, context: BuiltContext) -> RawLLMIncidentDiagnosis:
        return self.generate_structured(context, RawLLMIncidentDiagnosis)
        
    #### tool calling related
    def _tool_definitions_to_gemini_tools(
        self, tool_definitions: list[ToolDefinition]
    ) -> list[genai.types.Tool]:
        if not tool_definitions:
            return []
        declarations = [
            genai.types.FunctionDeclaration(
                name=td.name,
                description=td.description,
                parameters_json_schema=td.args_schema,
            )
            for td in tool_definitions
        ]
        return [genai.types.Tool(function_declarations=declarations)]
    
    def _message_history_to_gemini_contents(
        self, message_history: list[AgentMessage]
    ) -> list[genai.types.Content]:
        """
        Converts a list[AgentMessage] message history to Gemini's own history system
        (Contents and Parts).
        """
        
        contents: list[genai.types.Content] = []
        # used to flag consecutive tool calls and group them in a single Content
        last_was_tool = False

        for msg in message_history:
            if msg.role == MessageRole.USER:
                contents.append(
                    genai.types.Content(
                        role="user",
                        parts=[genai.types.Part.from_text(text=msg.text or "")],
                    )
                )
                last_was_tool = False

            elif msg.role == MessageRole.ASSISTANT:
                parts: list[genai.types.Part] = []
                if msg.text:
                    parts.append(genai.types.Part.from_text(text=msg.text))
                for tc in msg.tool_calls:
                    thought_signature = (tc.provider_metadata or {}).get("thought_signature")
                    parts.append(
                        genai.types.Part(
                            function_call=genai.types.FunctionCall(
                                id=tc.id,
                                name=tc.name,
                                args=tc.args,
                            ),
                            thought_signature=thought_signature,
                        )
                    )
                if parts:
                    contents.append(genai.types.Content(role="model", parts=parts))
                last_was_tool = False

            elif msg.role == MessageRole.TOOL:
                if msg.tool_result is None:
                    logger.warning("Skipping TOOL message with empty tool_result")
                    continue
                tr = msg.tool_result
                response_payload = {
                    "success": tr.success,
                    "data": tr.data,
                    "error": tr.error,
                }
                part = genai.types.Part.from_function_response(
                    name=tr.name,
                    response=response_payload,
                )
                # groups successive tool responses in a single role="user" Content
                if last_was_tool and contents and contents[-1].parts is not None:
                    contents[-1].parts.append(part)
                else:
                    contents.append(genai.types.Content(role="user", parts=[part]))
                last_was_tool = True

            elif msg.role == MessageRole.SYSTEM:
                logger.warning("ignoring SYSTEM message in message_history: use system_prompt parameter instead")

        return contents
    
    def _gemini_response_to_agent_response(
        self,
        res: genai.types.GenerateContentResponse,
        debug_prompt: str,
    ) -> AgentResponse:
        if not res.candidates or not res.candidates[0].content or not res.candidates[0].content.parts:
            raise self._build_exception_from_response(debug_prompt, res)

        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []

        for part in res.candidates[0].content.parts:
            if part.function_call:
                fc = part.function_call
                if not fc.name:
                    logger.error(f"Gemini returned a function_call without a name: {fc}")
                    raise RemoteFailureError("model returned a tool call without a function name")
                provider_metadata = (
                    {"thought_signature": part.thought_signature}
                    if part.thought_signature is not None
                    else None
                )
                tool_calls.append(
                    ToolCall(
                        id=fc.id,
                        name=fc.name,
                        args=dict(fc.args) if fc.args else {},
                        provider_metadata=provider_metadata,
                    )
                )
            elif part.text:
                text_parts.append(part.text)

        text = "\n".join(text_parts) if text_parts else None
        if text is None and not tool_calls:
            raise self._build_exception_from_response(debug_prompt, res)

        return AgentResponse(text=text, tool_calls=tool_calls)
    
    @override
    def ask_agent(
        self,
        system_prompt: str,
        message_history: list[AgentMessage],
        tool_definitions: list[ToolDefinition],
    ) -> AgentResponse: 
        """
        An agentic loop turn.
        """
        
        gemini_tools = self._tool_definitions_to_gemini_tools(tool_definitions)
        config = genai.types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=self._TEMPERATURE,
            automatic_function_calling=genai.types.AutomaticFunctionCallingConfig(disable=True),
            **({"tools": gemini_tools} if gemini_tools else {})
        )
        contents = self._message_history_to_gemini_contents(message_history)
        res = self._call_generate_content(contents=contents, config=config)
        return self._gemini_response_to_agent_response(res, debug_prompt=system_prompt)
        
    # returns model name
    def get_model_name(self) -> str:
        return self._model