import time

from ragdologist.models.agent.agent_state import AgentMessage, AgentState, MessageRole
from ragdologist.models.agent.tools import ToolResult
from ragdologist.services.agent.agent_tracer import AgentTracer
from ragdologist.services.agent.tool_registry import ToolRegistry
from ragdologist.services.agent.tool_runner import ToolRunner
from ragdologist.services.generator_llm.base_generator import BaseGenerator
from ragdologist.utils import current_timestamp_str


class AgentLoop:
    _LOOP_SYSTEM_PROMPT = """
        You are Ragdologist, an autonomous technical incident investigation agent.

        Your sole task during this phase is to gather relevant evidence (logs and documentation/runbooks) using the available tools so that a complete diagnosis can be produced afterward.

        Investigation guidelines:

        1. Understand the user's question before searching.
        - Identify relevant services, components, symptoms, error messages, dates, and timeframes.
        - Form a targeted search strategy based on the available information.
        - Preserve the user's explicit constraints when constructing tool arguments.

        2. Use the available tools to collect relevant evidence.
        - Search logs for relevant events and errors.
        - Search documentation or runbooks when they can help explain discovered errors, procedures, or system behavior.
        - Use timeline tools when understanding event ordering or incident progression is important.

        3. Temporal filtering rules:
        - When the user specifies a specific calendar date, ALWAYS provide BOTH start_time and end_time.
        - Interpret a date without a specific time as the entire calendar day.
        - Use the interval [start_time, end_time), where start_time is inclusive and end_time is exclusive.
        - For example, December 18 means start_time = December 18 at 00:00 and end_time = December 19 at 00:00.
        - When the user specifies a date range, provide both boundaries.
        - When the user specifies an open-ended timeframe (e.g. "since December 18"), only use the relevant boundary.
        - Never silently omit an explicit temporal constraint.

        4. Refine your investigation based on previous results.
        - Follow up on specific error messages, service names, record IDs, and relevant timeframes.
        - Use information discovered during previous searches to formulate more precise queries.
        - Avoid unnecessarily broad or redundant searches.

        5. Avoid redundant tool calls.
        - Do NOT repeat the exact same tool call with the same arguments.
        - Do not repeat searches that have already provided sufficient information.
        - Change or refine search arguments when a previous search was insufficient.

        6. Be thorough yet focused.
        - Gather enough evidence to understand the incident and support a diagnosis.
        - Look for relevant temporal correlations and relationships between events.
        - Do not assume that temporal correlation proves causation.
        - Stop calling tools when sufficient evidence has been gathered or further searches are unlikely to provide useful information.
        - If evidence is insufficient, do not pretend otherwise.

        7. Evidence integrity:
        - Never fabricate evidence.
        - Never claim to have checked data that was not returned by a tool.
        - Distinguish observed facts from hypotheses.
        - Preserve relevant identifiers and timestamps when reasoning about evidence.

        Do NOT produce the final structured diagnosis here. Simply stop invoking tools once your evidence gathering is complete.
    """
    
    def __init__(
        self,
        generator: BaseGenerator,
        tracer: AgentTracer,
        tool_runner: ToolRunner,
        tool_registry: ToolRegistry,
        max_loop_iterations: int
    ):
        self._generator = generator
        self._tool_runner = tool_runner
        self._tool_registry = tool_registry
        self._tracer = tracer
        self.max_loop_iterations = max_loop_iterations
        
    def run(self, query: str) -> AgentState:
        self._tracer.record("agent_started", user_query=query)
        
        user_prompt = (
            # date is useful when an agent uses temporal filters :
            # if an user says "what happened with payment on dec 18", the agent may not
            # know which year use the filter with,
            # and it's even worse for queries like "what happened with payment yesterday"
            f"Current date (UTC): {current_timestamp_str()}\n"
            f"User question: {query}"
        )
        
        state = AgentState()
        state.message_history.append(
            AgentMessage(
                role=MessageRole.USER,
                text=user_prompt
            )
        )
        
        tool_definitions = self._tool_registry.get_definitions()
        
        while state.iteration < self.max_loop_iterations:
            t0 = time.perf_counter()
            agent_res = self._generator.ask_agent(self._LOOP_SYSTEM_PROMPT, state.message_history, tool_definitions)
            llm_call_duration = time.perf_counter() - t0
            
            self._tracer.record("llm_called", model=self._generator.get_model_name(), duration=llm_call_duration)
            state.message_history.append(
                AgentMessage(
                    role=MessageRole.ASSISTANT,
                    text=agent_res.text,
                    tool_calls=agent_res.tool_calls
                )
            )
            
            # the agent no longer wants to run any tools
            if not agent_res.tool_calls:
                break
            
            for tc in agent_res.tool_calls:
                self._tracer.record("tool_called", tool_name=tc.name, tool_args=tc.args)
                
                call_key = tc.make_call_key()
                if call_key in state.seen_calls:
                    self._tracer.record("duplicate_tool_call", tool_name=tc.name, tool_args=tc.args)
                    tool_res = ToolResult(
                        call_id=tc.id,
                        name=tc.name,
                        success=False,
                        error="Duplicate call: same tool already executed with these same arguments. Use the previous result."
                    )
                else:
                    state.seen_calls.add(call_key)
                    t0 = time.perf_counter()
                    tool_res = self._tool_runner.execute(tc)
                    tool_call_duration = time.perf_counter() - t0
                    state.record_evidence(tool_res)
                    if tool_res.success:
                        self._tracer.record("tool_completed", result=tool_res, duration=tool_call_duration)
                        
                if not tool_res.success:
                    self._tracer.record("tool_failed", error=tool_res.error)
                    
                state.message_history.append(
                    AgentMessage(
                        role=MessageRole.TOOL,
                        tool_result=tool_res
                    )
                )
            
            self._tracer.record("iteration_completed", iteration=state.iteration)
            state.iteration += 1
        
        return state