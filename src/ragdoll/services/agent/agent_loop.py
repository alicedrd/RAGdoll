import time

from ragdoll.models.agent.agent_state import AgentMessage, AgentState, MessageRole
from ragdoll.models.agent.tools import ToolResult
from ragdoll.services.agent.agent_tracer import AgentTracer
from ragdoll.services.agent.tool_registry import ToolRegistry
from ragdoll.services.agent.tool_runner import ToolRunner
from ragdoll.services.generator_llm.base_generator import BaseGenerator


class AgentLoop:
    _LOOP_SYSTEM_PROMPT = """
        You are Ragdologist, an autonomous technical incident investigation agent.

        Your sole task during this phase is to gather relevant evidence (logs and documentation/runbooks) using the available tools so that a complete diagnosis can be produced afterward.

        Investigation guidelines:
        1. Start by understanding the user's question and form a targeted search strategy.
        2. Use the available tools to collect both relevant log events and supporting documentation or procedures when applicable.
        3. Refine your queries based on what you discover: follow up on specific error messages, service names, record IDs, or timeframes found in earlier results.
        4. Do NOT repeat the exact same tool call with the same arguments.
        5. Be thorough yet focused: stop calling tools as soon as you have gathered sufficient evidence to explain the incident, or when further searches no longer yield useful new information.
        6. Never fabricate evidence or claim to have checked data that was not returned by a tool.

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
        
        state = AgentState()
        state.message_history.append(
            AgentMessage(
                role=MessageRole.USER,
                text=query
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