import time

from ragdoll.models.agent.agent_state import AgentMessage, AgentState, MessageRole
from ragdoll.models.agent.tools import ToolCall, ToolResult
from ragdoll.services.agent.agent_tracer import AgentTracer
from ragdoll.services.agent.tool_registry import ToolRegistry
from ragdoll.services.agent.tool_runner import ToolRunner
from ragdoll.services.generator_llm.base_generator import BaseGenerator


class AgentLoop:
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
        
    def run(self, query: str, system_prompt: str) -> AgentState:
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
            agent_res = self._generator.ask_agent(system_prompt, state.message_history, tool_definitions)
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
                self._tracer.record("tool_called", name=tc.name, args=tc.args)
                
                call_key = tc.make_call_key()
                if call_key in state.seen_calls:
                    self._tracer.record("duplicate_tool_call", name=tc.name, args=tc.args)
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