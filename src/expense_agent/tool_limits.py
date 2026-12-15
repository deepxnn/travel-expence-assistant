"""Middleware that keeps the main agent out of the policy files and caps its `task` calls.

The main agent gets its rules from the policy-researcher brief. When it also has file
tools, it tends to search the documents itself (e.g. for a route distance that is not
there), which multiplies model calls.

deepagents 0.7.46 always gives the main agent a FilesystemMiddleware, whose `tools`
allowlist must include read_file, so the tools are hidden here instead. A HarnessProfile
`excluded_tools` is not an option: profiles are chosen by the model's provider, and
policy-researcher runs on the same model, so it would lose its read tools too.
"""

from collections.abc import Awaitable, Callable, Sequence
from typing import Any

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain.messages import AIMessage, AnyMessage, ToolMessage
from langgraph.prebuilt.tool_node import ToolCallRequest
from langgraph.types import Command

MAIN_AGENT_HIDDEN_TOOLS = frozenset(
    {"ls", "read_file", "write_file", "edit_file", "glob", "grep", "delete", "execute"}
)
TASK_TOOL = "task"
MAX_TASK_CALLS = 2


def _tool_name(tool: Any) -> str | None:
    name = tool.get("name") if isinstance(tool, dict) else getattr(tool, "name", None)
    return name if isinstance(name, str) else None


def _task_call_ids(messages: Sequence[AnyMessage]) -> list[str]:
    """IDs of every `task` call the model has made, in order."""
    return [
        call["id"]
        for msg in messages
        if isinstance(msg, AIMessage)
        for call in msg.tool_calls
        if call["name"] == TASK_TOOL
    ]


def _state_messages(state: Any) -> list[AnyMessage]:
    if isinstance(state, dict):
        return state.get("messages", [])
    return getattr(state, "messages", [])


class MainAgentToolLimitMiddleware(AgentMiddleware):
    """Hide the file tools from the main agent and allow at most `max_task_calls` tasks.

    Tools are removed from the model request, and calls to them are also rejected at
    the tool node, because the tools stay registered there and a model can still name
    one. `task` is hidden once the limit is used; extra `task` calls made in the same
    message are rejected.
    """

    def __init__(
        self,
        hidden_tools: frozenset[str] = MAIN_AGENT_HIDDEN_TOOLS,
        max_task_calls: int = MAX_TASK_CALLS,
    ) -> None:
        super().__init__()
        self.hidden_tools = hidden_tools
        self.max_task_calls = max_task_calls

    def _filter(self, request: ModelRequest) -> ModelRequest:
        hidden = set(self.hidden_tools)
        if len(_task_call_ids(request.messages)) >= self.max_task_calls:
            hidden.add(TASK_TOOL)
        return request.override(tools=[t for t in request.tools if _tool_name(t) not in hidden])

    def _rejection(self, request: ToolCallRequest) -> ToolMessage | None:
        name = request.tool_call["name"]
        call_id = request.tool_call["id"] or ""
        if name in self.hidden_tools:
            reason = (
                f"{name} is not available to you; do not call it again. Use the "
                "policy-researcher brief; if it lacks a rule, call task with a specific "
                "question."
            )
        elif name == TASK_TOOL:
            task_ids = _task_call_ids(_state_messages(request.state))
            if call_id not in task_ids or task_ids.index(call_id) < self.max_task_calls:
                return None
            reason = (
                f"the limit of {self.max_task_calls} task calls per run is reached. "
                "Do not call task again: answer with the briefs you have and say what is "
                "not covered."
            )
        else:
            return None
        return ToolMessage(content=f"Error: {reason}", tool_call_id=call_id, name=name, status="error")

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        return handler(self._filter(request))

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        return await handler(self._filter(request))

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command],
    ) -> ToolMessage | Command:
        return self._rejection(request) or handler(request)

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]],
    ) -> ToolMessage | Command:
        return self._rejection(request) or await handler(request)
