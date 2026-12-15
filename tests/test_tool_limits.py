"""Tests for the main agent's tool limits (no model calls)."""

from types import SimpleNamespace

from langchain.agents.middleware import ModelRequest
from langchain.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel

from expense_agent.tool_limits import MAX_TASK_CALLS, MainAgentToolLimitMiddleware

FILE_TOOLS = ["ls", "read_file", "write_file", "edit_file", "glob", "grep"]
OTHER_TOOLS = ["task", "write_todos", "get_trip_limits", "calculate_hotel_claim"]


def task_calls(*ids: str) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": "task", "args": {"description": "?"}, "id": i} for i in ids],
    )


def visible_tools(messages: list) -> set[str]:
    """Tool names the model is offered after the middleware filters the request."""
    request = ModelRequest(
        model=GenericFakeChatModel(messages=iter([])),
        messages=messages,
        system_message=None,
        tool_choice=None,
        tools=[{"name": name} for name in FILE_TOOLS + OTHER_TOOLS],
        response_format=None,
        state={"messages": messages},
        runtime=None,
    )
    seen = {}
    MainAgentToolLimitMiddleware().wrap_model_call(
        request, lambda r: seen.setdefault("tools", [t["name"] for t in r.tools])
    )
    return set(seen["tools"])


def run_tool_call(name: str, call_id: str, messages: list):
    """Run the tool-call hook; returns the rejection, or "executed" if it went through."""
    request = SimpleNamespace(
        tool_call={"name": name, "args": {}, "id": call_id},
        state={"messages": messages},
    )
    return MainAgentToolLimitMiddleware().wrap_tool_call(request, lambda _: "executed")


QUESTION = HumanMessage("Can I claim a taxi from the airport?")


# --- model request ----------------------------------------------------------
def test_file_tools_hidden_from_model():
    tools = visible_tools([QUESTION])
    assert tools.isdisjoint(FILE_TOOLS)
    assert tools == set(OTHER_TOOLS)


def test_task_offered_until_limit_reached():
    assert "task" in visible_tools([QUESTION, task_calls("t1")])
    assert "task" not in visible_tools([QUESTION, task_calls("t1"), task_calls("t2")])


# --- tool calls -------------------------------------------------------------
def test_file_tool_call_rejected():
    result = run_tool_call("read_file", "r1", [QUESTION])
    assert isinstance(result, ToolMessage)
    assert result.status == "error"
    assert result.tool_call_id == "r1"


def test_other_tool_call_runs():
    assert run_tool_call("get_trip_limits", "g1", [QUESTION]) == "executed"


def test_task_calls_up_to_limit_run():
    messages = [QUESTION, task_calls("t1"), task_calls("t2")]
    assert MAX_TASK_CALLS == 2
    assert run_tool_call("task", "t1", messages) == "executed"
    assert run_tool_call("task", "t2", messages) == "executed"


def test_task_call_over_limit_rejected():
    messages = [QUESTION, task_calls("t1"), task_calls("t2", "t3")]
    result = run_tool_call("task", "t3", messages)
    assert isinstance(result, ToolMessage)
    assert result.status == "error"
    assert "limit" in result.text
