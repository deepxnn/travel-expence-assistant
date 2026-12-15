"""Construction of the travel & expense Deep Agent."""

import os

from deepagents import create_deep_agent
from deepagents.backends import FilesystemBackend
from deepagents.middleware.filesystem import FilesystemPermission
from dotenv import load_dotenv
from langchain.agents.middleware import TodoListMiddleware
from langchain.agents.structured_output import ToolStrategy
from langchain.chat_models import BaseChatModel, init_chat_model
from langgraph.types import Checkpointer

from expense_agent.answer_guard import AnswerGuardMiddleware
from expense_agent.paths import KNOWLEDGE_BASE_DIR
from expense_agent.policy_lookup import get_trip_limits
from expense_agent.prompts import SYSTEM_PROMPT
from expense_agent.schemas import ExpenseAnswer
from expense_agent.subagents import build_policy_researcher, disable_general_purpose_subagent
from expense_agent.tool_limits import MainAgentToolLimitMiddleware
from expense_agent.tools import (
    calculate_food_claim,
    calculate_hotel_claim,
    check_missing_bills,
    find_approval_tier,
    sum_claim_total,
)


def answer_error_message(error: Exception) -> str:
    """Message sent back to the model when its ExpenseAnswer call cannot be parsed."""
    return (
        f"{ExpenseAnswer.__name__} was not accepted: {error}. Call {ExpenseAnswer.__name__} "
        "again, on its own, exactly once, with valid fields. Leave out a list that has "
        "nothing in it. Do not call any other tool first."
    )


def build_agent(model_name: str | None = None, checkpointer: Checkpointer | None = None):
    """Return the expense agent on a Gemini model, as a compiled LangGraph graph.

    Args:
        model_name: Gemini model to use; defaults to the GEMINI_MODEL env var.
        checkpointer: Optional checkpointer, so a failed run can be resumed on its thread.
    """
    load_dotenv()
    model = init_chat_model(
        model_name or os.environ["GEMINI_MODEL"],
        model_provider="google_genai",
        reasoning_effort=os.environ.get("GEMINI_REASONING_EFFORT", "medium"),
        # Google's SDK counts attempts, not retries: 3 = first call + 2 retries.
        max_retries=3,
    )
    return create_expense_agent(model, checkpointer)


def create_expense_agent(model: BaseChatModel, checkpointer: Checkpointer | None = None):
    """Assemble the expense agent around an already-created chat model.

    The policy-researcher subagent reads policies from knowledge_base/ (mounted
    read-only at "/"); the main agent has no file tools, gets its rules from at most
    two researcher briefs, and does all arithmetic through the calculator tools.
    """
    # virtual_mode confines all file access to knowledge_base/, exposed to the agent as "/".
    backend = FilesystemBackend(root_dir=str(KNOWLEDGE_BASE_DIR), virtual_mode=True)
    read_only = [FilesystemPermission(operations=["write"], paths=["/**"], mode="deny")]
    disable_general_purpose_subagent()

    return create_deep_agent(
        model=model,
        tools=[
            get_trip_limits,
            calculate_hotel_claim,
            calculate_food_claim,
            check_missing_bills,
            sum_claim_total,
            find_approval_tier,
        ],
        system_prompt=SYSTEM_PROMPT,
        subagents=[build_policy_researcher(model, backend)],
        backend=backend,
        permissions=read_only,
        # deepagents 0.7.46 does not include write_todos by default.
        # Main agent only: subagents do not inherit this list unless they are forks.
        middleware=[TodoListMiddleware(), AnswerGuardMiddleware(), MainAgentToolLimitMiddleware()],
        # Explicit ToolStrategy: auto-detection picks ProviderStrategy only for "gemini-3*"
        # names, so fallback models would otherwise answer through different mechanisms.
        response_format=ToolStrategy(ExpenseAnswer, handle_errors=answer_error_message),
        checkpointer=checkpointer,
    )
