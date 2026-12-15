"""Construction of the travel & expense Deep Agent."""

import os

from deepagents import create_deep_agent
from deepagents.backends import FilesystemBackend
from deepagents.middleware.filesystem import FilesystemPermission
from dotenv import load_dotenv
from langchain.agents.middleware import TodoListMiddleware
from langchain.agents.structured_output import ToolStrategy
from langchain.chat_models import init_chat_model
from langgraph.types import Checkpointer

from expense_agent.answer_guard import AnswerGuardMiddleware
from expense_agent.paths import KNOWLEDGE_BASE_DIR
from expense_agent.policy_lookup import get_trip_limits
from expense_agent.prompts import SYSTEM_PROMPT
from expense_agent.schemas import ExpenseAnswer
from expense_agent.tools import (
    calculate_food_claim,
    calculate_hotel_claim,
    check_missing_bills,
    find_approval_tier,
    sum_claim_total,
)


def build_agent(model_name: str | None = None, checkpointer: Checkpointer | None = None):
    """Return the expense agent as a compiled LangGraph graph.

    The agent reads policies from knowledge_base/ (mounted read-only at "/") and does
    all arithmetic through the calculator tools.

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

    # virtual_mode confines all file access to knowledge_base/, exposed to the agent as "/".
    backend = FilesystemBackend(root_dir=str(KNOWLEDGE_BASE_DIR), virtual_mode=True)
    read_only = [FilesystemPermission(operations=["write"], paths=["/**"], mode="deny")]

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
        backend=backend,
        permissions=read_only,
        # deepagents 0.7.46 does not include write_todos by default.
        middleware=[TodoListMiddleware(), AnswerGuardMiddleware()],
        # Explicit ToolStrategy: auto-detection picks ProviderStrategy only for "gemini-3*"
        # names, so fallback models would otherwise answer through different mechanisms.
        response_format=ToolStrategy(ExpenseAnswer),
        checkpointer=checkpointer,
    )
