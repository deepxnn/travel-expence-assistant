"""Run one question through the expense agent, falling back to other models when needed.

Fallback is per run, not per model call: if a model fails mid-run, the attempt is
discarded and the question restarts from scratch on the next model, so every answer
comes from a single model.

A 503 (model overloaded) is usually brief, so the same model is retried first. Each
run is checkpointed, so the retry resumes from the failed step and keeps the run's
progress. A 429 (quota) falls back immediately.

Each run (one model attempt) may make at most MAX_MODEL_CALLS_PER_RUN model calls,
counting the policy-researcher's calls too, so a model stuck in a loop cannot burn the
API quota.
"""

import os
import time
import uuid
from collections.abc import Generator, Iterator
from dataclasses import dataclass
from typing import Any, Literal

from dotenv import load_dotenv
from langchain.messages import HumanMessage
from langchain_google_genai.chat_models import GoogleAPIError, GoogleRateLimitError
from langgraph.checkpoint.memory import InMemorySaver

from expense_agent.agent import build_agent
from expense_agent.schemas import ExpenseAnswer

# Waits before each resume on the same model after a 503; one entry per extra attempt.
OVERLOADED_RETRY_WAITS = (15, 30, 60)
# Normal runs take 5-20 calls (main agent and policy-researcher together).
MAX_MODEL_CALLS_PER_RUN = 30


class AllModelsUnavailableError(RuntimeError):
    """Every configured model failed with a rate-limit or server error."""


class ModelCallLimitError(RuntimeError):
    """A run reached MAX_MODEL_CALLS_PER_RUN model calls without finishing."""

    def __init__(self, model: str, calls: int) -> None:
        super().__init__(
            f"{model} made {calls} model calls without finishing the answer, so the run "
            "was stopped."
        )
        self.model = model
        self.calls = calls


@dataclass
class _CallBudget:
    """Counts the model calls of one run, across 503 resumes."""

    limit: int
    used: int = 0

    def spend(self, namespace: tuple[str, ...], chunk: dict[str, Any], model_name: str) -> None:
        """Count a "model" update; raise once the limit is reached and the run goes on.

        The limit-th call may still finish the run: a main-agent update carrying the
        structured answer is the last one, so it is allowed through.
        """
        model_update = chunk.get("model")
        if model_update is None:
            return
        self.used += 1
        if self.used < self.limit:
            return
        finishing = not namespace and isinstance(model_update, dict) and model_update.get("structured_response")
        if not finishing:
            raise ModelCallLimitError(model_name, self.used)


@dataclass
class RunEvent:
    """One event from `stream_with_fallback`.

    kind:
        "attempt"  - a run is starting; `model` is the model used.
        "update"   - a LangGraph stream update; `update` is {node_name: node_update}.
                     `namespace` is () for the main agent and non-empty for a
                     subagent run started by the `task` tool.
        "retry"    - `model` failed with HTTP `status_code`; the run resumes from the
                     failed step on the same model after `wait_seconds`.
        "fallback" - `model` failed with HTTP `status_code`; `next_model` is tried next.
        "done"     - the run finished; `model` produced `answer` (None if the model
                     ended without a structured answer).
    """

    kind: Literal["attempt", "update", "retry", "fallback", "done"]
    model: str
    update: dict[str, Any] | None = None
    namespace: tuple[str, ...] = ()
    status_code: int | None = None
    next_model: str | None = None
    wait_seconds: int | None = None
    answer: ExpenseAnswer | None = None


def model_chain() -> list[str]:
    """GEMINI_MODEL followed by the GEMINI_FALLBACK_MODELS entries, without duplicates."""
    load_dotenv()
    names = [os.environ["GEMINI_MODEL"]]
    names += os.environ.get("GEMINI_FALLBACK_MODELS", "").split(",")
    chain: list[str] = []
    for name in (n.strip() for n in names):
        if name and name not in chain:
            chain.append(name)
    return chain


def _unavailable_status(error: Exception) -> int | None:
    """HTTP status if `error` is a rate-limit or server error worth falling back on."""
    if isinstance(error, GoogleRateLimitError):
        return 429
    if isinstance(error, GoogleAPIError):
        return error.code or 500
    return None


def _stream_segment(
    agent, graph_input: dict | None, config: dict, model_name: str, budget: _CallBudget
) -> Generator[RunEvent, None, ExpenseAnswer | None]:
    """Stream until the run ends or fails; return a structured answer if one was produced.

    graph_input=None resumes the thread from its last checkpoint instead of starting over.

    Raises:
        ModelCallLimitError: If the run uses up `budget` without finishing.
    """
    answer = None
    for namespace, chunk in agent.stream(
        graph_input, config, stream_mode="updates", subgraphs=True
    ):
        # ToolStrategy puts the parsed answer in the main agent's "model" node update.
        model_update = chunk.get("model")
        if not namespace and isinstance(model_update, dict) and model_update.get("structured_response"):
            answer = model_update["structured_response"]
        yield RunEvent("update", model_name, update=chunk, namespace=namespace)
        budget.spend(namespace, chunk, model_name)
    return answer


def stream_with_fallback(question: str) -> Iterator[RunEvent]:
    """Answer `question`, yielding each stream update as it happens.

    Tries each model from `model_chain()` in order. A 503 resumes the run on the same
    model from the failed step, after each wait in OVERLOADED_RETRY_WAITS, then falls
    back; a 429 or other 5xx error falls back to the next model at once. A fallback
    always restarts from scratch. Any other error propagates unchanged.

    Raises:
        AllModelsUnavailableError: If every model failed with a 429 or 5xx error.
        ModelCallLimitError: If a run reaches MAX_MODEL_CALLS_PER_RUN model calls
            without finishing. There is no fallback: a looping run is not a model outage.
    """
    chain = model_chain()
    failures: list[str] = []

    for index, model_name in enumerate(chain):
        # A new agent, checkpointer and thread per model, so a fallback shares no state.
        agent = build_agent(model_name, checkpointer=InMemorySaver())
        config = {"configurable": {"thread_id": str(uuid.uuid4())}}
        graph_input: dict | None = {"messages": [HumanMessage(question)]}
        answer = None
        budget = _CallBudget(MAX_MODEL_CALLS_PER_RUN)
        yield RunEvent("attempt", model_name)

        for retry in range(len(OVERLOADED_RETRY_WAITS) + 1):
            try:
                answer = (
                    yield from _stream_segment(agent, graph_input, config, model_name, budget)
                ) or answer
            except Exception as error:
                status = _unavailable_status(error)
                if status is None:
                    raise
                if status == 503 and retry < len(OVERLOADED_RETRY_WAITS):
                    wait = OVERLOADED_RETRY_WAITS[retry]
                    yield RunEvent("retry", model_name, status_code=status, wait_seconds=wait)
                    time.sleep(wait)
                    graph_input = None  # resume from the last checkpoint
                    continue
                failures.append(f"{model_name} ({status})")
                next_model = chain[index + 1] if index + 1 < len(chain) else None
                yield RunEvent("fallback", model_name, status_code=status, next_model=next_model)
                break

            yield RunEvent("done", model_name, answer=answer)
            return

    raise AllModelsUnavailableError(
        "All models are unavailable: " + ", ".join(failures) + ". Try again in a minute."
    )
