"""Run one question through the expense agent, falling back to other models when needed.

Fallback is per run, not per model call: if a model fails mid-run, the attempt is
discarded and the question restarts from scratch on the next model, so every answer
comes from a single model.
"""

import os
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Literal

from dotenv import load_dotenv
from langchain.messages import HumanMessage
from langchain_google_genai.chat_models import GoogleAPIError, GoogleRateLimitError

from expense_agent.agent import build_agent
from expense_agent.schemas import ExpenseAnswer


class AllModelsUnavailableError(RuntimeError):
    """Every configured model failed with a rate-limit or server error."""


@dataclass
class RunEvent:
    """One event from `stream_with_fallback`.

    kind:
        "attempt"  - a run is starting; `model` is the model used.
        "update"   - a LangGraph stream update; `update` is {node_name: node_update}.
        "fallback" - `model` failed with HTTP `status_code`; `next_model` is tried next.
        "done"     - the run finished; `model` produced `answer` (None if the model
                     ended without a structured answer).
    """

    kind: Literal["attempt", "update", "fallback", "done"]
    model: str
    update: dict[str, Any] | None = None
    status_code: int | None = None
    next_model: str | None = None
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


def stream_with_fallback(question: str) -> Iterator[RunEvent]:
    """Answer `question`, yielding each stream update as it happens.

    Tries each model from `model_chain()` in order. A 429 or 5xx error restarts the
    question on the next model; any other error propagates unchanged.

    Raises:
        AllModelsUnavailableError: If every model failed with a 429 or 5xx error.
    """
    chain = model_chain()
    failures: list[str] = []

    for index, model_name in enumerate(chain):
        yield RunEvent("attempt", model_name)
        agent = build_agent(model_name)
        answer = None
        try:
            for chunk in agent.stream({"messages": [HumanMessage(question)]}, stream_mode="updates"):
                # ToolStrategy puts the parsed answer in the "model" node's update.
                model_update = chunk.get("model")
                if isinstance(model_update, dict) and model_update.get("structured_response"):
                    answer = model_update["structured_response"]
                yield RunEvent("update", model_name, update=chunk)
        except Exception as error:
            status = _unavailable_status(error)
            if status is None:
                raise
            failures.append(f"{model_name} ({status})")
            next_model = chain[index + 1] if index + 1 < len(chain) else None
            yield RunEvent("fallback", model_name, status_code=status, next_model=next_model)
            continue

        yield RunEvent("done", model_name, answer=answer)
        return

    raise AllModelsUnavailableError(
        "All models are unavailable: " + ", ".join(failures) + ". Try again in a minute."
    )
