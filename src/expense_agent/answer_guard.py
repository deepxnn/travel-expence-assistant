"""Middleware that rejects a final ExpenseAnswer until the required tools have run.

Models (especially smaller fallback models) sometimes skip a tool and do the maths
themselves. When the model calls ExpenseAnswer, this guard checks the run's history; if
something is missing it returns the call to the model with a message naming what to do,
instead of accepting the answer. After MAX_SEND_BACKS rejections the answer is accepted,
so a stubborn model cannot loop forever.
"""

import json
import re
from collections.abc import Awaitable, Callable, Sequence

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain.messages import AnyMessage, HumanMessage, ToolMessage

from expense_agent.schemas import ExpenseAnswer

MAX_SEND_BACKS = 2
ALWAYS_REQUIRED = ("get_trip_limits", "sum_claim_total", "find_approval_tier")
REJECTION_PREFIX = "Answer rejected."

# Heuristic for "the user gave a hotel rate": the question mentions a hotel/room/night
# and contains a rupee amount.
_HOTEL_WORDS = re.compile(r"\b(hotel|room|accommodation|per night|a night|/night)\b", re.I)
_RUPEE_AMOUNT = re.compile(r"(₹|\brs\.?|\binr\b)\s*\d|\d[\d,]*\s*(rupees|inr)\b", re.I)


def _tool_results(messages: Sequence[AnyMessage]) -> dict[str, list[dict]]:
    """Successful tool results by tool name; results with an "error" key are left out."""
    results: dict[str, list[dict]] = {}
    for msg in messages:
        if not isinstance(msg, ToolMessage) or msg.status == "error":
            continue
        try:
            content = json.loads(msg.text)
        except (json.JSONDecodeError, TypeError):
            content = {}
        if isinstance(content, dict) and "error" in content:
            continue
        results.setdefault(msg.name, []).append(content if isinstance(content, dict) else {})
    return results


def _user_gave_hotel_rate(messages: Sequence[AnyMessage]) -> bool:
    question = next((m.text for m in messages if isinstance(m, HumanMessage)), "")
    return bool(_HOTEL_WORDS.search(question) and _RUPEE_AMOUNT.search(question))


def _band_assumed(answer: ExpenseAnswer) -> bool:
    return any(
        fact.given_or_assumed == "assumed"
        and "band" in fact.fact.lower()
        and "other" not in fact.fact.lower()
        for fact in answer.trip_facts
    )


def _has_other_bands_fact(answer: ExpenseAnswer) -> bool:
    return any("other band" in fact.fact.lower() for fact in answer.trip_facts)


def missing_requirements(messages: Sequence[AnyMessage], answer: ExpenseAnswer) -> list[str]:
    """Return what must be done before `answer` can be accepted (empty if nothing)."""
    results = _tool_results(messages)
    problems = [f"call {name}" for name in ALWAYS_REQUIRED if name not in results]

    limits = results.get("get_trip_limits", [])
    hotel_limit = limits[-1].get("hotel_limit_per_night") if limits else None
    if (
        _user_gave_hotel_rate(messages)
        and isinstance(hotel_limit, (int, float))
        and "calculate_hotel_claim" not in results
    ):
        problems.append("call calculate_hotel_claim with the hotel rate the user gave")

    if _band_assumed(answer) and not _has_other_bands_fact(answer):
        problems.append(
            'add a trip_facts entry "Other bands" (from policy) with the other_bands_line '
            "from get_trip_limits"
        )
    return problems


def _send_backs_so_far(messages: Sequence[AnyMessage]) -> int:
    return sum(
        1
        for m in messages
        if isinstance(m, ToolMessage)
        and m.name == ExpenseAnswer.__name__
        and m.text.startswith(REJECTION_PREFIX)
    )


class AnswerGuardMiddleware(AgentMiddleware):
    """Send the final ExpenseAnswer back to the model while required work is missing."""

    def __init__(self, max_send_backs: int = MAX_SEND_BACKS) -> None:
        super().__init__()
        self.max_send_backs = max_send_backs

    def _review(self, request: ModelRequest, response: ModelResponse) -> ModelResponse:
        answer = response.structured_response
        if not isinstance(answer, ExpenseAnswer):
            return response
        if _send_backs_so_far(request.messages) >= self.max_send_backs:
            return response
        problems = missing_requirements(request.messages, answer)
        if not problems:
            return response

        ai_message = response.result[0]
        call = next(c for c in ai_message.tool_calls if c["name"] == ExpenseAnswer.__name__)
        rejection = ToolMessage(
            content=(
                f"{REJECTION_PREFIX} Before calling {ExpenseAnswer.__name__} again: "
                + "; ".join(problems)
                + ". Use the tool results in the answer; do not calculate amounts yourself."
            ),
            tool_call_id=call["id"],
            name=ExpenseAnswer.__name__,
        )
        # structured_response=None keeps the run going: the graph sends it back to the model.
        return ModelResponse(result=[ai_message, rejection], structured_response=None)

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        return self._review(request, handler(request))

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        return self._review(request, await handler(request))
