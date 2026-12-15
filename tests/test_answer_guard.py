"""Tests for the answer guard middleware (no model calls)."""

import json
from types import SimpleNamespace

from langchain.agents.middleware import ModelResponse
from langchain.messages import AIMessage, HumanMessage, ToolMessage

from expense_agent.answer_guard import (
    REJECTION_PREFIX,
    AnswerGuardMiddleware,
    missing_requirements,
)
from expense_agent.schemas import ExpenseAnswer, TripFact

QUESTION = HumanMessage(
    "I am travelling from Coimbatore to Chennai for three days. My hotel costs ₹5,500 per "
    "night. Can I claim all my expenses?"
)


def tool_exchange(name: str, result: dict, call_id: str) -> list:
    return [
        AIMessage(content="", tool_calls=[{"name": name, "args": {}, "id": call_id}]),
        ToolMessage(content=json.dumps(result), tool_call_id=call_id, name=name),
    ]


def history(*tool_names: str, hotel_limit=4500) -> list:
    results = {
        "get_trip_limits": {"tier": "Tier 1", "hotel_limit_per_night": hotel_limit},
        "calculate_hotel_claim": {"eligible_without_exception": 9000},
        "sum_claim_total": {"total": 9000},
        "find_approval_tier": {"approvers": ["Reporting Manager"]},
    }
    messages = [QUESTION]
    for index, name in enumerate(tool_names):
        messages += tool_exchange(name, results[name], f"call-{index}")
    return messages


ALL_TOOLS = ("get_trip_limits", "calculate_hotel_claim", "sum_claim_total", "find_approval_tier")


def answer(band_assumed: bool = False, other_bands: bool = False) -> ExpenseAnswer:
    facts = [TripFact(fact="Band", value="L2", given_or_assumed="assumed" if band_assumed else "given")]
    if other_bands:
        facts.append(TripFact(fact="Other bands", value="L1: ₹3,500/night", given_or_assumed="from policy"))
    return ExpenseAnswer(
        verdict="Partly.",
        trip_facts=facts,
        eligible_amounts=[],
        not_eligible_or_exceptions=[],
        approval="Reporting Manager.",
        next_steps=[],
        sources=[],
    )


def run_guard(messages: list, final_answer: ExpenseAnswer) -> ModelResponse:
    """Run the middleware on a model response that calls ExpenseAnswer."""
    ai = AIMessage(content="", tool_calls=[{"name": "ExpenseAnswer", "args": {}, "id": "final"}])
    accepted = ModelResponse(
        result=[ai, ToolMessage(content="Returning structured response", tool_call_id="final",
                                name="ExpenseAnswer")],
        structured_response=final_answer,
    )
    request = SimpleNamespace(messages=messages)
    return AnswerGuardMiddleware().wrap_model_call(request, lambda _: accepted)


# --- missing_requirements ---------------------------------------------------
def test_all_required_tools_present_nothing_missing():
    assert missing_requirements(history(*ALL_TOOLS), answer()) == []


def test_missing_tool_is_named():
    problems = missing_requirements(
        history("get_trip_limits", "calculate_hotel_claim", "sum_claim_total"), answer()
    )
    assert problems == ["call find_approval_tier"]


def test_hotel_claim_required_when_rate_given_and_limit_numeric():
    problems = missing_requirements(
        history("get_trip_limits", "sum_claim_total", "find_approval_tier"), answer()
    )
    assert any("calculate_hotel_claim" in p for p in problems)


def test_hotel_claim_not_required_when_limit_is_actuals():
    messages = history("get_trip_limits", "sum_claim_total", "find_approval_tier",
                       hotel_limit="Actuals")
    assert missing_requirements(messages, answer()) == []


def test_errored_tool_result_does_not_count():
    messages = history("get_trip_limits", "calculate_hotel_claim", "sum_claim_total")
    messages += tool_exchange("find_approval_tier", {"error": "Gap between tiers"}, "bad")
    assert missing_requirements(messages, answer()) == ["call find_approval_tier"]


def test_other_bands_fact_required_when_band_assumed():
    problems = missing_requirements(history(*ALL_TOOLS), answer(band_assumed=True))
    assert any("Other bands" in p for p in problems)
    assert missing_requirements(
        history(*ALL_TOOLS), answer(band_assumed=True, other_bands=True)
    ) == []


# --- middleware -------------------------------------------------------------
def test_middleware_sends_back_when_a_tool_is_missing():
    response = run_guard(history("get_trip_limits", "calculate_hotel_claim"), answer())
    assert response.structured_response is None
    rejection = response.result[-1]
    assert rejection.text.startswith(REJECTION_PREFIX)
    assert "sum_claim_total" in rejection.text
    assert "find_approval_tier" in rejection.text
    assert rejection.tool_call_id == "final"


def test_middleware_accepts_when_all_requirements_met():
    final_answer = answer()
    response = run_guard(history(*ALL_TOOLS), final_answer)
    assert response.structured_response is final_answer


def test_middleware_accepts_after_two_send_backs():
    messages = history("get_trip_limits")
    for n in range(2):
        messages += [
            AIMessage(content="", tool_calls=[{"name": "ExpenseAnswer", "args": {}, "id": f"r{n}"}]),
            ToolMessage(content=f"{REJECTION_PREFIX} call sum_claim_total", tool_call_id=f"r{n}",
                        name="ExpenseAnswer"),
        ]
    final_answer = answer()
    response = run_guard(messages, final_answer)
    assert response.structured_response is final_answer
