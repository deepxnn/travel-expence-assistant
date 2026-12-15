"""Tests for the answer guard middleware (no model calls)."""

import json
from types import SimpleNamespace

import pytest
from langchain.agents.middleware import ModelResponse
from langchain.messages import AIMessage, HumanMessage, ToolMessage

from expense_agent.answer_guard import (
    REJECTION_PREFIX,
    AnswerGuardMiddleware,
    missing_requirements,
    question_kind,
)
from expense_agent.schemas import EligibleAmount, ExpenseAnswer, TripFact

QUESTION = HumanMessage(
    "I am travelling from Coimbatore to Chennai for three days. My hotel costs ₹5,500 per "
    "night. Can I claim all my expenses?"
)


def tool_exchange(name: str, result: dict, call_id: str) -> list:
    return [
        AIMessage(content="", tool_calls=[{"name": name, "args": {}, "id": call_id}]),
        ToolMessage(content=json.dumps(result), tool_call_id=call_id, name=name),
    ]


def history(*tool_names: str, hotel_limit=4500, question: HumanMessage = QUESTION) -> list:
    results = {
        "get_trip_limits": {"tier": "Tier 1", "hotel_limit_per_night": hotel_limit},
        "calculate_hotel_claim": {"eligible_without_exception": 9000},
        "sum_claim_total": {"total": 9000},
        "find_approval_tier": {"approvers": ["Reporting Manager"]},
    }
    messages = [question]
    for index, name in enumerate(tool_names):
        messages += tool_exchange(name, results[name], f"call-{index}")
    return messages


ALL_TOOLS = ("get_trip_limits", "calculate_hotel_claim", "sum_claim_total", "find_approval_tier")
NIGHTS_FACT = TripFact(fact="Hotel nights", value="2", given_or_assumed="assumed")


def row(item: str) -> EligibleAmount:
    return EligibleAmount(
        item=item, spent="not given", limit="see rule", eligible="see rule",
        employee_pays="-", source="POL-TRV-001",
    )


def answer(
    band_assumed: bool = False,
    other_bands: bool = False,
    fare_row: bool = True,
    conveyance_row: bool = True,
    nights_fact: TripFact | None = NIGHTS_FACT,
    travel_request_step: bool = True,
) -> ExpenseAnswer:
    """A complete answer for QUESTION; each argument removes or changes one part."""
    facts = [TripFact(fact="Band", value="L2", given_or_assumed="assumed" if band_assumed else "given")]
    if nights_fact:
        facts.append(nights_fact)
    if other_bands:
        facts.append(TripFact(fact="Other bands", value="L1: ₹3,500/night", given_or_assumed="from policy"))
    rows = [row("Hotel (2 nights)")]
    if fare_row:
        rows.append(row("Travel fare (train, Coimbatore–Chennai)"))
    if conveyance_row:
        rows.append(row("Local conveyance"))
    steps = ["Submit the claim within 30 days."]
    if travel_request_step:
        steps.insert(0, "Raise a Travel Request and get it approved before travelling.")
    return ExpenseAnswer(
        verdict="Partly.",
        trip_facts=facts,
        eligible_amounts=rows,
        not_eligible_or_exceptions=[],
        approval="Reporting Manager.",
        next_steps=steps,
        sources=[],
    )


def bare_answer(band_assumed: bool = False) -> ExpenseAnswer:
    """An answer with no trip parts: no fare, conveyance or hotel rows, no Travel Request."""
    facts = []
    if band_assumed:
        facts.append(TripFact(fact="Band", value="L2", given_or_assumed="assumed"))
    return ExpenseAnswer(
        verdict="Yes.",
        trip_facts=facts,
        eligible_amounts=[],
        not_eligible_or_exceptions=[],
        approval="Department Head.",
        next_steps=["Submit the claim in the expense portal."],
        sources=["POL-REI-003 §2"],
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


BAND_GIVEN_QUESTION = HumanMessage(
    "I'm L2, travelling from Chennai to Hyderabad for 4 days. My hotel is ₹4,000 per "
    "night and I spent ₹1,200 on food each day. What can I claim?"
)


def test_other_bands_fact_rejected_when_user_gave_band():
    messages = history(*ALL_TOOLS, question=BAND_GIVEN_QUESTION)
    problems = missing_requirements(messages, answer(other_bands=True))
    assert len(problems) == 1
    assert "remove every mention of other bands" in problems[0]


def test_other_bands_line_elsewhere_rejected_when_user_gave_band():
    final_answer = answer()
    final_answer.not_eligible_or_exceptions.append(
        "L1: ₹3,500/night; L3: ₹6,000/night. Tell me your band for an exact calculation."
    )
    messages = history(*ALL_TOOLS, question=BAND_GIVEN_QUESTION)
    assert any("other bands" in p for p in missing_requirements(messages, final_answer))


def test_other_bands_not_required_when_given_band_is_labelled_assumed():
    messages = history(*ALL_TOOLS, question=BAND_GIVEN_QUESTION)
    assert missing_requirements(messages, answer(band_assumed=True)) == []


def test_other_bands_rejected_in_other_question_when_user_gave_band():
    question = HumanMessage("I'm L3. I shared a hotel room with an L1 colleague. How do we claim it?")
    final_answer = bare_answer()
    final_answer.trip_facts.append(
        TripFact(fact="Other bands", value="L1: ₹3,500/night", given_or_assumed="from policy")
    )
    problems = missing_requirements([question], final_answer)
    assert len(problems) == 1
    assert "other bands" in problems[0]


def test_travel_fare_row_required():
    problems = missing_requirements(history(*ALL_TOOLS), answer(fare_row=False))
    assert len(problems) == 1
    assert "Travel fare" in problems[0]


def test_local_conveyance_row_does_not_count_as_travel_fare():
    final_answer = answer(fare_row=False)
    final_answer.eligible_amounts.append(row("Local travel at destination"))
    problems = missing_requirements(history(*ALL_TOOLS), final_answer)
    assert any("Travel fare" in p for p in problems)


def test_local_conveyance_row_required():
    problems = missing_requirements(history(*ALL_TOOLS), answer(conveyance_row=False))
    assert len(problems) == 1
    assert "Local conveyance" in problems[0]


def test_hotel_nights_fact_required_when_user_gave_days_only():
    problems = missing_requirements(history(*ALL_TOOLS), answer(nights_fact=None))
    assert len(problems) == 1
    assert "Hotel nights" in problems[0]


def test_hotel_nights_fact_must_be_assumed():
    given = TripFact(fact="Hotel nights", value="2", given_or_assumed="given")
    problems = missing_requirements(history(*ALL_TOOLS), answer(nights_fact=given))
    assert any("Hotel nights" in p for p in problems)


def test_hotel_nights_fact_must_be_separate_from_days():
    merged = TripFact(fact="Trip days and hotel nights", value="3 days, 2 nights",
                      given_or_assumed="assumed")
    problems = missing_requirements(history(*ALL_TOOLS), answer(nights_fact=merged))
    assert any("Hotel nights" in p for p in problems)


def test_hotel_nights_fact_not_required_when_user_gave_nights():
    question = HumanMessage(
        "I am staying in Chennai for two nights. My hotel costs ₹5,500 per night. "
        "What can I claim?"
    )
    messages = history(*ALL_TOOLS, question=question)
    assert missing_requirements(messages, answer(nights_fact=None)) == []


def test_travel_request_step_required():
    problems = missing_requirements(history(*ALL_TOOLS), answer(travel_request_step=False))
    assert len(problems) == 1
    assert "Travel Request" in problems[0]


# --- question kinds ---------------------------------------------------------
@pytest.mark.parametrize(
    ("question", "kind"),
    [
        (QUESTION.text, "trip"),
        ("I'm L2 and going to Ooty for 2 days. What are my limits?", "trip"),
        ("I'm L3, 3 days in Mumbai, hotel ₹7,000 per night. What can I claim?", "trip"),
        ("I'm L1, 2 nights in Chennai at ₹5,500 per night. What can I claim?", "trip"),
        ("Can I claim a 2-day trip to Kochi?", "trip"),
        ("What are the hotel and food limits for an L1 employee in Jaipur?", "limits"),
        ("What are the hotel limits for Tier 2 cities?", "other"),
        ("My total claim is ₹60,000. Who approves it?", "other"),
        ("I returned 20 days ago and haven't submitted my claim yet. Can I still claim?", "other"),
        ("Must I submit my claim within 15 days?", "other"),
        ("I lost 3 food bills of ₹300 each on my Pune trip. Can I claim them?", "other"),
        ("I shared a hotel room with a colleague. How do we claim it?", "other"),
    ],
)
def test_question_kind(question, kind):
    assert question_kind(question) == kind


def test_other_question_needs_no_trip_tools_or_rows():
    question = HumanMessage("I returned 20 days ago and haven't submitted my claim yet. Can I still claim?")
    assert missing_requirements([question], bare_answer()) == []


def test_other_question_ignores_assumed_band():
    question = HumanMessage("I shared a hotel room with a colleague. How do we claim it?")
    assert missing_requirements([question], bare_answer(band_assumed=True)) == []


def test_approval_question_with_amount_needs_only_find_approval_tier():
    question = HumanMessage("My total claim is ₹60,000. Who approves it?")
    assert missing_requirements([question], bare_answer()) == [
        "call find_approval_tier with the claim total the user gave"
    ]
    messages = history("find_approval_tier", question=question)
    assert missing_requirements(messages, bare_answer()) == []


def test_limits_question_needs_only_get_trip_limits():
    question = HumanMessage("What are the hotel and food limits for an L1 employee in Jaipur?")
    problems = missing_requirements([question], bare_answer())
    assert len(problems) == 1
    assert "get_trip_limits" in problems[0]
    messages = history("get_trip_limits", question=question)
    assert missing_requirements(messages, bare_answer()) == []


def test_limits_question_needs_other_bands_when_band_assumed():
    question = HumanMessage("What are the hotel and food limits in Jaipur?")
    messages = history("get_trip_limits", question=question)
    problems = missing_requirements(messages, bare_answer(band_assumed=True))
    assert len(problems) == 1
    assert "Other bands" in problems[0]


def test_trip_question_still_needs_trip_rows():
    problems = missing_requirements(history(*ALL_TOOLS), bare_answer())
    for missing in ("Travel fare", "Local conveyance", "Hotel nights", "Travel Request"):
        assert any(missing in p for p in problems)


def test_middleware_accepts_other_question_without_trip_parts():
    question = HumanMessage("My business trip was cancelled. Can I claim the cancellation charges?")
    final_answer = bare_answer()
    response = run_guard([question], final_answer)
    assert response.structured_response is final_answer


# --- middleware -------------------------------------------------------------
def test_middleware_sends_back_when_a_tool_is_missing():
    response = run_guard(history("get_trip_limits", "calculate_hotel_claim"), answer())
    assert response.structured_response is None
    rejection = response.result[-1]
    assert rejection.text.startswith(REJECTION_PREFIX)
    assert "sum_claim_total" in rejection.text
    assert "find_approval_tier" in rejection.text
    assert rejection.tool_call_id == "final"


def test_middleware_sends_back_when_answer_parts_are_missing():
    incomplete = answer(fare_row=False, conveyance_row=False, nights_fact=None,
                        travel_request_step=False)
    response = run_guard(history(*ALL_TOOLS), incomplete)
    assert response.structured_response is None
    rejection = response.result[-1].text
    assert rejection.startswith(REJECTION_PREFIX)
    for missing in ("Travel fare", "Local conveyance", "Hotel nights", "Travel Request"):
        assert missing in rejection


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
