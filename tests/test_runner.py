"""Tests for the per-run model-call limit in the runner (a fake agent; no model calls)."""

import itertools

import pytest

from expense_agent import runner
from expense_agent.runner import MAX_MODEL_CALLS_PER_RUN, ModelCallLimitError, stream_with_fallback
from expense_agent.schemas import ExpenseAnswer, TripFact

ANSWER = ExpenseAnswer(verdict="Yes.", approval="Reporting Manager.", next_steps=[], sources=[])


class FakeAgent:
    """Streams the given (namespace, chunk) updates, like a compiled agent graph."""

    def __init__(self, updates):
        self.updates = updates

    def stream(self, graph_input, config, stream_mode, subgraphs):
        yield from self.updates


def model_step(namespace=(), answer=None):
    return namespace, {"model": {"messages": [], "structured_response": answer}}


def tools_step(namespace=()):
    return namespace, {"tools": {"messages": []}}


def looping_updates(namespace=()):
    """A model that calls a tool forever."""
    for _ in itertools.count():
        yield model_step(namespace)
        yield tools_step(namespace)


@pytest.fixture
def use_agent(monkeypatch):
    def install(updates):
        monkeypatch.setattr(runner, "model_chain", lambda: ["fake-model", "fake-fallback"])
        monkeypatch.setattr(runner, "build_agent", lambda *args, **kwargs: FakeAgent(updates))

    return install


def model_updates(events) -> int:
    return sum(1 for e in events if e.kind == "update" and "model" in e.update)


def test_looping_run_is_stopped_at_the_limit(use_agent):
    use_agent(looping_updates())
    events = []
    with pytest.raises(ModelCallLimitError) as caught:
        for event in stream_with_fallback("question"):
            events.append(event)
    assert caught.value.calls == MAX_MODEL_CALLS_PER_RUN
    assert caught.value.model == "fake-model"
    assert model_updates(events) == MAX_MODEL_CALLS_PER_RUN
    # A loop is not an outage: no fallback to the next model.
    assert not any(e.kind == "fallback" for e in events)


def test_subagent_calls_count_toward_the_limit(use_agent):
    use_agent(looping_updates(namespace=("tools:task-1",)))
    with pytest.raises(ModelCallLimitError):
        list(stream_with_fallback("question"))


def test_answer_on_the_last_allowed_call_is_accepted(use_agent):
    updates = []
    for _ in range(MAX_MODEL_CALLS_PER_RUN - 1):
        updates += [model_step(), tools_step()]
    updates.append(model_step(answer=ANSWER))
    use_agent(updates)

    events = list(stream_with_fallback("question"))
    assert events[-1].kind == "done"
    assert events[-1].answer is ANSWER


def test_answer_without_trip_lists_is_valid():
    assert ANSWER.trip_facts == []
    assert ANSWER.eligible_amounts == []
    assert ANSWER.not_eligible_or_exceptions == []


def test_unknown_trip_fact_is_labelled_not_given():
    fact = TripFact(fact="Distance", value="unknown", given_or_assumed="not given")
    answer = ANSWER.model_copy(update={"trip_facts": [fact]})
    assert "- **Distance:** unknown (not given)" in answer.to_markdown()


def test_sources_section_can_be_left_out():
    answer = ANSWER.model_copy(update={"sources": ["POL-TRV-001 §3"]})
    assert "## Sources\n- POL-TRV-001 §3" in answer.to_markdown()
    without = answer.to_markdown(include_sources=False)
    assert "## Sources" not in without
    assert without.startswith("## Verdict")


def test_not_given_value_with_not_given_label_is_shown_once():
    facts = [
        TripFact(fact="Distance", value="Not given", given_or_assumed="not given"),
        TripFact(fact="Destination", value="Chennai", given_or_assumed="given"),
    ]
    markdown = ANSWER.model_copy(update={"trip_facts": facts}).to_markdown()
    assert "- **Distance:** not given\n" in markdown
    assert "- **Destination:** Chennai (given)" in markdown
