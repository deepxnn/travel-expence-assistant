"""Tests for the policy-researcher subagent configuration. No model is called."""

from deepagents.backends import FilesystemBackend
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel

from expense_agent.agent import create_expense_agent
from expense_agent.paths import KNOWLEDGE_BASE_DIR
from expense_agent.subagents import (
    GOOGLE_GENAI_PROVIDER,
    POLICY_RESEARCHER_NAME,
    build_policy_researcher,
)
from expense_agent.tools import (
    calculate_food_claim,
    calculate_hotel_claim,
    check_missing_bills,
    find_approval_tier,
    sum_claim_total,
)

CALCULATOR_TOOLS = {
    t.name
    for t in (
        calculate_hotel_claim,
        calculate_food_claim,
        check_missing_bills,
        sum_claim_total,
        find_approval_tier,
    )
}


class FakeGeminiModel(GenericFakeChatModel):
    """A fake chat model that reports the google_genai provider, like the real Gemini one.

    deepagents picks the harness profile from that provider, so this exercises the same
    profile (and the same general-purpose setting) as a real run.
    """

    def _get_ls_params(self, stop=None, **kwargs):
        params = super()._get_ls_params(stop=stop, **kwargs)
        params["ls_provider"] = GOOGLE_GENAI_PROVIDER
        return params


def fake_model() -> FakeGeminiModel:
    return FakeGeminiModel(messages=iter([]))


def researcher_spec() -> dict:
    backend = FilesystemBackend(root_dir=str(KNOWLEDGE_BASE_DIR), virtual_mode=True)
    return build_policy_researcher(fake_model(), backend)


def researcher_tool_names(spec: dict) -> set[str]:
    """Names of the spec's own tools plus those its middleware adds."""
    names = {t.name for t in spec["tools"]}
    for middleware in spec["middleware"]:
        names |= {t.name for t in getattr(middleware, "tools", [])}
    return names


def test_researcher_name():
    assert researcher_spec()["name"] == "policy-researcher"


def test_researcher_has_only_read_tools():
    spec = researcher_spec()
    assert spec["tools"] == []
    assert researcher_tool_names(spec) == {"ls", "read_file", "grep"}


def test_researcher_has_no_calculator_tools():
    assert researcher_tool_names(researcher_spec()).isdisjoint(CALCULATOR_TOOLS)


def test_task_tool_offers_only_policy_researcher():
    agent = create_expense_agent(fake_model())
    task_description = agent.nodes["tools"].bound.tools_by_name["task"].description

    # The task tool lists each available subagent as "- <name>: <description>".
    assert f"- {POLICY_RESEARCHER_NAME}:" in task_description
    assert "- general-purpose:" not in task_description
