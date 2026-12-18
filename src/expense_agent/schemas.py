"""Structured final answer returned by the expense agent.

Field descriptions are sent to the model as part of the ExpenseAnswer tool schema.
Amounts are strings so they can hold formatted rupees, "not given" or "up to ₹X/day".
"""

import re
from typing import Literal

from pydantic import BaseModel, Field

# Models often prefix list items with "1.", "2)", "-" or "*"; to_markdown adds its own.
_LIST_MARKER = re.compile(r"^\s*(?:\d+[.)]|[-*•])\s+")


def _strip_marker(text: str) -> str:
    return _LIST_MARKER.sub("", text, count=1).strip()


class TripFact(BaseModel):
    fact: str = Field(description='e.g. "Destination", "Destination tier", "Hotel nights", "Band".')
    value: str = Field(description='e.g. "Chennai", "Tier 1 (POL-TRV-001 §3)", "2", "L2".')
    given_or_assumed: Literal["given", "assumed", "from policy", "not given"] = Field(
        description='"given": stated in the user\'s message. "from policy": set by a '
        'policy document (tier, limits). "assumed": inferred (e.g. nights from days, band). '
        '"not given": the user did not state it and no policy sets it (e.g. distance).'
    )


def _fact_value(fact: TripFact) -> str:
    """The value with its label, e.g. "Chennai (given)"; a value equal to its label shows once."""
    if fact.value.strip().casefold() == fact.given_or_assumed:
        return fact.given_or_assumed
    return f"{fact.value} ({fact.given_or_assumed})"


class EligibleAmount(BaseModel):
    item: str = Field(description='Expense, e.g. "Hotel (2 nights)" or "Food (3 days)".')
    spent: str = Field(description='Amount spent, e.g. "₹11,000", or "not given".')
    limit: str = Field(description='Policy limit, e.g. "₹4,500/night" or "₹1,000/day".')
    eligible: str = Field(
        description='Eligible amount from a calculator tool, or "up to ₹X/day against bills" '
        "when the user gave no spending."
    )
    employee_pays: str = Field(description='Amount the employee bears, e.g. "₹2,000", or "-".')
    source: str = Field(description='Document ID and section, e.g. "POL-EXP-002 §2".')


class ExpenseAnswer(BaseModel):
    """Final answer to the employee. Call this once, after all research and calculations."""

    verdict: str = Field(
        description="One or two sentences: can the employee claim everything, and if not, what not."
    )
    # The three lists default to empty: answers to non-trip questions often have nothing
    # to put in them, and a model that omits a required list fails validation and retries.
    trip_facts: list[TripFact] = Field(
        default_factory=list,
        description="Origin, destination, destination tier, trip days, hotel nights, band, "
        "and the hotel and food limits used. Empty if the question is not about a trip.",
    )
    eligible_amounts: list[EligibleAmount] = Field(
        default_factory=list,
        description="One row per expense. Use only numbers returned by the calculator tools. "
        "Empty if nothing was calculated.",
    )
    not_eligible_or_exceptions: list[str] = Field(
        default_factory=list,
        description="What cannot be claimed, and exceptions the employee can request, with limits.",
    )
    approval: str = Field(
        description="Estimated total claim (from sum_claim_total), the claim approval tier and "
        "its approvers (from find_approval_tier), and the extra approvals and forms needed "
        "for exceptions."
    )
    next_steps: list[str] = Field(
        description="What the employee should do now, in order, including deadlines."
    )
    sources: list[str] = Field(
        description='Each document used, as Document ID and sections only, e.g. "POL-EXP-002 §2, §5".'
    )

    def to_markdown(self, include_sources: bool = True) -> str:
        """Render the answer as markdown sections.

        Args:
            include_sources: False leaves out the Sources section, for a caller (the web
                UI) that renders the sources itself.
        """

        def bullets(items: list[str]) -> list[str]:
            return [f"- {_strip_marker(item)}" for item in items] or ["- None"]

        lines = ["## Verdict", self.verdict, "", "## Trip facts and assumptions"]
        lines += [f"- **{f.fact}:** {_fact_value(f)}" for f in self.trip_facts]

        lines += [
            "",
            "## Eligible amounts",
            "| Item | Spent | Limit | Eligible | Employee pays | Source |",
            "|---|---|---|---|---|---|",
        ]
        lines += [
            f"| {a.item} | {a.spent} | {a.limit} | {a.eligible} | {a.employee_pays} | {a.source} |"
            for a in self.eligible_amounts
        ]

        lines += ["", "## Not eligible / exceptions", *bullets(self.not_eligible_or_exceptions)]
        lines += ["", "## Approval process", self.approval]
        lines += ["", "## Next steps"]
        lines += [f"{n}. {_strip_marker(step)}" for n, step in enumerate(self.next_steps, start=1)]
        if include_sources:
            lines += ["", "## Sources", *bullets(self.sources)]
        return "\n".join(lines)
