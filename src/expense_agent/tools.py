"""Calculator tools for the expense agent.

The tools hold no policy numbers: knowledge_base/ is the single source of truth, so the
agent reads the limits there and passes them in as arguments.

Each tool returns a dict with the figures and a plain-English "explanation". Invalid
input returns {"error": ...} instead of raising, so the agent can correct its call.
"""

import math
from typing import NotRequired, TypedDict

from langchain.tools import tool


class ClaimItem(TypedDict):
    label: str
    amount: float


class ApprovalTier(TypedDict):
    min_amount: float
    max_amount: NotRequired[float | None]
    approvers: list[str]


def _money(amount: float) -> str:
    """Format a number as rupees, e.g. 11000 -> '₹11,000'."""
    return f"₹{amount:,.2f}".replace(".00", "")


@tool
def calculate_hotel_claim(
    nightly_rate: float,
    nights: int,
    nightly_limit: float,
    max_excess_percent: float,
) -> dict:
    """Calculate the claimable hotel amount, with and without an approved exception.

    Take nightly_limit and max_excess_percent from the policy documents.

    Args:
        nightly_rate: Actual hotel cost per night, in rupees.
        nights: Number of nights stayed (greater than 0).
        nightly_limit: The employee's policy limit per night, in rupees.
        max_excess_percent: Maximum excess over the limit an approved exception can
            cover, in percent (e.g. 25 for 25%).
    """
    if nights <= 0:
        return {"error": "nights must be more than 0."}
    if nightly_rate < 0 or nightly_limit < 0 or max_excess_percent < 0:
        return {"error": "Amounts and percentages cannot be negative."}
    if nightly_limit == 0:
        return {"error": "nightly_limit must be more than 0."}

    total_spent = nightly_rate * nights
    eligible_without = min(nightly_rate, nightly_limit) * nights
    employee_pays_without = total_spent - eligible_without

    excess_per_night = max(nightly_rate - nightly_limit, 0)
    excess_percent = round(excess_per_night / nightly_limit * 100, 2)
    exception_needed = excess_per_night > 0
    excess_within_cap = excess_percent <= max_excess_percent

    # Policy: an exception covers at most limit + max_excess_percent; anything above that
    # cap is the employee's cost even when the exception is approved.
    approvable_cap = nightly_limit * (1 + max_excess_percent / 100)
    eligible_with = min(nightly_rate, approvable_cap) * nights
    employee_pays_with = total_spent - eligible_with

    if not exception_needed:
        explanation = (
            f"The rate of {_money(nightly_rate)}/night is within the limit of "
            f"{_money(nightly_limit)}, so the full {_money(total_spent)} is claimable."
        )
    elif excess_within_cap:
        explanation = (
            f"The rate is {_money(excess_per_night)}/night ({excess_percent}%) above the limit. "
            f"Without an exception you can claim {_money(eligible_without)} and pay "
            f"{_money(employee_pays_without)} yourself. The excess is within the "
            f"{max_excess_percent}% cap, so with an approved exception the full "
            f"{_money(eligible_with)} is claimable."
        )
    else:
        explanation = (
            f"The rate is {_money(excess_per_night)}/night ({excess_percent}%) above the limit, "
            f"which is more than the {max_excess_percent}% cap. Without an exception you can "
            f"claim {_money(eligible_without)}. Even with an approved exception the company "
            f"pays at most {_money(approvable_cap)}/night ({_money(eligible_with)} in total), "
            f"and you pay {_money(employee_pays_with)}."
        )

    return {
        "total_spent": total_spent,
        "eligible_without_exception": eligible_without,
        "employee_pays_without_exception": employee_pays_without,
        "excess_per_night": excess_per_night,
        "excess_percent": excess_percent,
        "exception_needed": exception_needed,
        "excess_within_cap": excess_within_cap,
        "eligible_with_exception": eligible_with,
        "employee_pays_with_exception": employee_pays_with,
        "explanation": explanation,
    }


@tool
def calculate_food_claim(daily_spends: list[float], daily_limit: float) -> dict:
    """Calculate the claimable food amount, capping each day at daily_limit.

    Unused allowance does not carry over between days. Take daily_limit from the
    policy documents.

    Args:
        daily_spends: Food spend for each day of the trip, in rupees, one value per day.
        daily_limit: The employee's policy food limit per day, in rupees.
    """
    if not daily_spends:
        return {"error": "daily_spends must list at least one day."}
    if daily_limit < 0 or any(spend < 0 for spend in daily_spends):
        return {"error": "Amounts cannot be negative."}

    per_day = []
    for day, spent in enumerate(daily_spends, start=1):
        per_day.append({"day": day, "spent": spent, "eligible": min(spent, daily_limit)})

    total_spent = sum(d["spent"] for d in per_day)
    total_eligible = sum(d["eligible"] for d in per_day)
    total_not_eligible = total_spent - total_eligible

    over_days = [str(d["day"]) for d in per_day if d["spent"] > daily_limit]
    explanation = (
        f"Each day is capped at {_money(daily_limit)}. You spent {_money(total_spent)} "
        f"and can claim {_money(total_eligible)}."
    )
    if over_days:
        explanation += (
            f" Day(s) {', '.join(over_days)} went over the limit, so "
            f"{_money(total_not_eligible)} is not claimable (no carry-over between days)."
        )

    return {
        "per_day": per_day,
        "total_spent": total_spent,
        "total_eligible": total_eligible,
        "total_not_eligible": total_not_eligible,
        "explanation": explanation,
    }


@tool
def check_missing_bills(
    missing_bill_amounts: list[float],
    per_bill_limit: float,
    max_bills: int,
    max_total: float,
) -> dict:
    """Check which lost bills can be claimed with a self-declaration form.

    Bills are checked in the order given. Claimed amounts remain subject to the normal
    daily limits. Take all three limits from the policy documents.

    Args:
        missing_bill_amounts: Amount of each lost bill on the trip, in rupees.
        per_bill_limit: Maximum amount for a single missing bill, in rupees.
        max_bills: Maximum number of missing bills per trip.
        max_total: Maximum total of missing bills per trip, in rupees.
    """
    if per_bill_limit < 0 or max_total < 0 or max_bills < 0:
        return {"error": "Limits cannot be negative."}
    if any(amount < 0 for amount in missing_bill_amounts):
        return {"error": "Bill amounts cannot be negative."}

    qualifying_bills = []
    rejected_bills = []
    running_total = 0.0

    for number, amount in enumerate(missing_bill_amounts, start=1):
        if amount > per_bill_limit:
            reason = f"{_money(amount)} is above the single-bill limit of {_money(per_bill_limit)}."
        elif len(qualifying_bills) >= max_bills:
            reason = f"Only {max_bills} missing bill(s) are allowed per trip."
        elif running_total + amount > max_total:
            reason = (
                f"Adding it would take the missing-bill total above {_money(max_total)}."
            )
        else:
            qualifying_bills.append({"bill": number, "amount": amount})
            running_total += amount
            continue
        rejected_bills.append({"bill": number, "amount": amount, "reason": reason})

    # True only if every missing bill qualifies, not just some of them.
    allowed = not rejected_bills

    if allowed:
        explanation = (
            f"All {len(qualifying_bills)} missing bill(s) can be claimed with a "
            f"self-declaration, total {_money(running_total)}."
        )
    else:
        explanation = (
            f"{len(rejected_bills)} of {len(missing_bill_amounts)} missing bill(s) cannot be "
            f"claimed by declaration. Claimable by declaration: {_money(running_total)}."
        )

    return {
        "allowed": allowed,
        "qualifying_bills": qualifying_bills,
        "rejected_bills": rejected_bills,
        "total_claimable_via_declaration": running_total,
        "explanation": explanation,
    }


@tool
def sum_claim_total(items: list[ClaimItem]) -> dict:
    """Add up claim amounts into one total, e.g. to choose the approval tier.

    Pass the eligible amounts returned by the other calculator tools; do not add
    amounts yourself.

    Args:
        items: One entry per expense, each with a "label" (e.g. "Hotel") and an
            "amount" in rupees.
    """
    if not items:
        return {"error": "items must list at least one expense."}
    if any(item["amount"] < 0 for item in items):
        return {"error": "Amounts cannot be negative."}

    per_item = [{"label": item["label"], "amount": item["amount"]} for item in items]
    total = sum(item["amount"] for item in per_item)
    breakdown = " + ".join(f"{item['label']} {_money(item['amount'])}" for item in per_item)

    return {
        "per_item": per_item,
        "total": total,
        "explanation": f"{breakdown} = {_money(total)}.",
    }


_OPEN_TOP_HINT = "For the highest tier with no upper limit, leave out max_amount."
_CONTIGUOUS_HINT = (
    "Each tier's min_amount should be the previous tier's max_amount + 1 "
    "(e.g. 0-100, then 101-500)."
)


def _upper(tier: ApprovalTier) -> float | None:
    """The tier's max_amount, or None when it has no upper limit."""
    upper = tier.get("max_amount")
    # Models sometimes send "Infinity" for an open-ended tier; treat it like an omission.
    return None if upper is None or math.isinf(upper) else upper


def _tier_range(tier: ApprovalTier) -> str:
    upper = _upper(tier)
    if upper is None:
        return f"{_money(tier['min_amount'])} and above"
    return f"{_money(tier['min_amount'])} to {_money(upper)}"


@tool
def find_approval_tier(amount: float, tiers: list[ApprovalTier]) -> dict:
    """Find which claim approval tier applies to a claim amount.

    Take the tiers from the claim approval table in the policy documents. Pass the total
    returned by sum_claim_total as amount; do not compare amounts yourself.

    Example tiers argument (dummy numbers; the highest tier omits max_amount):
        [{"min_amount": 0, "max_amount": 100, "approvers": ["Role A"]},
         {"min_amount": 101, "max_amount": 500, "approvers": ["Role A", "Role B"]},
         {"min_amount": 501, "approvers": ["Role A", "Role B", "Role C"]}]

    Args:
        amount: Total claim amount, in rupees.
        tiers: Every tier of the table, each with "min_amount", "max_amount" and
            "approvers" (list of roles), in rupees. Leave out max_amount for the highest
            tier if it has no upper limit.
    """
    if amount < 0:
        return {"error": "amount cannot be negative. Pass the total from sum_claim_total."}
    if not tiers:
        return {"error": "tiers must list every tier of the approval table."}

    ordered = sorted(tiers, key=lambda t: t["min_amount"])
    last_index = len(ordered) - 1
    for index, tier in enumerate(ordered):
        upper = _upper(tier)
        if tier["min_amount"] < 0:
            return {"error": f"min_amount cannot be negative ({_tier_range(tier)}). "
                    "Use 0 for the lowest tier."}
        if index == last_index and upper is not None and upper <= tier["min_amount"]:
            return {"error": f"Invalid highest tier: max_amount {upper:g} is not above "
                    f"min_amount {tier['min_amount']:g}. {_OPEN_TOP_HINT}"}
        if upper is not None and upper < tier["min_amount"]:
            return {"error": f"Invalid tier: max_amount {upper:g} is below min_amount "
                    f"{tier['min_amount']:g}. max_amount must be at least min_amount."}
        if upper is None and index < last_index:
            return {"error": f"Tier {_tier_range(tier)} has no max_amount but is not the "
                    "highest tier. Give max_amount for every tier except the highest."}
        if index == 0:
            continue
        previous_upper = _upper(ordered[index - 1])
        if tier["min_amount"] <= previous_upper:
            return {"error": f"Tiers overlap: {_tier_range(ordered[index - 1])} and "
                    f"{_tier_range(tier)}. {_CONTIGUOUS_HINT}"}
        # Policy tables use whole rupees ("up to 10,000", "10,001 to 50,000"), so a gap
        # of up to ₹1 is contiguous; amounts inside it belong to the higher tier.
        if tier["min_amount"] > previous_upper + 1:
            return {"error": f"Gap between tiers: {_tier_range(ordered[index - 1])} and "
                    f"{_tier_range(tier)}. {_CONTIGUOUS_HINT}"}

    if amount < ordered[0]["min_amount"]:
        return {"error": f"No tier covers {_money(amount)}: the lowest tier starts at "
                f"{_money(ordered[0]['min_amount'])}. Include every tier, starting from 0."}

    for tier in ordered:
        upper = _upper(tier)
        if upper is None or amount <= upper:
            approvers = list(tier["approvers"])
            return {
                "tier": {
                    "min_amount": tier["min_amount"],
                    "max_amount": upper,
                    "approvers": approvers,
                },
                "approvers": approvers,
                "explanation": (
                    f"{_money(amount)} falls in the {_tier_range(tier)} tier: approved by "
                    f"{', '.join(approvers)}."
                ),
            }

    return {"error": f"No tier covers {_money(amount)}: the highest tier ends at "
            f"{_money(_upper(ordered[-1]))}. {_OPEN_TOP_HINT}"}
