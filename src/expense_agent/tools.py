"""Calculator tools for the expense agent.

Design rule: these tools contain NO policy numbers. The agent reads the limits from
knowledge_base/ (the single source of truth) and passes them in as arguments.
The tools only do arithmetic and rule checks, so the model never has to do maths itself.

Each tool returns a dict: the numbers, plus a short plain-English "explanation".
If the input is invalid, the dict holds an "error" message instead of raising,
so the agent can read the problem and try again.
"""

from langchain.tools import tool


def _money(amount: float) -> str:
    """Format a number as rupees, e.g. 11000 -> '₹11,000'."""
    return f"₹{amount:,.2f}".replace(".00", "")


# --- 1. Hotel ---------------------------------------------------------------
@tool
def calculate_hotel_claim(
    nightly_rate: float,
    nights: int,
    nightly_limit: float,
    max_excess_percent: float,
) -> dict:
    """Work out how much of a hotel bill can be claimed, with and without an exception.

    Read nightly_limit and max_excess_percent from the policy documents first.

    Args:
        nightly_rate: What the hotel actually cost per night, in rupees.
        nights: Number of nights stayed (must be more than 0).
        nightly_limit: The employee's hotel limit per night from the policy, in rupees.
        max_excess_percent: Highest excess above the limit that an approved exception
            can cover, in percent (e.g. 25 for 25%).
    """
    if nights <= 0:
        return {"error": "nights must be more than 0."}
    if nightly_rate < 0 or nightly_limit < 0 or max_excess_percent < 0:
        return {"error": "Amounts and percentages cannot be negative."}
    if nightly_limit == 0:
        return {"error": "nightly_limit must be more than 0."}

    total_spent = nightly_rate * nights

    # Without an exception the company pays at most the limit each night.
    eligible_without = min(nightly_rate, nightly_limit) * nights
    employee_pays_without = total_spent - eligible_without

    excess_per_night = max(nightly_rate - nightly_limit, 0)
    excess_percent = round(excess_per_night / nightly_limit * 100, 2)
    exception_needed = excess_per_night > 0
    excess_within_cap = excess_percent <= max_excess_percent

    # With an approved exception the company pays up to limit + max_excess_percent.
    # Anything above that cap is still the employee's cost (even with approval).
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


# --- 2. Food ----------------------------------------------------------------
@tool
def calculate_food_claim(daily_spends: list[float], daily_limit: float) -> dict:
    """Work out the claimable food amount when each day has its own limit.

    Each day is capped separately at daily_limit. Unused amounts do NOT carry over
    to other days. Read daily_limit from the policy documents first.

    Args:
        daily_spends: Food spent on each day of the trip, in rupees, one number per day.
        daily_limit: The employee's food limit per day from the policy, in rupees.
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


# --- 3. Missing bills -------------------------------------------------------
@tool
def check_missing_bills(
    missing_bill_amounts: list[float],
    per_bill_limit: float,
    max_bills: int,
    max_total: float,
) -> dict:
    """Check which lost bills can be claimed with a self-declaration form.

    Read the three limits from the policy documents first. Bills are checked in the
    order given. A claimed amount is still subject to the normal daily limits.

    Args:
        missing_bill_amounts: Amount of each lost bill on the trip, in rupees.
        per_bill_limit: Highest amount allowed for a single missing bill, in rupees.
        max_bills: Highest number of missing bills allowed per trip.
        max_total: Highest total of missing bills allowed per trip, in rupees.
    """
    if per_bill_limit < 0 or max_total < 0 or max_bills < 0:
        return {"error": "Limits cannot be negative."}
    if any(amount < 0 for amount in missing_bill_amounts):
        return {"error": "Bill amounts cannot be negative."}

    qualifying_bills = []
    rejected_bills = []  # each item: {"bill", "amount", "reason"}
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

    # "allowed" means every missing bill can be claimed by declaration.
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
