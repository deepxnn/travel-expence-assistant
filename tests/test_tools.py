"""Unit tests for the calculator tools (no model calls).

Limits are passed as arguments, as the agent does after reading knowledge_base/.
"""

from expense_agent.tools import (
    calculate_food_claim,
    calculate_hotel_claim,
    check_missing_bills,
    sum_claim_total,
)


# --- Hotel ------------------------------------------------------------------
def test_hotel_over_limit_within_cap():
    result = calculate_hotel_claim.invoke(
        {"nightly_rate": 5500, "nights": 2, "nightly_limit": 4500, "max_excess_percent": 25}
    )
    assert result["total_spent"] == 11000
    assert result["eligible_without_exception"] == 9000
    assert result["employee_pays_without_exception"] == 2000
    assert result["excess_per_night"] == 1000
    assert result["excess_percent"] == 22.22
    assert result["exception_needed"] is True
    assert result["excess_within_cap"] is True
    assert result["eligible_with_exception"] == 11000
    assert result["employee_pays_with_exception"] == 0
    assert result["explanation"]


def test_hotel_within_limit():
    result = calculate_hotel_claim.invoke(
        {"nightly_rate": 4000, "nights": 3, "nightly_limit": 4500, "max_excess_percent": 25}
    )
    assert result["eligible_without_exception"] == 12000
    assert result["employee_pays_without_exception"] == 0
    assert result["exception_needed"] is False
    assert result["excess_percent"] == 0


def test_hotel_above_cap():
    # Example from exceptions_and_faq.md 2.5: limit 4500, hotel 6000 -> company pays 5625.
    result = calculate_hotel_claim.invoke(
        {"nightly_rate": 6000, "nights": 1, "nightly_limit": 4500, "max_excess_percent": 25}
    )
    assert result["excess_percent"] == 33.33
    assert result["exception_needed"] is True
    assert result["excess_within_cap"] is False
    assert result["eligible_without_exception"] == 4500
    assert result["eligible_with_exception"] == 5625
    assert result["employee_pays_with_exception"] == 375


# --- Food -------------------------------------------------------------------
def test_food_each_day_capped_no_carry_over():
    result = calculate_food_claim.invoke({"daily_spends": [1200, 800, 950], "daily_limit": 1000})
    assert [d["eligible"] for d in result["per_day"]] == [1000, 800, 950]
    assert result["total_spent"] == 2950
    assert result["total_eligible"] == 2750
    assert result["total_not_eligible"] == 200


# --- Missing bills ----------------------------------------------------------
LIMITS = {"per_bill_limit": 500, "max_bills": 2, "max_total": 1000}


def test_missing_bill_within_limit_allowed():
    result = check_missing_bills.invoke({"missing_bill_amounts": [450], **LIMITS})
    assert result["allowed"] is True
    assert result["total_claimable_via_declaration"] == 450


def test_missing_bill_above_single_limit_not_allowed():
    result = check_missing_bills.invoke({"missing_bill_amounts": [700], **LIMITS})
    assert result["allowed"] is False
    assert result["total_claimable_via_declaration"] == 0
    assert "single-bill limit" in result["rejected_bills"][0]["reason"]


def test_three_missing_bills_not_allowed():
    # Policy example: three lost bills of 300 -> only 2 can be claimed.
    result = check_missing_bills.invoke({"missing_bill_amounts": [300, 300, 300], **LIMITS})
    assert result["allowed"] is False
    assert len(result["qualifying_bills"]) == 2
    assert result["rejected_bills"][0]["bill"] == 3
    assert result["total_claimable_via_declaration"] == 600


def test_missing_bills_total_over_max_not_allowed():
    # With max_bills=2 and per_bill_limit=500 the total can never exceed 1000, so
    # max_bills=3 is needed to exercise the total rule (400 + 400 + 300 > 1000).
    result = check_missing_bills.invoke(
        {"missing_bill_amounts": [400, 400, 300], "per_bill_limit": 500, "max_bills": 3, "max_total": 1000}
    )
    assert result["allowed"] is False
    assert result["rejected_bills"][0]["bill"] == 3
    assert "total" in result["rejected_bills"][0]["reason"]
    assert result["total_claimable_via_declaration"] == 800


# --- Claim total ------------------------------------------------------------
def test_sum_claim_total():
    result = sum_claim_total.invoke(
        {"items": [{"label": "Hotel", "amount": 9000}, {"label": "Food", "amount": 2750.5}]}
    )
    assert result["total"] == 11750.5
    assert [item["label"] for item in result["per_item"]] == ["Hotel", "Food"]
    assert "Hotel" in result["explanation"]


def test_sum_claim_total_empty_list_returns_error():
    result = sum_claim_total.invoke({"items": []})
    assert "error" in result


def test_sum_claim_total_negative_amount_returns_error():
    result = sum_claim_total.invoke(
        {"items": [{"label": "Hotel", "amount": 9000}, {"label": "Refund", "amount": -500}]}
    )
    assert "error" in result


# --- Invalid input ----------------------------------------------------------
def test_negative_amounts_return_error():
    hotel = calculate_hotel_claim.invoke(
        {"nightly_rate": -100, "nights": 2, "nightly_limit": 4500, "max_excess_percent": 25}
    )
    food = calculate_food_claim.invoke({"daily_spends": [500, -50], "daily_limit": 1000})
    bills = check_missing_bills.invoke({"missing_bill_amounts": [-10], **LIMITS})
    for result in (hotel, food, bills):
        assert "error" in result


def test_zero_nights_returns_error():
    result = calculate_hotel_claim.invoke(
        {"nightly_rate": 5000, "nights": 0, "nightly_limit": 4500, "max_excess_percent": 25}
    )
    assert "nights" in result["error"]
