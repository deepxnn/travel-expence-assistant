"""Unit tests for the calculator tools (no model calls).

Limits are passed as arguments, as the agent does after reading knowledge_base/.
"""

from expense_agent.tools import (
    calculate_food_claim,
    calculate_hotel_claim,
    check_missing_bills,
    find_approval_tier,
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


# --- Approval tier ----------------------------------------------------------
# Mirrors the claim approval table in approval_hierarchy.md §4.
TIERS = [
    {"min_amount": 0, "max_amount": 10000, "approvers": ["Reporting Manager"]},
    {"min_amount": 10001, "max_amount": 50000,
     "approvers": ["Reporting Manager", "Department Head"]},
    {"min_amount": 50001, "max_amount": None,
     "approvers": ["Reporting Manager", "Department Head", "Finance Controller"]},
]


def test_approval_tier_boundary_values():
    at_limit = find_approval_tier.invoke({"amount": 10000, "tiers": TIERS})
    just_over = find_approval_tier.invoke({"amount": 10001, "tiers": TIERS})
    assert at_limit["approvers"] == ["Reporting Manager"]
    assert just_over["approvers"] == ["Reporting Manager", "Department Head"]


def test_approval_tier_fractional_amount_between_whole_rupee_tiers():
    result = find_approval_tier.invoke({"amount": 10000.5, "tiers": TIERS})
    assert result["approvers"] == ["Reporting Manager", "Department Head"]


def test_approval_tier_open_ended_top_tier():
    result = find_approval_tier.invoke({"amount": 2_500_000, "tiers": TIERS})
    assert result["tier"]["max_amount"] is None
    assert "Finance Controller" in result["approvers"]


def test_approval_tier_top_tier_without_max_amount():
    tiers = [
        {"min_amount": 0, "max_amount": 100, "approvers": ["A"]},
        {"min_amount": 101, "max_amount": 500, "approvers": ["A", "B"]},
        {"min_amount": 501, "approvers": ["A", "B", "C"]},
    ]
    result = find_approval_tier.invoke({"amount": 10_000, "tiers": tiers})
    assert result["approvers"] == ["A", "B", "C"]
    assert result["tier"]["max_amount"] is None


def test_approval_tier_negative_top_max_amount_hints_to_omit_it():
    tiers = [
        {"min_amount": 0, "max_amount": 100, "approvers": ["A"]},
        {"min_amount": 101, "max_amount": -1, "approvers": ["A", "B"]},
    ]
    result = find_approval_tier.invoke({"amount": 50, "tiers": tiers})
    assert "leave out max_amount" in result["error"]


def test_approval_tier_order_of_tiers_does_not_matter():
    result = find_approval_tier.invoke({"amount": 20000, "tiers": list(reversed(TIERS))})
    assert result["approvers"] == ["Reporting Manager", "Department Head"]


def test_approval_tier_gap_returns_error():
    tiers = [
        {"min_amount": 0, "max_amount": 10000, "approvers": ["A"]},
        {"min_amount": 12000, "max_amount": None, "approvers": ["B"]},
    ]
    result = find_approval_tier.invoke({"amount": 5000, "tiers": tiers})
    assert "Gap" in result["error"]


def test_approval_tier_overlap_returns_error():
    tiers = [
        {"min_amount": 0, "max_amount": 10000, "approvers": ["A"]},
        {"min_amount": 9000, "max_amount": None, "approvers": ["B"]},
    ]
    result = find_approval_tier.invoke({"amount": 5000, "tiers": tiers})
    assert "overlap" in result["error"]


def test_approval_tier_amount_below_lowest_tier_returns_error():
    tiers = [{"min_amount": 100, "max_amount": None, "approvers": ["A"]}]
    result = find_approval_tier.invoke({"amount": 50, "tiers": tiers})
    assert "No tier covers" in result["error"]


def test_approval_tier_negative_amount_returns_error():
    result = find_approval_tier.invoke({"amount": -1, "tiers": TIERS})
    assert "negative" in result["error"]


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
