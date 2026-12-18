"""Tests for get_trip_limits, run against the real knowledge_base/ documents.

The expected values come from POL-TRV-001 §3 and POL-EXP-002 §2 and §4; if those
documents change, these tests should change with them.
"""

from expense_agent.policy_lookup import get_trip_limits, list_policy_documents


def lookup(city: str, band: str) -> dict:
    return get_trip_limits.invoke({"destination_city": city, "band": band})


def test_chennai_l2_is_tier_1():
    result = lookup("Chennai", "L2")
    assert result["tier"] == "Tier 1"
    assert result["hotel_limit_per_night"] == 4500
    assert result["food_limit_per_day"] == 1000
    assert result["sources"]["tier"] == "POL-TRV-001 §3"
    assert result["sources"]["hotel_limit"] == "POL-EXP-002 §2"
    assert result["sources"]["food_limit"] == "POL-EXP-002 §4"


def test_coimbatore_l1_uses_tier_2_limits():
    result = lookup("Coimbatore", "L1")
    assert result["tier"] == "Tier 2"
    assert result["hotel_limit_per_night"] == 2500
    assert result["food_limit_per_day"] == 600


def test_city_and_band_are_case_insensitive():
    result = lookup("  chennai ", "l2")
    assert result["destination_city"] == "Chennai"
    assert result["band"] == "L2"


def test_l4_hotel_limit_is_kept_as_written():
    result = lookup("Chennai", "L4")
    assert result["hotel_limit_per_night"] == "Actuals"
    assert result["food_limit_per_day"] == 2000


def test_other_bands_line_lists_only_the_other_bands():
    result = lookup("Chennai", "L2")
    assert result["other_bands_hotel_limits"] == {"L1": 3500, "L3": 6000, "L4": "Actuals"}
    assert result["other_bands_line"] == (
        "L1: ₹3,500/night; L3: ₹6,000/night; L4: Actuals. "
        "Tell me your band for an exact calculation."
    )


def test_unlisted_city_follows_the_catch_all_tier():
    result = lookup("Ooty", "L2")
    assert result["tier"] == "Tier 3"
    assert "not listed" in result["note"]


def test_unknown_band_returns_error_with_valid_bands():
    result = lookup("Chennai", "L9")
    assert "Unknown band" in result["error"]
    assert "L1, L2, L3, L4" in result["error"]


def test_policy_documents_are_listed_in_id_order_without_the_readme():
    documents = list_policy_documents()
    assert [d.document_id for d in documents] == [
        "POL-TRV-001", "POL-EXP-002", "POL-REI-003", "POL-APR-004", "POL-FAQ-005",
    ]
    assert documents[0].title == "Domestic Travel Policy"
    assert documents[0].file_name == "travel_policy.md"
    assert "README.md" not in {d.file_name for d in documents}
