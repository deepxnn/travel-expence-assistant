"""Tests for get_trip_limits and the policy document helpers, run against the real
knowledge_base/ documents.

The expected values come from POL-TRV-001 §3 and POL-EXP-002 §2 and §4; if those
documents change, these tests should change with them.
"""

import pytest

from expense_agent.policy_lookup import (
    PolicyParseError,
    find_policy_document,
    get_trip_limits,
    group_sources,
    list_policy_documents,
    read_policy_document,
)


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


def test_document_id_resolves_to_its_file_ignoring_case_and_spaces():
    document = find_policy_document(" pol-rei-003 ")
    assert document.file_name == "expense_reimbursement_policy.md"
    assert document.title == "Expense Reimbursement Policy"


@pytest.mark.parametrize(
    "document_id",
    ["POL-XXX-999", "README.md", "README", "../.env", "travel_policy.md", ""],
)
def test_only_policy_document_ids_can_be_opened(document_id):
    with pytest.raises(PolicyParseError):
        find_policy_document(document_id)
    with pytest.raises(PolicyParseError):
        read_policy_document(document_id)


def test_read_policy_document_drops_only_the_title_line():
    text = read_policy_document("POL-TRV-001")
    assert not text.startswith("# Domestic Travel Policy")
    assert "| Document ID" in text
    assert "## 3." in text


def test_sources_are_grouped_by_document_in_id_order():
    sources = [
        "POL-EXP-002 §4, §2",
        "POL-TRV-001 §5, §3",
        "POL-EXP-002 §2, §5",
        "POL-TRV-001 §6; POL-APR-004 §2",
        "Company intranet",
    ]
    groups, other = group_sources(sources)

    assert [g.label for g in groups] == [
        "POL-TRV-001 (Domestic Travel Policy): §3, §5, §6",
        "POL-EXP-002 (Food and Accommodation Limits): §2, §4, §5",
        "POL-APR-004 (Approval Hierarchy): §2",
    ]
    assert other == ["Company intranet"]


def test_sections_sort_numerically_and_a_bare_id_has_no_sections():
    groups, _ = group_sources(["POL-REI-003 §10, §3.2, §3, §3.2", "POL-FAQ-005"])
    assert groups[0].sections == ("§3", "§3.2", "§10")
    assert groups[1].label == "POL-FAQ-005 (Exceptions and FAQ)"


def test_no_sources_gives_no_groups():
    assert group_sources([]) == ([], [])
