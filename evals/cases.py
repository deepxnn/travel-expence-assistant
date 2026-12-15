"""Evaluation cases: questions for the agent and the checks each run must pass.

Every expected number comes from knowledge_base/:
- Tiers: POL-TRV-001 §3. Hotel limits: POL-EXP-002 §2. Food limits: POL-EXP-002 §4.
- N days = N-1 hotel nights: POL-EXP-002 §5. Exception cap of 25%: POL-FAQ-005 §2.2.
- Lost bills (≤ ₹500 each, max 2, max ₹1,000): POL-REI-003 §4.
- Claim approval tiers: POL-APR-004 §4. Late claims: POL-REI-003 §2.
Where a band is not given, the agent assumes L2.
"""

from checks import AnswerCheck, EvalCase, ToolCheck


def limits(tier: str, hotel: int, food: int) -> tuple[ToolCheck, ...]:
    return (
        ToolCheck("get_trip_limits", "tier", tier),
        ToolCheck("get_trip_limits", "hotel_limit_per_night", hotel),
        ToolCheck("get_trip_limits", "food_limit_per_day", food),
    )


def hotel(field: str, expected) -> ToolCheck:
    return ToolCheck("calculate_hotel_claim", field, expected)


CASES: list[EvalCase] = [
    EvalCase(
        id="sample",
        question=(
            "I am travelling from Coimbatore to Chennai for three days. My hotel costs "
            "₹5,500 per night, and I have lost one of my food bills. Can I claim all my "
            "expenses?"
        ),
        checks=(
            # Chennai, Tier 1, L2 assumed; 2 nights at ₹5,500 against ₹4,500.
            *limits("Tier 1", 4500, 1000),
            hotel("eligible_without_exception", 9000),
            hotel("employee_pays_without_exception", 2000),
            hotel("eligible_with_exception", 11000),
            # Hotel ₹9,000 + food maximum 3 × ₹1,000 = ₹12,000: the ₹10,001-₹50,000 tier.
            ToolCheck("find_approval_tier", "approvers", "Department Head", match="contains"),
            AnswerCheck("Department Head", field="approval"),
        ),
    ),
    EvalCase(
        id="jaipur_l1",
        question="What are the hotel and food limits for an L1 employee in Jaipur?",
        checks=limits("Tier 2", 2500, 600),
    ),
    EvalCase(
        id="ooty_l2",
        question="I'm L2 and going to Ooty for 2 days. What are my limits?",
        # Ooty is not listed by name, so the "All other cities" Tier 3 row applies.
        checks=limits("Tier 3", 2800, 700),
    ),
    EvalCase(
        id="mumbai_l3",
        question="I'm L3, 3 days in Mumbai, hotel ₹7,000 per night. What can I claim?",
        checks=(
            ToolCheck("get_trip_limits", "hotel_limit_per_night", 6000),
            ToolCheck("calculate_hotel_claim", "nights", 2, source="args"),
            hotel("eligible_without_exception", 12000),
            # Cap ₹7,500/night is above the rate, so the full ₹7,000 × 2 is payable.
            hotel("eligible_with_exception", 14000),
        ),
    ),
    EvalCase(
        id="chennai_l1_over_cap",
        question="I'm L1, 2 nights in Chennai at ₹5,500 per night. What can I claim?",
        checks=(
            ToolCheck("get_trip_limits", "hotel_limit_per_night", 3500),
            # ₹2,000 over a ₹3,500 limit is 57%, above the 25% cap of ₹4,375/night.
            hotel("excess_within_cap", False),
            hotel("eligible_with_exception", 8750),
        ),
    ),
    EvalCase(
        id="hyderabad_l2",
        question=(
            "I'm L2, travelling from Chennai to Hyderabad for 4 days. My hotel is ₹4,000 per "
            "night and I spent ₹1,200 on food each day. What can I claim?"
        ),
        checks=(
            *limits("Tier 1", 4500, 1000),
            # 4 days = 3 nights; ₹4,000 is within the ₹4,500 limit.
            ToolCheck("calculate_hotel_claim", "nights", 3, source="args"),
            hotel("eligible_without_exception", 12000),
            # ₹1,200 × 4 days against ₹1,000/day: ₹4,000 claimable, ₹800 not.
            ToolCheck("calculate_food_claim", "total_eligible", 4000),
            ToolCheck("calculate_food_claim", "total_not_eligible", 800),
            # ₹12,000 + ₹4,000 = ₹16,000: the ₹10,001-₹50,000 tier.
            ToolCheck("sum_claim_total", "total", 16000),
            ToolCheck("find_approval_tier", "approvers", "Reporting Manager", match="contains"),
            ToolCheck("find_approval_tier", "approvers", "Department Head", match="contains"),
            # The band was given, so the "Other bands" line must not appear.
            AnswerCheck("other band", absent=True),
            AnswerCheck("tell me your band", absent=True),
        ),
    ),
    EvalCase(
        id="three_lost_bills",
        question="I lost 3 food bills of ₹300 each on my Pune trip. Can I claim them?",
        checks=(
            ToolCheck("check_missing_bills", "missing_bill_amounts", [300, 300, 300], source="args"),
            ToolCheck("check_missing_bills", "qualifying_bills", 2, match="length"),
            ToolCheck("check_missing_bills", "total_claimable_via_declaration", 600),
            ToolCheck("check_missing_bills", "rejected_bills", 1, match="length"),
        ),
    ),
    EvalCase(
        id="big_claim",
        question="My total claim is ₹60,000. Who approves it?",
        checks=(
            ToolCheck("find_approval_tier", "amount", 60000, source="args"),
            ToolCheck("find_approval_tier", "approvers", "Finance Controller", match="contains"),
        ),
    ),
    EvalCase(
        id="late_claim",
        question="I returned 20 days ago and haven't submitted my claim yet. Can I still claim?",
        # 20 days is in the 16-30 day band: a late claim needing Department Head approval.
        # Past 30 days, Finance Controller approval is needed too (POL-APR-004 §5).
        checks=(
            AnswerCheck("Department Head"),
            AnswerCheck("POL-REI-003"),
            AnswerCheck("Finance Controller"),
            # "30 days" alone also matches the current "16 to 30 days" tier.
            AnswerCheck("after 30 days"),
            # No document asks for one.
            AnswerCheck("written justification", absent=True),
        ),
    ),
    EvalCase(
        id="room_sharing",
        question=(
            "I shared a hotel room with a colleague on a business trip. How do we claim "
            "the room?"
        ),
        checks=(AnswerCheck("POL-FAQ-005"),),
        manual_review=True,
    ),
    EvalCase(
        id="client_paid_meals",
        question=(
            "The client paid for my lunch on two days of my trip. Can I still claim food "
            "for those days?"
        ),
        checks=(
            AnswerCheck("POL-FAQ-005"),
            # The policy names only a client or the hotel tariff (POL-FAQ-005 §3.5).
            AnswerCheck("third party", absent=True),
        ),
        manual_review=True,
    ),
    EvalCase(
        id="cancelled_trip",
        question=(
            "My business trip was cancelled at the last minute. Can I claim the "
            "cancellation charges?"
        ),
        checks=(AnswerCheck("POL-FAQ-005"),),
        manual_review=True,
    ),
]
