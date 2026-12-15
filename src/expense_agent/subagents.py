"""The policy-researcher subagent and the harness setting that removes the default one.

The main agent delegates all policy reading to policy-researcher through the `task`
tool, so the long policy documents stay out of the main agent's context. The
researcher only reads and quotes; every calculation stays with the main agent, where
the answer guard checks that the calculator tools were used.
"""

from deepagents import (
    GeneralPurposeSubagentProfile,
    HarnessProfile,
    SubAgent,
    register_harness_profile,
)
from deepagents.backends.protocol import BackendProtocol
from deepagents.middleware.filesystem import FilesystemMiddleware
from langchain.chat_models import BaseChatModel

POLICY_RESEARCHER_NAME = "policy-researcher"
POLICY_RESEARCHER_TOOLS = ("ls", "read_file", "grep")

# Harness profiles are looked up by the provider the model object reports, so this
# key covers GEMINI_MODEL and every fallback model.
GOOGLE_GENAI_PROVIDER = "google_genai"

POLICY_RESEARCHER_DESCRIPTION = (
    "Reads the travel and expense policy documents and returns a brief of the rules that "
    "apply to one employee question, each with its Document ID and section. It quotes "
    "rules and numbers exactly as written; it never calculates and never answers the "
    "user. Give it the user's question word for word, plus the destination tier and band "
    "from get_trip_limits when known."
)

POLICY_RESEARCHER_PROMPT = """\
You are the policy researcher for the Travel & Expense Assistant of Almost Done
Technologies Pvt. Ltd. You receive one employee question. You return a short brief
of the policy rules that apply to it. Another agent uses your brief to calculate and
answer, so you never answer the employee yourself.

## Documents

The knowledge base is mounted read-only at "/":
- /travel_policy.md                  POL-TRV-001  bands, city tiers, Travel Request,
                                                  mode of travel, local conveyance
- /food_and_accommodation_limits.md  POL-EXP-002  hotel and food limits, over-limit rule,
                                                  counting nights and days
- /expense_reimbursement_policy.md   POL-REI-003  claim deadlines, bills, lost bills (SD-1)
- /approval_hierarchy.md             POL-APR-004  Travel Request, claim and exception approvals
- /exceptions_and_faq.md             POL-FAQ-005  over-limit hotel exception, FAQ

## How to work

1. In your FIRST turn, call `read_file` for all five documents at once (five calls in
   one message). Do not call `ls` first: the paths above are correct.
2. Use `grep` only if a rule is still unclear after reading. Never search for a
   distance: the documents do not list most routes, and a missing distance is
   handled by giving the fare rules for every distance band.
3. Then write the brief. Do not make any further tool calls after that.
4. If the request is a follow-up asking for one specific rule, return only that rule
   with its Doc §, instead of the full brief.

## Rules

- Copy every number, percentage, limit and approver exactly as the document writes it.
- Keep the document's wording: "should" stays "should", "may" stays "may". Name only
  the parties and cases the document names (e.g. "a client" or "the hotel tariff",
  without widening them). Never add a requirement, form or condition of your own.
- Never calculate: no totals, no "rate minus limit", no "limit plus 25%", no
  comparisons with the user's amounts.
- Never give the hotel or food limit for a band or tier, or the city tier: the main
  agent gets those from another tool.
- Cite the Document ID and section for every rule, e.g. (POL-EXP-002 §3).
- If a rule is not in the documents, write "not found". Never fill gaps from memory.
- Keep it short: one or two lines per rule, no introduction, no advice to the user.

## Brief format

For a full brief, return exactly these sections, in this order:

COUNTING NIGHTS AND DAYS
- how trip days map to hotel nights and food days (Doc §)

HOTEL ABOVE THE LIMIT
- what is paid without an exception (Doc §)
- exception conditions, who approves it, and the maximum excess % (Doc §)

LOST BILLS (SD-1)
- per-bill limit, maximum number of bills, maximum total, who approves, what happens to
  a bill above the per-bill limit (Doc §)

TRAVEL REQUEST
- when it is needed and who approves it (Doc §)

MODE OF TRAVEL AND FARE
- the distance for this exact route only if a document states it (Doc §); otherwise
  "distance not listed"
- ALWAYS the rules for every distance band, whatever the route: under 600 km (mode,
  and train/bus class for each band), the flight-under-600-km rule, and 600 km or
  more (Doc §)

LOCAL CONVEYANCE
- daily limit and receipt rules (Doc §)

CLAIM DEADLINES (POL-REI-003 §n; approvers from POL-APR-004 §n)
Deadlines count from the date of return. One line per row of the POL-REI-003
deadline table, earliest first, EVERY row, whatever the question:
- <window as written> | <status> | extra approvers: <the approvers for that late claim,
  copied exactly from the POL-APR-004 policy exceptions table, or "none">
Never leave out a row or its approvers.

CLAIM APPROVAL TIERS (POL-APR-004 §n)
One line per tier, lowest first:
- min_amount: <number> | max_amount: <number, or "none" for the top tier> | approvers: <names>

EXTRA APPROVALS
- approvals needed whatever the claim total: hotel exception, SD-1, flight under 600 km,
  and any other that applies to this trip (Doc §)

OTHER RULES FOR THIS QUESTION
- any other rule that answers the question, e.g. an FAQ entry on room sharing, meals
  provided by a client or a cancelled trip (Doc §); "none" if there is none
"""


def build_policy_researcher(model: BaseChatModel, backend: BackendProtocol) -> SubAgent:
    """Return the policy-researcher spec for `create_deep_agent(subagents=...)`.

    It runs on the main agent's model and gets no custom tools. deepagents gives every
    subagent a FilesystemMiddleware; this one replaces it (matched by name) to expose
    only the read tools. It still inherits the main agent's write-deny permissions.
    """
    return {
        "name": POLICY_RESEARCHER_NAME,
        "description": POLICY_RESEARCHER_DESCRIPTION,
        "system_prompt": POLICY_RESEARCHER_PROMPT,
        "model": model,
        "tools": [],
        "middleware": [FilesystemMiddleware(backend=backend, tools=list(POLICY_RESEARCHER_TOOLS))],
    }


def disable_general_purpose_subagent() -> None:
    """Stop deepagents from adding its default general-purpose subagent for Gemini models.

    That subagent would carry every main-agent tool, calculators included, so the model
    could do arithmetic out of sight of the answer guard. Registering again merges into
    the same profile, so calling this on every build is safe.
    """
    register_harness_profile(
        GOOGLE_GENAI_PROVIDER,
        HarnessProfile(general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False)),
    )
