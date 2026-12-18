# Travel & Expense Assistant

An AI assistant that answers employee questions about travel policy, hotel and food
limits, reimbursement, approvals and exceptions. It reads a knowledge base of policy
documents, works out eligible amounts with tested calculator tools, finds the exceptions
that apply and explains who has to approve what, citing the document and section for
every rule.

Built with [Deep Agents](https://github.com/langchain-ai/deepagents) on LangChain v1 and
LangGraph, using Google Gemini, with a Streamlit web UI and a CLI.

## Example

> I am travelling from Coimbatore to Chennai for three days. My hotel costs ₹5,500 per
> night, and I have lost one of my food bills. Can I claim all my expenses?

Abridged answer (band L2 assumed):

- **Verdict:** Not everything by default. The hotel is above the L2 limit for Chennai
  (Tier 1, ₹4,500/night): ₹9,000 of ₹11,000 is eligible and you pay ₹2,000, unless the
  Department Head approves an over-limit exception (up to 25% above the limit, which covers
  ₹5,500). The lost food bill can be claimed with Form SD-1 if it is ₹500 or less.
- **Trip facts:** 3 food days and 2 hotel nights (assumed from "three days"); food up to
  ₹1,000/day against bills.
- **Approval:** estimated claim ₹12,000 → Reporting Manager + Department Head; the hotel
  exception and the SD-1 each need Department Head approval.
- **Sources:** POL-TRV-001 §3, POL-EXP-002 §2, §4, §5, POL-REI-003 §4, POL-FAQ-005 §2,
  POL-APR-004 §4.

The full answer also covers the pre-trip Travel Request, travel fare rules and local
conveyance, and shows how it was worked out: the plan, the documents read and every
calculator call with its arguments and result.

## Architecture

```mermaid
flowchart LR
    UI["Web UI<br/>app.py"] --> R
    CLI["CLI<br/>run_agent.py"] --> R
    EV["Evals<br/>evals/run_evals.py"] --> R
    R["runner<br/>model fallback, 503 retries,<br/>model-call cap"] --> A["Deep Agent<br/>plan, answer guard,<br/>ExpenseAnswer output"]
    A --> PR["policy-researcher subagent<br/>ls / read_file / grep"]
    A --> T["Calculator tools<br/>hotel, food, missing bills,<br/>claim total, approval tier"]
    A --> L["get_trip_limits"]
    PR --> KB[("knowledge_base/<br/>5 policy documents")]
    L --> KB
```

Key design decisions:

- **Documents are the single source of truth.** No policy number is hard-coded.
  `get_trip_limits` parses the tier and limit tables from the markdown on every call, and
  the policy-researcher subagent reads the documents for every other rule. Change a
  document and the next answer follows it.
- **All money maths happens in tested tools.** The model never adds, multiplies or compares
  amounts. It passes limits from the documents into calculator tools (hotel, food, missing
  bills, claim total, approval tier) and copies their results.
- **Answer guard.** Middleware reviews the final answer before it is accepted and sends it
  back if it is incomplete, for example a trip answer without the limits lookup, the
  approval tier or the Travel Request.
- **Structured output.** The answer is an `ExpenseAnswer` (Pydantic) with fixed sections:
  verdict, trip facts with their source (given, assumed, from policy, not given), eligible
  amounts, exceptions, approval, next steps and sources.
- **Model fallback and 503 retries.** A 503 retries the same model and resumes from the
  last checkpoint; a 429 or other server error restarts the question on the next model in
  `GEMINI_FALLBACK_MODELS`, so every answer comes from a single model.
- **Model-call cap.** A run stops after 30 model calls (main agent and subagent together),
  so a looping model cannot drain the quota.
- **Read-only knowledge base.** The subagent only gets `ls`, `read_file` and `grep`, and
  writes are denied, so the agent cannot change a policy.

## Knowledge base

Fictional policies for **Almost Done Technologies Pvt. Ltd.**, in
[knowledge_base/](knowledge_base/):

| Document ID | File | Covers |
|---|---|---|
| POL-TRV-001 | `travel_policy.md` | Employee bands (L1–L4), city tiers, Travel Request, travel mode, local conveyance |
| POL-EXP-002 | `food_and_accommodation_limits.md` | Hotel and food limits by band and tier, over-limit rule, counting nights and days |
| POL-REI-003 | `expense_reimbursement_policy.md` | Claim deadlines, bill requirements, missing bills (Form SD-1), payment |
| POL-APR-004 | `approval_hierarchy.md` | Who approves Travel Requests, claims by amount, and policy exceptions |
| POL-FAQ-005 | `exceptions_and_faq.md` | Over-limit hotel exceptions (max 25%) and FAQ |

## Project structure

```text
app.py                      Streamlit web UI
run_agent.py                CLI
src/expense_agent/
    agent.py                builds the Deep Agent (model, tools, subagent, middleware)
    prompts.py              system prompt
    subagents.py            policy-researcher subagent (read-only file tools)
    tools.py                calculator tools
    policy_lookup.py        get_trip_limits and policy document helpers
    answer_guard.py         sends incomplete final answers back to the model
    tool_limits.py          limits on the main agent's tool calls
    schemas.py              ExpenseAnswer structured output
    runner.py               model fallback, 503 retries, model-call cap
    run_trace.py            run events -> progress lines and trace (UI)
    background_run.py       runs a question in a worker thread (UI)
    settings.py             settings from .env or Streamlit secrets
    usage_limits.py         per-session and daily question limits
knowledge_base/             the five policy documents
tests/                      unit tests (no model calls)
evals/                      eval cases, checks and runner (real model calls)
.streamlit/                 config.toml, secrets.toml.example
```

## Setup

Requires Python 3.14 and a Google AI Studio API key.

Windows (PowerShell):

```powershell
py -3.14 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

macOS / Linux:

```bash
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Create `.env` in the project root (git ignores it):

```dotenv
GOOGLE_API_KEY=your-google-ai-studio-key
GEMINI_MODEL=gemini-4-hydrogen
# Optional: comma-separated models to fall back to, in order
GEMINI_FALLBACK_MODELS=
GEMINI_REASONING_EFFORT=medium
# Optional, web UI only
APP_PASSWORD=
MAX_QUESTIONS_PER_SESSION=10
MAX_QUESTIONS_PER_DAY=40
```

## Running

The commands use the Windows paths; on macOS/Linux use `.venv/bin/python` and
`.venv/bin/streamlit`.

| What | Command |
|---|---|
| Web UI | `.venv\Scripts\streamlit.exe run app.py` |
| CLI, interactive | `.venv\Scripts\python.exe run_agent.py` |
| CLI, one question | `.venv\Scripts\python.exe run_agent.py "Can I claim a taxi from the airport?"` |
| Unit tests | `.venv\Scripts\python.exe -m pytest` |
| Evals, all cases | `.venv\Scripts\python.exe evals\run_evals.py` |
| Evals, one case | `.venv\Scripts\python.exe evals\run_evals.py --case jaipur_l1` |

Evals call Gemini and use the API quota. They pause 60 seconds between cases and write a
markdown report to `evals/reports/`.

## Deploying to Streamlit Community Cloud

1. Create an app from this repository with `app.py` as the main file, and choose Python
   3.14 under Advanced settings.
2. Paste the settings from
   [.streamlit/secrets.toml.example](.streamlit/secrets.toml.example) into the app's
   Secrets, with real values.
3. Set `APP_PASSWORD` to keep the app private, and adjust the question limits to your
   Gemini quota.

Settings are read from the environment and `.env` locally, and from the app's secrets
when deployed. The API key is never shown or logged.

## Testing

- **Unit tests:** 139 pytest tests in [tests/](tests/). They cover the calculator tools,
  policy table parsing, the answer guard, tool limits, the runner's call cap, the UI's
  run trace and background run store, settings and usage limits. They make no model calls.
- **Evals:** 12 cases in [evals/cases.py](evals/cases.py) run against the real model and
  are scored by automatic checks on tool calls and answer content. Cases: `sample`,
  `jaipur_l1`, `ooty_l2`, `mumbai_l3`, `chennai_l1_over_cap`, `hyderabad_l2`,
  `three_lost_bills`, `big_claim`, `late_claim`, `room_sharing`, `client_paid_meals`,
  `cancelled_trip`. Some are flagged for manual review of the wording.

## Limitations

- **Free-tier rate limits.** A question takes about 5–20 model calls, so the Gemini free
  tier's per-minute and per-day limits allow only a few questions a minute. The web UI caps
  questions per session and per day; the daily count is kept in memory and resets when the
  app restarts.
- **Gemini 503s.** Overloaded models return 503. The runner retries for up to about two
  minutes and then falls back, so an answer can be slow at busy times.
- **Fictional policies.** The knowledge base describes a fictional company. Answers explain
  those documents only and are not advice on any real policy.
- **Model judgement.** Amounts come from tested code, but choosing which rules apply is
  still the model's job. The answer guard and evals catch common mistakes, not all of them.

## Tech stack

| Component | Version |
|---|---|
| Python | 3.14 |
| deepagents | 0.7.46 |
| langchain | 1.5.3 |
| langgraph | 1.3.0 |
| langchain-google-genai | 4.6.0 |
| streamlit | 1.68.0 |
| pydantic | 2.14.4 |
| python-dotenv | 1.2.4 |
| pytest | 9.2.0 |
