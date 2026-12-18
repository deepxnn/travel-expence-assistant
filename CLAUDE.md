# Employee Travel & Expense Assistant

## Project
A Deep Agents-based assistant that answers employee questions about travel policy,
food/accommodation limits, reimbursement, approval hierarchy and exceptions, using a
knowledge base of markdown policy docs. It must look through several documents, work out
eligible amounts, find exceptions and explain approvals.

Sample query:
> "I am travelling from Coimbatore to Chennai for three days. My hotel costs ₹5,500 per
> night, and I have lost one of my food bills. Can I claim all my expenses?"

Comments: write code for a developer reading it on GitHub. Prefer clear names and
docstrings over comments. Add a comment only when the WHY is not obvious from the code
(a non-obvious decision, a policy rule, a workaround). No tutorial-style or
step-by-step comments, no comments that restate what the code does.

## Environment
- Windows, PowerShell, Python 3.14, venv in `.venv`. Never edit anything inside `.venv`.
- Run scripts with `.venv\Scripts\python.exe`.
- Pinned versions: `deepagents==0.7.46`, `langchain==1.5.3`, `langgraph==1.3.0`,
  `langchain-google-genai==4.6.0`, `python-dotenv==1.2.4`, `pydantic==2.14.4`.
  - Never change versions without asking.
  - Ask before adding any new library, then pin it in `requirements.txt`.
- `.env` holds `GOOGLE_API_KEY` and `GEMINI_MODEL` (`gemini-4-hydrogen`).
  - NEVER read, print, log or commit `.env` or the key.
  - Load config with `python-dotenv` (`load_dotenv()`).
- Model:
  ```python
  init_chat_model(os.environ["GEMINI_MODEL"], model_provider="google_genai")
  ```

## API rules (LangChain v1 only)
- `from langchain.tools import tool`
- `from langchain.messages import HumanMessage, AIMessage, ToolMessage, SystemMessage`
- `from langchain.agents import create_agent`
- `from deepagents import create_deep_agent`
- Read message text with `.text`, not `.content`.
- Never use `AgentExecutor`, `initialize_agent`, `LLMChain`, `langchain.schema` or old
  `langchain_community` imports.
- If unsure about an API, read the installed source in `.venv/Lib/site-packages`. Don't guess.

## Structure
- `app.py`: Streamlit web UI; `run_agent.py`: CLI
- `knowledge_base/`: 5 policy `.md` files
- `src/expense_agent/`: the agent code
- `tests/`: unit tests (no model calls); `evals/`: eval cases run against the real model

## Workflow
- Keep each change small and limited to the current step.
- Do not run any terminal commands or scripts yourself. Only write and edit code.
- The user runs everything in their own terminal and shares the output.
