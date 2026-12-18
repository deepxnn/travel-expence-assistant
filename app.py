"""Streamlit web UI for the travel & expense assistant.

Each question is a fresh agent run; earlier questions and answers stay on the page for
the browser session only.

Nothing is cached across reruns (no st.cache_resource): every question builds a new
agent, so with runOnSave (.streamlit/config.toml) a saved change to app.py or any
src/expense_agent module applies to the next question without a restart.

Usage:
    .venv\\Scripts\\streamlit.exe run app.py
"""

import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import streamlit as st

# src/ layout without an installed package; pytest gets the same via pytest.ini.
# Streamlit re-executes this file on every rerun, so add the path only once.
SRC_DIR = str(Path(__file__).parent / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from expense_agent.policy_lookup import list_policy_documents  # noqa: E402
from expense_agent.run_trace import RunTrace, friendly_error  # noqa: E402
from expense_agent.runner import (  # noqa: E402
    AllModelsUnavailableError,
    ModelCallLimitError,
    model_chain,
    stream_with_fallback,
)

TODO_ICON = {"completed": "✅", "in_progress": "⏳", "pending": "⬜"}

logger = logging.getLogger(__name__)


@dataclass
class Turn:
    question: str
    trace: RunTrace
    error: str | None


def render_sidebar() -> None:
    with st.sidebar:
        st.header("About")
        st.markdown(
            "Answers questions about travel policy, hotel and food limits, reimbursement, "
            "missing bills, approvals and exceptions, using these policies:"
        )
        st.markdown(
            "\n".join(f"- **{doc.document_id}**: {doc.title}" for doc in list_policy_documents())
        )
        st.markdown(
            "Amounts are calculated by tested code, not by the AI model. The model reads the "
            "policies and decides which calculations to run."
        )
        st.header("Models")
        st.caption("Tried in this order; the next one is used if a model is unavailable.")
        st.markdown("\n".join(f"{n}. `{name}`" for n, name in enumerate(model_chain(), start=1)))


def run_question(question: str) -> Turn:
    """Run the agent on `question`, showing live progress in a status box."""
    trace = RunTrace()
    with st.status("Working on your question ...", expanded=True) as status:
        try:
            for event in stream_with_fallback(question):
                for line in trace.add(event):
                    status.write(line)
                    status.update(label=line)
        except Exception as error:
            # Expected failures need no traceback; anything else is logged for the developer.
            if not isinstance(error, (AllModelsUnavailableError, ModelCallLimitError)):
                logger.exception("Agent run failed")
            status.update(label="Could not finish the answer", state="error", expanded=False)
            return Turn(question, trace, friendly_error(error))
        status.update(
            label=f"Done ({trace.model_calls} model calls)", state="complete", expanded=False
        )
    return Turn(question, trace, None)


def render_reply(turn: Turn) -> None:
    """Show the answer (or error) and how it was worked out."""
    if turn.error:
        st.error(turn.error)
    elif turn.trace.answer is None:
        st.warning("The model finished without a structured answer. Please try again.")
    else:
        st.markdown(turn.trace.answer.to_markdown())
    if turn.trace.model:
        render_working(turn.trace)


def render_working(trace: RunTrace) -> None:
    with st.expander("How I worked it out"):
        st.markdown(f"**Model used:** `{trace.model}`  \n**Model calls:** {trace.model_calls}")

        st.markdown("**Plan**")
        if trace.todos:
            st.markdown(
                "\n".join(
                    f"- {TODO_ICON.get(todo.get('status'), '•')} {todo.get('content', '')}"
                    for todo in trace.todos
                )
            )
        else:
            st.caption("No plan was written.")

        st.markdown("**Policy research**")
        if trace.documents_read:
            st.markdown("\n".join(f"- {line}" for line in trace.documents_read))
        else:
            st.caption("No policy documents were read.")
        for number, brief in enumerate(trace.briefs, start=1):
            label = "Policy-researcher brief" + (f" {number}" if len(trace.briefs) > 1 else "")
            with st.expander(label):
                st.markdown(brief)

        st.markdown("**Lookups and calculations**")
        if not trace.calculator_calls:
            st.caption("No calculator tools were called.")
        for number, call in enumerate(trace.calculator_calls, start=1):
            st.markdown(f"{number}. `{call.name}`")
            st.code(json.dumps(call.args, ensure_ascii=False, indent=2), language="json")
            st.code(call.result if call.result is not None else "(no result)", language=None)


def main() -> None:
    st.set_page_config(page_title="Travel & Expense Assistant")
    st.title("Travel & Expense Assistant")
    st.caption("Almost Done Technologies Pvt. Ltd.: answers from the company's travel and expense policies")
    render_sidebar()

    turns: list[Turn] = st.session_state.setdefault("turns", [])
    for turn in turns:
        with st.chat_message("user"):
            st.markdown(turn.question)
        with st.chat_message("assistant"):
            render_reply(turn)

    if question := st.chat_input("Ask about travel, limits, claims or approvals"):
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            turn = run_question(question)
            render_reply(turn)
        turns.append(turn)


if __name__ == "__main__":
    main()
