"""Ask the travel & expense agent questions and print its plan, tool calls and answer.

With no argument, questions are read from the terminal until "exit", "quit" or Ctrl+C.
With a question as argument, only that question is answered. Every question is a
fresh run: the agent remembers nothing from earlier questions.

Activity inside the policy-researcher subagent is shown with a "[policy-researcher]"
prefix.

Usage:
    .venv\\Scripts\\python.exe run_agent.py
    .venv\\Scripts\\python.exe run_agent.py "Can I claim a taxi from the airport?"
"""

import json
import sys
from pathlib import Path

# src/ layout without an installed package; pytest gets the same via pytest.ini.
sys.path.insert(0, str(Path(__file__).parent / "src"))
# Windows consoles default to a code page that cannot print "₹".
sys.stdout.reconfigure(encoding="utf-8")

from expense_agent.agent import build_agent  # noqa: E402
from expense_agent.answer_guard import REJECTION_PREFIX  # noqa: E402
from expense_agent.runner import (  # noqa: E402
    AllModelsUnavailableError,
    ModelCallLimitError,
    stream_with_fallback,
)
from expense_agent.schemas import ExpenseAnswer  # noqa: E402
from expense_agent.subagents import POLICY_RESEARCHER_NAME  # noqa: E402

PROMPT = "Ask a question (or 'exit'): "
EXIT_WORDS = {"exit", "quit"}
FILE_TOOLS = {"ls", "read_file", "grep", "glob"}
# write_todos is shown via the "todos" update; ExpenseAnswer is rendered at the end.
HIDDEN_TOOLS = {"write_todos", ExpenseAnswer.__name__}
STATUS_ICON = {"pending": "[ ]", "in_progress": "[~]", "completed": "[x]"}
MAIN_PREFIX = "  "
SUBAGENT_PREFIX = f"  [{POLICY_RESEARCHER_NAME}] "


def short(text: str, limit: int = 200) -> str:
    """Collapse text onto one line and truncate it to `limit` characters."""
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit] + " ..."


def print_todos(todos: list[dict]) -> None:
    print("\n  PLAN updated (write_todos):")
    for todo in todos:
        print(f"    {STATUS_ICON.get(todo['status'], '[?]')} {todo['content']}")


def print_message(msg, prefix: str = MAIN_PREFIX) -> None:
    """Print a tool request, a tool result, or model text outside the structured answer.

    Subagent messages use SUBAGENT_PREFIX; a subagent's text-only message is its final
    brief to the main agent.
    """
    in_subagent = prefix == SUBAGENT_PREFIX
    if msg.type == "ai" and msg.tool_calls:
        for call in msg.tool_calls:
            if call["name"] in HIDDEN_TOOLS:
                continue
            label = "FILE" if call["name"] in FILE_TOOLS else "TOOL"
            print(f"\n{prefix}{label} CALL  {call['name']}({json.dumps(call['args'], ensure_ascii=False)})")
    elif msg.type == "tool":
        if msg.text.startswith(REJECTION_PREFIX):
            print(f"\n{prefix}[guard] {short(msg.text, 500)}")
        elif msg.name not in HIDDEN_TOOLS:
            print(f"{prefix}RESULT  {msg.name} -> {short(msg.text, 100 if in_subagent else 200)}")
    elif msg.type == "ai" and msg.text:
        label = "BRIEF" if in_subagent else "MODEL TEXT"
        print(f"\n{prefix}{label}  {short(msg.text, 600)}")


def print_answer(answer: ExpenseAnswer | None) -> None:
    print("\n" + "=" * 70 + "\nFINAL ANSWER\n" + "=" * 70)
    if answer is None:
        print("[!] The model finished without a structured answer.")
    else:
        print(answer.to_markdown())


def print_update(node: str, update, prefix: str = MAIN_PREFIX) -> None:
    """Print one node's stream update: a dict, a list of dicts (several tool Commands) or None."""
    if update is None:
        return
    if isinstance(update, list):
        for item in update:
            print_update(node, item, prefix)
        return
    if "todos" in update:
        print_todos(update["todos"] or [])
    # Middleware nodes (e.g. summarization) can re-emit the whole history; skip them.
    if node in ("model", "tools"):
        for msg in update.get("messages") or []:
            print_message(msg, prefix)


def answer_question(question: str) -> None:
    """Run one question from scratch and print the run as it streams."""
    print(f"\nQUESTION: {question}")

    main_calls = subagent_calls = 0
    try:
        for event in stream_with_fallback(question):
            if event.kind == "attempt":
                print(f"\n>>> Using model: {event.model}")
            elif event.kind == "update":
                # policy-researcher is the only subagent, so any subgraph update is its own.
                prefix = SUBAGENT_PREFIX if event.namespace else MAIN_PREFIX
                for node, update in event.update.items():
                    if node == "model":
                        if event.namespace:
                            subagent_calls += 1
                        else:
                            main_calls += 1
                    print_update(node, update, prefix)
            elif event.kind == "retry":
                print(
                    f"\n[!] {event.model} busy ({event.status_code}), "
                    f"retrying in {event.wait_seconds}s"
                )
            elif event.kind == "fallback":
                if event.next_model:
                    print(
                        f"\n[!] {event.model} unavailable ({event.status_code}), "
                        f"restarting with {event.next_model}"
                    )
                else:
                    print(f"\n[!] {event.model} unavailable ({event.status_code})")
            elif event.kind == "done":
                print_answer(event.answer)
                print(f"\nAnswer produced by: {event.model}")
    except AllModelsUnavailableError as error:
        print(f"\n[!] {error}")
    except ModelCallLimitError as error:
        print(
            f"\n[!] Sorry, I could not finish this answer: {error.model} went round in "
            f"circles and was stopped after {error.calls} model calls. Please try again, "
            "or ask a shorter, more specific question."
        )

    # Counts completed model calls across all attempts, including discarded ones.
    print(
        f"\nModel calls made: {main_calls + subagent_calls} "
        f"(main agent {main_calls}, {POLICY_RESEARCHER_NAME} {subagent_calls}; "
        "free tier: 15/min, 500/day)"
    )


def ask_loop() -> None:
    """Answer questions typed in the terminal until exit, quit or Ctrl+C."""
    while True:
        try:
            question = input(f"\n{PROMPT}").strip()
        except (KeyboardInterrupt, EOFError):
            print()
            return
        if not question:
            continue
        if question.casefold() in EXIT_WORDS:
            return
        try:
            answer_question(question)
        except KeyboardInterrupt:
            print("\n[!] Interrupted.")
            return


def main() -> None:
    # Building the graph makes no API calls; it is only inspected here.
    print("Graph nodes:", ", ".join(build_agent().get_graph().nodes))
    if len(sys.argv) > 1:
        answer_question(" ".join(sys.argv[1:]))
    else:
        ask_loop()


if __name__ == "__main__":
    main()
