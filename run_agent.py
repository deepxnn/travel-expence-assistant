"""Ask the travel & expense agent a question and print its plan, tool calls and answer.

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
from expense_agent.runner import AllModelsUnavailableError, stream_with_fallback  # noqa: E402
from expense_agent.schemas import ExpenseAnswer  # noqa: E402

DEFAULT_QUESTION = (
    "I am travelling from Coimbatore to Chennai for three days. My hotel costs ₹5,500 per "
    "night, and I have lost one of my food bills. Can I claim all my expenses?"
)
FILE_TOOLS = {"ls", "read_file", "grep", "glob"}
# write_todos is shown via the "todos" update; ExpenseAnswer is rendered at the end.
HIDDEN_TOOLS = {"write_todos", ExpenseAnswer.__name__}
STATUS_ICON = {"pending": "[ ]", "in_progress": "[~]", "completed": "[x]"}


def short(text: str, limit: int = 200) -> str:
    """Collapse text onto one line and truncate it to `limit` characters."""
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit] + " ..."


def print_todos(todos: list[dict]) -> None:
    print("\n  PLAN updated (write_todos):")
    for todo in todos:
        print(f"    {STATUS_ICON.get(todo['status'], '[?]')} {todo['content']}")


def print_message(msg) -> None:
    """Print a tool request, a tool result, or model text outside the structured answer."""
    if msg.type == "ai" and msg.tool_calls:
        for call in msg.tool_calls:
            if call["name"] in HIDDEN_TOOLS:
                continue
            label = "FILE" if call["name"] in FILE_TOOLS else "TOOL"
            print(f"\n  {label} CALL  {call['name']}({json.dumps(call['args'], ensure_ascii=False)})")
    elif msg.type == "tool":
        if msg.text.startswith(REJECTION_PREFIX):
            print(f"\n  [guard] {short(msg.text, 500)}")
        elif msg.name not in HIDDEN_TOOLS:
            print(f"  RESULT  {msg.name} -> {short(msg.text)}")
    elif msg.type == "ai" and msg.text:
        print(f"\n  MODEL TEXT  {short(msg.text, 500)}")


def print_answer(answer: ExpenseAnswer | None) -> None:
    print("\n" + "=" * 70 + "\nFINAL ANSWER\n" + "=" * 70)
    if answer is None:
        print("[!] The model finished without a structured answer.")
    else:
        print(answer.to_markdown())


def print_update(node: str, update) -> None:
    """Print one node's stream update: a dict, a list of dicts (several tool Commands) or None."""
    if update is None:
        return
    if isinstance(update, list):
        for item in update:
            print_update(node, item)
        return
    if "todos" in update:
        print_todos(update["todos"] or [])
    # Middleware nodes (e.g. summarization) can re-emit the whole history; skip them.
    if node in ("model", "tools"):
        for msg in update.get("messages") or []:
            print_message(msg)


def main() -> None:
    question = " ".join(sys.argv[1:]) or DEFAULT_QUESTION

    # Building the graph makes no API calls; it is only inspected here.
    print("Graph nodes:", ", ".join(build_agent().get_graph().nodes))
    print(f"\nQUESTION: {question}")

    model_calls = 0
    try:
        for event in stream_with_fallback(question):
            if event.kind == "attempt":
                print(f"\n>>> Using model: {event.model}")
            elif event.kind == "update":
                for node, update in event.update.items():
                    if node == "model":
                        model_calls += 1
                    print_update(node, update)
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

    # Counts completed model calls across all attempts, including discarded ones.
    print(f"\nModel calls made: {model_calls} (free tier: 15/min, 500/day)")


if __name__ == "__main__":
    main()
