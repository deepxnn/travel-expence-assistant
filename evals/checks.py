"""Check types for the evaluation cases, and the record of one run they are scored on.

Checks look at the main agent's tool calls first: their arguments and results are
structured, so they are more reliable than parsing the answer text. A few checks look
at the structured ExpenseAnswer for things only the answer holds (approvers, citations).
"""

import json
from dataclasses import dataclass, field
from typing import Any, Literal

from expense_agent.answer_guard import REJECTION_PREFIX
from expense_agent.schemas import ExpenseAnswer

# ToolStrategy's reply when it accepts a structured answer (no tool_message_content set).
_ANSWER_ACCEPTED_PREFIX = "Returning structured response"


@dataclass
class ToolCall:
    name: str
    args: dict
    result: dict | None = None
    failed: bool = False
    # "pending", "ok" or "error"; for ExpenseAnswer: "accepted", "guard" or "invalid".
    status: str = "pending"
    text: str = ""


@dataclass
class RunRecord:
    """The main agent's tool calls and final answer from one run."""

    tool_calls: list[ToolCall] = field(default_factory=list)
    answer: ExpenseAnswer | None = None
    _by_id: dict[str, ToolCall] = field(default_factory=dict, repr=False)

    def add_update(self, update) -> None:
        """Record the messages of one "model" or "tools" node update."""
        if update is None:
            return
        if isinstance(update, list):
            for item in update:
                self.add_update(item)
            return
        for msg in update.get("messages") or []:
            if msg.type == "ai":
                for call in msg.tool_calls:
                    tool_call = ToolCall(call["name"], call["args"])
                    self._by_id[call["id"]] = tool_call
                    self.tool_calls.append(tool_call)
            elif msg.type == "tool" and msg.tool_call_id in self._by_id:
                tool_call = self._by_id[msg.tool_call_id]
                tool_call.result = _parse_result(msg)
                tool_call.failed = tool_call.result is None
                tool_call.status = _status(tool_call, msg)
                tool_call.text = msg.text

    def briefs(self) -> list[str]:
        """The policy-researcher briefs returned to the main agent, in order."""
        return [c.text for c in self.tool_calls if c.name == "task" and c.status == "ok"]

    def trace(self) -> str:
        """The tool calls in order, with repeats collapsed, e.g. "task, ExpenseAnswer[invalid] x3"."""
        steps: list[list] = []
        for call in self.tool_calls:
            label = call.name if call.status in ("ok", "accepted") else f"{call.name}[{call.status}]"
            if steps and steps[-1][0] == label:
                steps[-1][1] += 1
            else:
                steps.append([label, 1])
        return ", ".join(label if n == 1 else f"{label} x{n}" for label, n in steps) or "none"

    def successful_calls(self, tool: str) -> list[ToolCall]:
        return [c for c in self.tool_calls if c.name == tool and c.result is not None]

    def failed_count(self, tool: str) -> int:
        return sum(1 for c in self.tool_calls if c.name == tool and c.failed)


def _status(call: ToolCall, msg) -> str:
    if call.name == ExpenseAnswer.__name__:
        if msg.text.startswith(_ANSWER_ACCEPTED_PREFIX):
            return "accepted"
        return "guard" if msg.text.startswith(REJECTION_PREFIX) else "invalid"
    if msg.status == "error" or msg.text.startswith("Error:"):
        return "error"
    # Calculators report bad input as {"error": ...}; task and write_todos reply in plain text.
    try:
        content = json.loads(msg.text)
    except (json.JSONDecodeError, TypeError):
        return "ok"
    return "error" if isinstance(content, dict) and "error" in content else "ok"


def _parse_result(msg) -> dict | None:
    """The tool's result dict, or None for an error or a non-JSON result."""
    if msg.status == "error":
        return None
    try:
        content = json.loads(msg.text)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(content, dict) or "error" in content:
        return None
    return content


@dataclass
class CheckResult:
    description: str
    passed: bool
    detail: str = ""


def _same(value: Any, expected: Any) -> bool:
    if isinstance(value, str) and isinstance(expected, str):
        return value.strip().casefold() == expected.strip().casefold()
    return value == expected


@dataclass(frozen=True)
class ToolCheck:
    """Passes if at least one successful call of `tool` matches.

    source: "result" checks the dict the tool returned, "args" the arguments the
        model passed to it.
    match: "equals" (strings compared case-insensitively), "contains" (a list value has
        an entry containing `expected`), or "length" (a list value has `expected` items).
    """

    tool: str
    field: str
    expected: Any
    source: Literal["result", "args"] = "result"
    match: Literal["equals", "contains", "length"] = "equals"

    def describe(self) -> str:
        where = f"{self.tool}({self.field}=...)" if self.source == "args" else f"{self.tool} -> {self.field}"
        operator = {"equals": "==", "contains": "contains", "length": "has length"}[self.match]
        return f"{where} {operator} {self.expected!r}"

    def _matches(self, value: Any) -> bool:
        if self.match == "equals":
            return _same(value, self.expected)
        if not isinstance(value, list):
            return False
        if self.match == "length":
            return len(value) == self.expected
        return any(str(self.expected).casefold() in str(item).casefold() for item in value)

    def evaluate(self, run: RunRecord) -> CheckResult:
        calls = run.successful_calls(self.tool)
        if not calls:
            failed = run.failed_count(self.tool)
            detail = f"{failed} call(s), all returned errors" if failed else "not called"
            return CheckResult(self.describe(), False, detail)

        values = [
            (call.args if self.source == "args" else call.result).get(self.field, "<missing>")
            for call in calls
        ]
        if any(self._matches(value) for value in values):
            return CheckResult(self.describe(), True)
        seen = "; ".join(json.dumps(v, ensure_ascii=False) for v in values)
        return CheckResult(self.describe(), False, f"got {seen}")


@dataclass(frozen=True)
class AnswerCheck:
    """Passes if the structured answer contains `phrase`, case-insensitively.

    field: an ExpenseAnswer field to search (e.g. "approval"), or None for the whole
        rendered answer.
    absent: invert the check: pass only if the phrase does NOT appear.
    """

    phrase: str
    field: str | None = None
    absent: bool = False

    def describe(self) -> str:
        where = f"answer.{self.field}" if self.field else "answer"
        verb = "does not mention" if self.absent else "mentions"
        return f"{where} {verb} {self.phrase!r}"

    def evaluate(self, run: RunRecord) -> CheckResult:
        if run.answer is None:
            return CheckResult(self.describe(), False, "no structured answer")
        if self.field:
            value = getattr(run.answer, self.field)
            text = value if isinstance(value, str) else json.dumps(
                [v.model_dump() if hasattr(v, "model_dump") else v for v in value],
                ensure_ascii=False,
            )
        else:
            text = run.answer.to_markdown()
        found = self.phrase.casefold() in text.casefold()
        if found != self.absent:
            return CheckResult(self.describe(), True)
        return CheckResult(self.describe(), False, "phrase found" if found else "phrase not found")


Check = ToolCheck | AnswerCheck


@dataclass(frozen=True)
class EvalCase:
    """One question and the checks its run must pass.

    manual_review: the checks only cover the basics; a person should read the answer.
    """

    id: str
    question: str
    checks: tuple[Check, ...]
    manual_review: bool = False
