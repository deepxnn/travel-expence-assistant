"""Run the evaluation cases against the real agent and write a markdown report.

This calls Gemini and uses the API quota, so it is not part of the pytest suite. Cases
run one after another with a pause in between to stay under the per-minute rate limit.
If every model is unavailable, the run stops and the report covers the cases that ran.

Usage:
    .venv\\Scripts\\python.exe evals\\run_evals.py
    .venv\\Scripts\\python.exe evals\\run_evals.py --case jaipur_l1
"""

import argparse
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

EVALS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVALS_DIR.parent / "src"))
# Windows consoles default to a code page that cannot print "₹".
sys.stdout.reconfigure(encoding="utf-8")

from cases import CASES  # noqa: E402
from checks import CheckResult, EvalCase, RunRecord  # noqa: E402
from expense_agent.runner import (  # noqa: E402
    AllModelsUnavailableError,
    ModelCallLimitError,
    stream_with_fallback,
)

PAUSE_BETWEEN_CASES_SECONDS = 60
REPORTS_DIR = EVALS_DIR / "reports"

PASS, FAIL, ERROR, UNAVAILABLE = "PASS", "FAIL", "ERROR", "UNAVAILABLE"


@dataclass
class CaseOutcome:
    case: EvalCase
    status: str = ERROR
    model: str | None = None
    model_calls: int = 0
    results: list[CheckResult] = field(default_factory=list)
    answer_markdown: str | None = None
    error: str | None = None
    # One line per model attempt, e.g. "gemini-x: 12 calls, fell back (429)".
    attempts: list[str] = field(default_factory=list)
    # Main-agent tool calls of the last attempt, in order.
    trace: str = ""
    briefs: list[str] = field(default_factory=list)

    @property
    def label(self) -> str:
        if self.case.manual_review and self.status in (PASS, FAIL):
            return f"{self.status} (manual review)"
        return self.status

    @property
    def passed_count(self) -> str:
        return f"{sum(r.passed for r in self.results)}/{len(self.case.checks)}"


def run_case(case: EvalCase) -> CaseOutcome:
    """Run one question from scratch and score its checks."""
    outcome = CaseOutcome(case)
    record = RunRecord()
    attempt_model, attempt_calls = None, 0

    def end_attempt(how: str) -> None:
        outcome.attempts.append(f"{attempt_model}: {attempt_calls} model calls, {how}")
        outcome.trace = record.trace()
        outcome.briefs = record.briefs()

    try:
        for event in stream_with_fallback(case.question):
            if event.kind == "attempt":
                # A fallback restarts the run from scratch, so earlier calls do not count.
                record = RunRecord()
                attempt_model, attempt_calls = event.model, 0
                print(f"  model: {event.model}")
            elif event.kind == "update":
                for node, update in event.update.items():
                    if node == "model":
                        outcome.model_calls += 1
                        attempt_calls += 1
                    # Only the main agent's model and tool nodes: middleware nodes can
                    # re-emit the whole history, and subagent calls are not scored.
                    if not event.namespace and node in ("model", "tools"):
                        record.add_update(update)
            elif event.kind == "retry":
                print(f"  [!] {event.model} busy ({event.status_code}), retrying in {event.wait_seconds}s")
            elif event.kind == "fallback":
                print(f"  [!] {event.model} unavailable ({event.status_code})")
                end_attempt(f"failed with {event.status_code}")
            elif event.kind == "done":
                outcome.model = event.model
                record.answer = event.answer
                end_attempt("finished")
    except AllModelsUnavailableError as error:
        outcome.status, outcome.error = UNAVAILABLE, str(error)
        return outcome
    except ModelCallLimitError as error:
        end_attempt("stopped by the model-call limit")
        outcome.model = error.model
        outcome.status, outcome.error = FAIL, str(error)
        return outcome
    except Exception as error:
        # Record and move on: one broken case should not lose the rest of the run.
        end_attempt(f"crashed ({type(error).__name__})")
        outcome.status, outcome.error = ERROR, f"{type(error).__name__}: {error}"
        return outcome

    outcome.results = [check.evaluate(record) for check in case.checks]
    outcome.status = PASS if all(r.passed for r in outcome.results) else FAIL
    outcome.answer_markdown = record.answer.to_markdown() if record.answer else None
    return outcome


def print_outcome(outcome: CaseOutcome) -> None:
    for result in outcome.results:
        detail = f"  ({result.detail})" if result.detail else ""
        print(f"  [{'PASS' if result.passed else 'FAIL'}] {result.description}{detail}")
    if outcome.error:
        print(f"  [!] {outcome.error}")
    for attempt in outcome.attempts:
        print(f"  attempt: {attempt}")
    print(f"  tool calls: {outcome.trace or '-'}")
    print(f"  => {outcome.label}  model: {outcome.model or '-'}  model calls: {outcome.model_calls}")


def write_report(selected: list[EvalCase], outcomes: list[CaseOutcome], stop_reason: str | None) -> Path:
    """Write the markdown report and return its path."""
    started = datetime.now()
    ran = {o.case.id for o in outcomes}
    not_run = [c.id for c in selected if c.id not in ran]

    lines = [f"# Evaluation report, {started:%Y-%m-%d %H:%M:%S}", ""]
    passed = sum(o.status == PASS for o in outcomes)
    lines.append(f"Cases run: {len(outcomes)} of {len(selected)}. Passed: {passed}.")
    if stop_reason:
        lines.append(f"Stopped early: {stop_reason}.")
    if not_run:
        lines.append(f"Not run: {', '.join(not_run)}.")
    lines += [
        "",
        "| Case | Result | Checks passed | Model | Model calls |",
        "|---|---|---|---|---|",
    ]
    lines += [
        f"| {o.case.id} | {o.label} | {o.passed_count} | {o.model or '-'} | {o.model_calls} |"
        for o in outcomes
    ]

    for o in outcomes:
        lines += ["", f"## {o.case.id}: {o.label}", "", f"**Question:** {o.case.question}", ""]
        lines.append(f"Model: {o.model or '-'}. Model calls: {o.model_calls}.")
        if o.attempts:
            lines += ["", "Attempts:", *[f"- {attempt}" for attempt in o.attempts]]
        if o.trace:
            lines += ["", f"Main-agent tool calls (last attempt): {o.trace}"]
        if o.case.manual_review:
            lines += ["", "**Manual review:** the checks only confirm the citation; read the answer."]
        if o.error:
            lines += ["", f"**Error:** {o.error}"]
        if o.results:
            lines += ["", "| Check | Result | Detail |", "|---|---|---|"]
            lines += [
                f"| `{r.description}` | {'PASS' if r.passed else 'FAIL'} | {r.detail} |"
                for r in o.results
            ]
        if o.answer_markdown:
            # Demote the answer's "##" headings so they nest under the case heading.
            answer = "\n".join(
                f"##{line}" if line.startswith("## ") else line
                for line in o.answer_markdown.splitlines()
            )
            lines += ["", "<details><summary>Final answer</summary>", "", answer, "", "</details>"]
        for number, brief in enumerate(o.briefs, start=1):
            # A code block keeps the brief's own headings and bullets from being rendered.
            lines += [
                "", f"<details><summary>Policy-researcher brief {number}</summary>", "",
                "```text", brief, "```", "", "</details>",
            ]

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORTS_DIR / f"{started:%Y%m%d-%H%M%S}.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the expense agent evaluation cases.")
    parser.add_argument("--case", help="Run only the case with this id.")
    args = parser.parse_args()
    if args.case and args.case not in {c.id for c in CASES}:
        parser.error(f"unknown case '{args.case}'. Cases: {', '.join(c.id for c in CASES)}")
    return args


def main() -> None:
    args = parse_args()
    selected = [c for c in CASES if not args.case or c.id == args.case]
    outcomes: list[CaseOutcome] = []
    stop_reason = None

    try:
        for index, case in enumerate(selected):
            if index:
                print(f"\nWaiting {PAUSE_BETWEEN_CASES_SECONDS}s (rate limit) ...")
                time.sleep(PAUSE_BETWEEN_CASES_SECONDS)
            print(f"\n[{index + 1}/{len(selected)}] {case.id}: {case.question}")
            outcome = run_case(case)
            outcomes.append(outcome)
            print_outcome(outcome)
            if outcome.status == UNAVAILABLE:
                stop_reason = "all models unavailable"
                break
    except KeyboardInterrupt:
        stop_reason = "interrupted with Ctrl+C"

    path = write_report(selected, outcomes, stop_reason)
    passed = sum(o.status == PASS for o in outcomes)
    print(f"\n{passed}/{len(outcomes)} case(s) passed ({len(selected)} selected).")
    if stop_reason:
        print(f"Stopped early: {stop_reason}.")
    print(f"Report: {path}")


if __name__ == "__main__":
    main()
