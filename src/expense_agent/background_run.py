"""Run one question in a background thread and keep its events for the web UI to read.

The worker thread never touches Streamlit: it only appends RunEvents to a RunStore.
The UI reads the store on its own reruns, so the page stays interactive while the
agent works.
"""

import threading
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from expense_agent.runner import RunEvent


@dataclass(frozen=True)
class RunSnapshot:
    """A consistent view of a run: the events after a given index and the run's state."""

    events: list[RunEvent]
    done: bool
    error: Exception | None
    # The worker thread ended without finishing the run (e.g. killed by a BaseException).
    interrupted: bool


class RunStore:
    """Thread-safe record of one question's run, filled by a worker thread."""

    def __init__(self, question: str) -> None:
        self.question = question
        self._lock = threading.Lock()
        self._events: list[RunEvent] = []
        self._done = False
        self._error: Exception | None = None
        self._thread: threading.Thread | None = None

    def append(self, event: RunEvent) -> None:
        with self._lock:
            self._events.append(event)

    def finish(self, error: Exception | None = None) -> None:
        """Mark the run as ended, with the error that stopped it, if any."""
        with self._lock:
            self._error = error
            self._done = True

    def snapshot(self, start: int = 0) -> RunSnapshot:
        """The events from index `start` on, and whether the run has ended.

        When `done` is True, every event of the run is included.
        """
        # Checked before reading `done`: a thread that is no longer alive has already
        # set `done` if it was ever going to, so the two can't disagree.
        thread_ended = self._thread is not None and not self._thread.is_alive()
        with self._lock:
            events, done, error = self._events[start:], self._done, self._error
        return RunSnapshot(events, done, error, interrupted=thread_ended and not done)

    def start(self, run: Callable[[str], Iterable[RunEvent]]) -> None:
        """Run `run(question)` in a daemon thread, storing each event it yields.

        Raises:
            RuntimeError: If the run was already started.
        """
        if self._thread is not None:
            raise RuntimeError("this run was already started")
        self._thread = threading.Thread(
            target=self._work, args=(run,), name="expense-agent-run", daemon=True
        )
        self._thread.start()

    def wait(self, timeout: float | None = None) -> bool:
        """Block until the worker thread ends; True if it has ended."""
        if self._thread is None:
            return False
        self._thread.join(timeout)
        return not self._thread.is_alive()

    def _work(self, run: Callable[[str], Iterable[RunEvent]]) -> None:
        try:
            for event in run(self.question):
                self.append(event)
        except Exception as error:
            # Kept for the UI to report; the traceback stays on error.__traceback__.
            self.finish(error)
        else:
            self.finish()
