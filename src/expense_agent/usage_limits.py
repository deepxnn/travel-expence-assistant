"""Question limits that keep the shared Gemini free-tier quota from being drained.

Two limits apply: per browser session, and app-wide per day. The daily count resets at
midnight Pacific time, when the Gemini API's daily quota resets.

The daily count lives in memory, so it also resets when the app process restarts
(e.g. when Streamlit Community Cloud wakes a sleeping app).
"""

import threading
from collections.abc import Callable
from datetime import date, datetime
from zoneinfo import ZoneInfo

PACIFIC = ZoneInfo("America/Los_Angeles")


def pacific_today() -> date:
    return datetime.now(PACIFIC).date()


class DailyQuota:
    """App-wide count of questions asked today (Pacific time), shared by all sessions.

    Thread-safe: every browser session runs in its own thread.
    """

    def __init__(self, limit: int, today: Callable[[], date] = pacific_today) -> None:
        self.limit = limit
        self._today = today
        self._lock = threading.Lock()
        self._day = today()
        self._used = 0

    def try_take(self) -> bool:
        """Count one question if today's limit allows it; False if the limit is reached."""
        with self._lock:
            self._start_new_day_if_needed()
            if self._used >= self.limit:
                return False
            self._used += 1
            return True

    def remaining(self) -> int:
        with self._lock:
            self._start_new_day_if_needed()
            return self.limit - self._used

    def _start_new_day_if_needed(self) -> None:
        today = self._today()
        if today != self._day:
            self._day, self._used = today, 0


def check_question_allowed(session_used: int, session_limit: int, daily: DailyQuota) -> str | None:
    """None if a new question may run, counting it against `daily`; otherwise the reason.

    The session limit is checked first, so a session that is out of questions does not
    use up the daily quota.
    """
    if session_used >= session_limit:
        return (
            f"This session has reached its limit of {session_limit} questions, which keeps "
            "the shared AI quota available for everyone. Please come back later."
        )
    if not daily.try_take():
        return (
            f"The assistant has answered its {daily.limit} questions for today, a limit "
            "shared by all users. It resets at midnight Pacific time."
        )
    return None
