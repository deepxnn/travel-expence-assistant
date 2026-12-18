"""Tests for the per-session and daily question limits (a fake clock; no waiting)."""

import threading
from datetime import date

from expense_agent.usage_limits import DailyQuota, check_question_allowed

DAY_1, DAY_2 = date(2026, 12, 18), date(2026, 12, 19)


class FakeDay:
    def __init__(self, day: date) -> None:
        self.day = day

    def __call__(self) -> date:
        return self.day


def test_daily_quota_allows_up_to_the_limit():
    quota = DailyQuota(2, today=FakeDay(DAY_1))
    assert quota.try_take() and quota.try_take()
    assert not quota.try_take()
    assert quota.remaining() == 0


def test_daily_quota_resets_on_a_new_pacific_day():
    clock = FakeDay(DAY_1)
    quota = DailyQuota(1, today=clock)
    assert quota.try_take()
    assert not quota.try_take()

    clock.day = DAY_2
    assert quota.remaining() == 1
    assert quota.try_take()


def test_daily_quota_never_exceeds_its_limit_under_concurrency():
    quota = DailyQuota(50, today=FakeDay(DAY_1))
    granted: list[bool] = []
    lock = threading.Lock()

    def ask():
        for _ in range(20):
            result = quota.try_take()
            with lock:
                granted.append(result)

    threads = [threading.Thread(target=ask) for _ in range(10)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert granted.count(True) == 50
    assert quota.remaining() == 0


def test_question_allowed_counts_it_against_the_daily_quota():
    quota = DailyQuota(5, today=FakeDay(DAY_1))
    assert check_question_allowed(session_used=0, session_limit=10, daily=quota) is None
    assert quota.remaining() == 4


def test_session_limit_blocks_without_using_the_daily_quota():
    quota = DailyQuota(5, today=FakeDay(DAY_1))
    message = check_question_allowed(session_used=10, session_limit=10, daily=quota)
    assert message is not None and "limit of 10 questions" in message
    assert quota.remaining() == 5


def test_daily_limit_message_mentions_the_pacific_reset():
    quota = DailyQuota(1, today=FakeDay(DAY_1))
    quota.try_take()
    message = check_question_allowed(session_used=0, session_limit=10, daily=quota)
    assert message is not None
    assert "1 questions for today" in message and "midnight Pacific" in message
