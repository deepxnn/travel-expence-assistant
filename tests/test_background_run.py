"""Tests for RunStore: thread-safe event storage, done flag and error capture (no model calls)."""

import threading

import pytest

from expense_agent.background_run import RunStore
from expense_agent.runner import RunEvent

TIMEOUT = 5


def events(count: int) -> list[RunEvent]:
    return [RunEvent("attempt", f"model-{n}") for n in range(count)]


def test_snapshot_returns_events_from_the_given_index():
    store = RunStore("question")
    first, second, third = events(3)
    for event in (first, second, third):
        store.append(event)

    assert store.snapshot().events == [first, second, third]
    assert store.snapshot(2).events == [third]
    assert store.snapshot(3).events == []
    assert not store.snapshot().done


def test_finished_run_has_all_events_and_no_error():
    store = RunStore("question")
    produced = events(3)
    store.start(lambda question: iter(produced))

    assert store.wait(TIMEOUT)
    snapshot = store.snapshot()
    assert snapshot.events == produced
    assert snapshot.done and snapshot.error is None and not snapshot.interrupted


def test_run_receives_the_question():
    store = RunStore("Can I claim a taxi?")
    seen = []
    store.start(lambda question: seen.append(question) or [])
    store.wait(TIMEOUT)
    assert seen == ["Can I claim a taxi?"]


def test_error_is_captured_with_the_events_before_it():
    def failing(question):
        yield RunEvent("attempt", "model")
        raise ValueError("boom")

    store = RunStore("question")
    store.start(failing)
    store.wait(TIMEOUT)

    snapshot = store.snapshot()
    assert snapshot.done and not snapshot.interrupted
    assert isinstance(snapshot.error, ValueError)
    assert [e.model for e in snapshot.events] == ["model"]


def test_running_run_is_not_done_until_it_finishes():
    gate = threading.Event()
    first, second = events(2)

    def gated(question):
        yield first
        gate.wait(TIMEOUT)
        yield second

    store = RunStore("question")
    store.start(gated)
    while not store.snapshot().events:
        threading.Event().wait(0.01)

    running = store.snapshot()
    assert running.events == [first]
    assert not running.done and not running.interrupted

    gate.set()
    store.wait(TIMEOUT)
    assert store.snapshot(1).events == [second]
    assert store.snapshot().done


def test_thread_that_ends_without_finishing_is_interrupted():
    store = RunStore("question")
    # Stands in for a worker killed by a BaseException before it could call finish().
    dead = threading.Thread(target=lambda: None)
    dead.start()
    dead.join()
    store._thread = dead

    snapshot = store.snapshot()
    assert snapshot.interrupted and not snapshot.done


def test_run_can_only_be_started_once():
    store = RunStore("question")
    store.start(lambda question: [])
    with pytest.raises(RuntimeError):
        store.start(lambda question: [])


def test_wait_before_start_returns_false():
    assert RunStore("question").wait(0) is False


def test_concurrent_appends_and_reads_lose_nothing():
    store = RunStore("question")
    writers, per_writer = 8, 500
    lengths: list[int] = []

    def write():
        for event in events(per_writer):
            store.append(event)

    def read():
        for _ in range(200):
            lengths.append(len(store.snapshot().events))

    threads = [threading.Thread(target=write) for _ in range(writers)]
    threads.append(threading.Thread(target=read))
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(TIMEOUT)

    assert len(store.snapshot().events) == writers * per_writer
    assert lengths == sorted(lengths)  # a reader never sees events disappear
