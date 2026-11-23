"""Tests for the heap-based discrete-event engine."""

import pytest

from capnet.engine import Engine


def test_events_run_in_time_order():
    eng, log = Engine(), []
    for t in (30.0, 10.0, 20.0):
        eng.schedule(t, log.append, t)
    eng.run()
    assert log == [10.0, 20.0, 30.0]
    assert eng.now == 30.0
    assert eng.events_processed == 3


def test_simultaneous_events_are_fifo():
    eng, log = Engine(), []
    for name in "abcde":
        eng.schedule(5.0, log.append, name)
    eng.run()
    assert log == list("abcde")


def test_callback_can_schedule_new_events():
    eng, log = Engine(), []

    def tick(n: int) -> None:
        log.append((eng.now, n))
        if n < 3:
            eng.schedule(1.5, tick, n + 1)

    eng.schedule(0.0, tick, 0)
    eng.run()
    assert log == [(0.0, 0), (1.5, 1), (3.0, 2), (4.5, 3)]


def test_run_until_stops_and_resumes():
    eng, log = Engine(), []
    for t in (1.0, 5.0, 10.0):
        eng.schedule(t, log.append, t)
    eng.run(until_ms=5.0)  # events at exactly until_ms still run
    assert log == [1.0, 5.0]
    assert eng.now == 5.0
    assert eng.pending == 1

    eng.run(until_ms=7.0)  # nothing to do, clock still advances
    assert eng.now == 7.0

    eng.run()
    assert log == [1.0, 5.0, 10.0]


def test_cancel():
    eng, log = Engine(), []
    keep = eng.schedule(1.0, log.append, "keep")
    drop = eng.schedule(2.0, log.append, "drop")
    eng.cancel(drop)
    assert eng.pending == 1
    eng.run()
    assert log == ["keep"]
    assert eng.events_processed == 1
    eng.cancel(keep)  # already ran: no-op
    eng.cancel(drop)  # already cancelled: no-op
    assert eng.pending == 0


def test_schedule_at_absolute_time():
    eng, log = Engine(), []
    eng.schedule(2.0, lambda: eng.schedule_at(7.0, log.append, eng.now))
    eng.run()
    assert log == [2.0]
    assert eng.now == 7.0


def test_rejects_negative_delay_and_past_time():
    eng = Engine()
    eng.schedule(5.0, lambda: None)
    eng.run()
    with pytest.raises(ValueError):
        eng.schedule(-1.0, lambda: None)
    with pytest.raises(ValueError):
        eng.schedule_at(4.0, lambda: None)


def test_deterministic_replay():
    def trace() -> list[int]:
        eng, log = Engine(), []
        for i in range(100):
            eng.schedule((i * 37) % 11 * 0.5, log.append, i)
        eng.run()
        return log

    assert trace() == trace()
