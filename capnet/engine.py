"""Minimal discrete-event simulation engine built on a binary heap.

Each pending event is a tuple ``(time_ms, seq, callback, args)``. ``seq`` is a
monotonically increasing counter: it breaks ties between events scheduled for
the same instant (they run in the order they were scheduled), which makes the
simulation deterministic and means callbacks never have to be comparable.

Cancellation is lazy: a cancelled event stays in the heap and is skipped when
it reaches the top. This keeps ``cancel`` O(1).
"""

from __future__ import annotations

import heapq
import itertools
from typing import Any, Callable

Callback = Callable[..., Any]


class Engine:
    """Event scheduler with a simulated clock ``now`` (ms)."""

    def __init__(self) -> None:
        self.now: float = 0.0
        self.events_processed: int = 0
        self._heap: list[tuple[float, int, Callback, tuple[Any, ...]]] = []
        self._seq = itertools.count()
        self._live: set[int] = set()  # ids of events that are scheduled and not cancelled

    def schedule(self, delay_ms: float, callback: Callback, *args: Any) -> int:
        """Run ``callback(*args)`` after ``delay_ms``. Returns an event id."""
        if delay_ms < 0:
            raise ValueError(f"negative delay: {delay_ms}")
        return self.schedule_at(self.now + delay_ms, callback, *args)

    def schedule_at(self, time_ms: float, callback: Callback, *args: Any) -> int:
        """Run ``callback(*args)`` at absolute time ``time_ms``. Returns an event id."""
        if time_ms < self.now:
            raise ValueError(f"cannot schedule in the past: {time_ms} < {self.now}")
        event_id = next(self._seq)
        heapq.heappush(self._heap, (time_ms, event_id, callback, args))
        self._live.add(event_id)
        return event_id

    def cancel(self, event_id: int) -> None:
        """Cancel a pending event (e.g. a request timeout once the reply arrived).

        Cancelling an event that already ran or was already cancelled is a no-op.
        """
        self._live.discard(event_id)

    def run(self, until_ms: float | None = None) -> None:
        """Process events in time order.

        Stops when the heap is empty or the next event lies beyond ``until_ms``;
        in the latter case the clock is advanced to ``until_ms`` and the
        remaining events stay queued, so ``run`` can be called again.
        """
        while self._heap:
            time_ms, event_id, callback, args = self._heap[0]
            if until_ms is not None and time_ms > until_ms:
                break
            heapq.heappop(self._heap)
            if event_id not in self._live:  # cancelled
                continue
            self._live.discard(event_id)
            self.now = time_ms
            callback(*args)
            self.events_processed += 1
        if until_ms is not None and until_ms > self.now:
            self.now = until_ms

    @property
    def pending(self) -> int:
        """Number of events still waiting to run (cancelled ones excluded)."""
        return len(self._live)
