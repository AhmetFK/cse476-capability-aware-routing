"""Q(capability, next_hop) cost table and the Boyan & Littman update rule (CLAUDE.md section 8.3).

``Q_x(c, y)`` is router x's estimate of the time (ms) until a task for
capability c is completed if x sends it via action y; lower is better. An
action is a neighbour router or a locally attached agent (``local:<agent_id>``).

The CRT decides *which* actions exist; the Q table decides *among* them.
New actions are warm-started with the CRT estimate, and actions that vanished
from the CRT are forgotten, so a route that comes back (e.g. a recovered
agent) starts again from its advertised estimate instead of an old penalty.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np


class QTable:
    """One router's Q values: capability -> {action -> estimated ms to completion}."""

    def __init__(self) -> None:
        self.rows: dict[str, dict[str, float]] = {}

    def row(self, capability: str) -> dict[str, float]:
        return self.rows.get(capability, {})

    def sync(self, capability: str, warm_start: dict[str, float]) -> None:
        """Make the actions for ``capability`` equal to the CRT's ``{action: est_latency_ms}``."""
        row = self.rows.setdefault(capability, {})
        for action in [a for a in row if a not in warm_start]:
            del row[action]
        for action, est in warm_start.items():
            row.setdefault(action, est)

    def update(self, capability: str, action: str, target: float, alpha: float) -> None:
        """Q <- Q + alpha * (target - Q). Ignored if the action was forgotten meanwhile."""
        row = self.rows.get(capability)
        if row is not None and action in row:
            row[action] += alpha * (target - row[action])

    def choose(self, capability: str, options: Iterable[str], epsilon: float,
               rng: np.random.Generator) -> str:
        """Epsilon-greedy: argmin Q (ties by name), or a uniformly random option."""
        options = sorted(options)
        if rng.random() < epsilon:
            return options[int(rng.integers(len(options)))]
        row = self.rows[capability]
        return min(options, key=lambda a: (row[a], a))
