"""Q(capability, next_hop) cost table and the Boyan & Littman update rule (CLAUDE.md section 8.3).

``Q_x(c, y)`` is router x's estimate of the time (ms) until a task for
capability c is completed if x sends it via action y; lower is better. An
action is a neighbour router or a locally attached agent (``local:<agent_id>``).

The CRT decides *which* actions exist; the Q table decides *among* them.
New actions are warm-started with the CRT estimate, and actions that vanished
from the CRT are forgotten, so a route that comes back (e.g. a recovered
agent) starts again from its advertised estimate instead of an old penalty.

Optional recovery (``cap.q.recovery_ms``, ablation, off by default): a Q value
that has not been updated for a while drifts back towards the CRT estimate,

    Q(t) = crt + (Q(t0) - crt) * exp(-(t - t0) / recovery_ms),

as in Predictive Q-routing (Choi & Yeung 1996). It lowered the success rate in
every scenario, because the CRT estimate (idle agent) is too optimistic and
most avoided actions are rightly avoided. The default instead lets an avoided
*local* agent recover through its periodic reports (router.py) and epsilon
exploration. The decay is applied lazily when a value is read.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass
class QEntry:
    """Q value of one (capability, action) pair."""

    q: float             # learned estimate (ms) at time updated_ms
    crt: float           # current CRT estimate: warm start and recovery target
    updated_ms: float


class QTable:
    """One router's Q values: capability -> {action -> QEntry}."""

    def __init__(self, recovery_ms: float | None = None) -> None:
        self.recovery_ms = recovery_ms  # None or 0: no recovery
        self.rows: dict[str, dict[str, QEntry]] = {}

    def _value(self, e: QEntry, now_ms: float) -> float:
        if not self.recovery_ms:
            return e.q
        return e.crt + (e.q - e.crt) * math.exp(-(now_ms - e.updated_ms) / self.recovery_ms)

    def estimates(self, capability: str, now_ms: float) -> dict[str, float]:
        """Current Q value of every action for ``capability``."""
        return {a: self._value(e, now_ms) for a, e in self.rows.get(capability, {}).items()}

    def sync(self, capability: str, crt_estimates: dict[str, float], now_ms: float) -> None:
        """Make the actions for ``capability`` equal to the CRT's ``{action: est_latency_ms}``."""
        row = self.rows.setdefault(capability, {})
        for action in [a for a in row if a not in crt_estimates]:
            del row[action]
        for action, est in crt_estimates.items():
            if action in row:
                row[action].crt = est
            else:
                row[action] = QEntry(est, est, now_ms)

    def update(self, capability: str, action: str, target: float, alpha: float,
               now_ms: float) -> None:
        """Q <- Q + alpha * (target - Q). Ignored if the action was forgotten meanwhile."""
        e = self.rows.get(capability, {}).get(action)
        if e is not None:
            q = self._value(e, now_ms)
            e.q, e.updated_ms = q + alpha * (target - q), now_ms

    def choose(self, capability: str, options: Iterable[str], epsilon: float,
               rng: np.random.Generator, now_ms: float) -> str:
        """Epsilon-greedy: argmin Q (ties by name), or a uniformly random option."""
        options = sorted(options)
        if rng.random() < epsilon:
            return options[int(rng.integers(len(options)))]
        q = self.estimates(capability, now_ms)
        return min(options, key=lambda a: (q[a], a))
