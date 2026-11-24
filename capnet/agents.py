"""AI agent model: an M/M/c-like FIFO queue with failures.

An agent has ``n_servers`` parallel servers and a waiting queue of at most
``max_queue`` tasks. A task that finds all servers busy and the queue full is
rejected. When an agent fails, every queued and in-service task is lost.
Utilisation (for the Jain fairness index) is the time-average of busy servers.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from capnet.capabilities import Catalog
from capnet.engine import Engine
from capnet.topology import Topology


@dataclass(eq=False)  # identity semantics: tasks are dict keys
class Task:
    """A unit of work handed to an agent; ``payload`` is the request it serves."""

    payload: Any
    on_done: Callable[[Task, bool], None]  # called with (task, completed); False = lost
    arrival_ms: float = 0.0
    start_ms: float = 0.0
    finish_ms: float = 0.0

    @property
    def wait_ms(self) -> float:
        return self.start_ms - self.arrival_ms

    @property
    def service_ms(self) -> float:
        return self.finish_ms - self.start_ms


@dataclass(eq=False)
class Agent:
    """An AI agent offering one capability at one router (its address)."""

    agent_id: str
    capability: str            # e.g. "vision/object_detection"
    router: str                # router the agent is attached to
    service_ms_mean: float     # base_service_ms * speed factor
    n_servers: int             # parallel processing capacity
    trust: float               # 0..1
    cost: float                # advertised price; carried, not used for routing
    max_queue: int
    engine: Engine = field(repr=False)
    rng: np.random.Generator = field(repr=False)
    service_dist: str = "exponential"   # exponential | lognormal
    lognormal_sigma: float = 0.5
    alive: bool = True
    queue: deque[Task] = field(default_factory=deque, repr=False)
    in_service: dict[Task, int] = field(default_factory=dict, repr=False)  # task -> event id
    # statistics since the last reset_stats()
    completed: int = 0
    rejected: int = 0
    _busy_area: float = field(default=0.0, repr=False)   # integral of busy servers over time
    _last_change_ms: float = field(default=0.0, repr=False)
    _stats_start_ms: float = field(default=0.0, repr=False)

    # --- state -----------------------------------------------------------------
    @property
    def busy(self) -> int:
        return len(self.in_service)

    def load(self) -> float:
        """(busy servers + queued tasks) / n_servers; above 1 means a queue is building."""
        return (self.busy + len(self.queue)) / self.n_servers

    @property
    def capacity_per_ms(self) -> float:
        return self.n_servers / self.service_ms_mean

    def expected_response_ms(self) -> float:
        """Expected wait + service for a task arriving now.

        With all servers busy, a newcomer waits for ``ahead`` departures, which
        occur at rate n_servers / service_ms_mean (exact for exponential service).
        """
        ahead = self.busy + len(self.queue) - self.n_servers + 1
        return max(0, ahead) * self.service_ms_mean / self.n_servers + self.service_ms_mean

    # --- task handling ------------------------------------------------------------
    def submit(self, task: Task) -> bool:
        """Accept a task; returns False (rejected) if the agent is dead or full."""
        if not self.alive or (self.busy >= self.n_servers and len(self.queue) >= self.max_queue):
            self.rejected += 1
            return False
        task.arrival_ms = self.engine.now
        if self.busy < self.n_servers:
            self._start(task)
        else:
            self.queue.append(task)
        return True

    def _start(self, task: Task) -> None:
        self._account()
        task.start_ms = self.engine.now
        self.in_service[task] = self.engine.schedule(self._sample_service(), self._finish, task)

    def _finish(self, task: Task) -> None:
        self._account()
        del self.in_service[task]
        task.finish_ms = self.engine.now
        self.completed += 1
        if self.queue:
            self._start(self.queue.popleft())
        task.on_done(task, True)

    def _sample_service(self) -> float:
        if self.service_dist == "exponential":
            return float(self.rng.exponential(self.service_ms_mean))
        if self.service_dist == "lognormal":  # mu chosen so that the mean is service_ms_mean
            s = self.lognormal_sigma
            return float(self.rng.lognormal(math.log(self.service_ms_mean) - s * s / 2, s))
        raise ValueError(f"unknown service_dist: {self.service_dist}")

    # --- failures ------------------------------------------------------------------
    def fail(self) -> None:
        """Crash: all queued and in-service tasks are lost."""
        self._account()
        self.alive = False
        lost = list(self.queue) + list(self.in_service)
        for event_id in self.in_service.values():
            self.engine.cancel(event_id)
        self.queue.clear()
        self.in_service.clear()
        for task in lost:
            task.on_done(task, False)

    def recover(self) -> None:
        self._account()
        self.alive = True

    # --- statistics ------------------------------------------------------------------
    def _account(self) -> None:
        now = self.engine.now
        self._busy_area += self.busy * (now - self._last_change_ms)
        self._last_change_ms = now

    def utilization(self) -> float:
        """Average fraction of busy servers since the last reset_stats()."""
        self._account()
        elapsed = self.engine.now - self._stats_start_ms
        return self._busy_area / (self.n_servers * elapsed) if elapsed > 0 else 0.0

    def reset_stats(self) -> None:
        """Start a new measurement period (called at the end of warm-up)."""
        self._account()
        self._busy_area = 0.0
        self._stats_start_ms = self.engine.now
        self.completed = self.rejected = 0


def place_agents(cfg: dict[str, Any], catalog: Catalog, topo: Topology, engine: Engine,
                 rng: np.random.Generator) -> list[Agent]:
    """Create 2-4 heterogeneous agents per capability.

    Roughly ``edge_fraction`` of them sit at edge MECs (close to users, small
    capacity), the rest at core/aggregation routers (far, large capacity).
    Every capability gets at least one agent of each kind when it has >= 2 agents.
    """
    a = cfg["agents"]
    edge_routers = topo.routers("edge")
    central_routers = topo.routers("core") + topo.routers("agg")
    agents = []
    for cap in catalog.names:
        n = int(rng.integers(a["per_capability"][0], a["per_capability"][1] + 1))
        n_edge = min(max(round(n * a["edge_fraction"]), 1), n - 1)
        for i in range(n):
            at_edge = i < n_edge
            routers = edge_routers if at_edge else central_routers
            lo, hi = a["edge_servers"] if at_edge else a["central_servers"]
            agents.append(Agent(
                agent_id=f"{cap.split('/')[-1]}-{i}",
                capability=cap,
                router=routers[int(rng.integers(len(routers)))],
                service_ms_mean=catalog.base_service_ms[cap] * float(rng.uniform(*a["speed_factor"])),
                n_servers=int(rng.integers(lo, hi + 1)),
                trust=float(rng.uniform(*a["trust"])),
                cost=float(rng.uniform(*a["cost"])),
                max_queue=a["max_queue"],
                engine=engine,
                rng=rng,
                service_dist=a["service_dist"],
                lognormal_sigma=a["lognormal_sigma"],
            ))
    return agents
