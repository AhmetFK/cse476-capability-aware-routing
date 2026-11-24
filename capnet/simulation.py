"""Simulation: builds the world, runs one routing method and owns the request life cycle.

Life cycle shared by every method (CLAUDE.md section 7.5):

    UE --radio--> ingress gNB --(method-specific routing)--> agent's router --> agent queue
       <--radio-- UE's *current* gNB <------- shortest path (reply) ------- service done

The method decides *where* a request goes (``Method`` hooks); the simulation
handles radio delays, agent hand-off, replies, deadlines and timeouts, so both
baseline and CAP are measured in exactly the same way. Every request is closed
exactly once: by its reply, by an explicit failure, or by its timeout.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Callable

import numpy as np
import yaml

from capnet.agents import Agent, Task, place_agents
from capnet.capabilities import Catalog
from capnet.engine import Engine
from capnet.metrics import Metrics, RequestRecord
from capnet.topology import Topology
from capnet.users import Request, UserPopulation, max_latency_ms, rate_per_user_ms

# Independent random streams, all derived from the one seed. Keeping them
# separate means e.g. the routing method's random choices do not shift the
# topology, agent placement or arrival times (common random numbers).
# New streams are appended: spawned children depend only on their index, so the
# existing streams (and all earlier results) stay unchanged.
STREAMS = ("topology", "agents", "users", "radio", "routing", "migration", "semantic")


# --- configuration ---------------------------------------------------------------------------

def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Return ``base`` updated recursively with ``override`` (inputs are not modified)."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_config(path: str | Path) -> dict[str, Any]:
    """Load ``base.yaml`` from the same directory and apply the scenario file on top."""
    path = Path(path)
    base_path = path.with_name("base.yaml")
    cfg = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    if path.resolve() != base_path.resolve():
        cfg = deep_merge(cfg, yaml.safe_load(path.read_text(encoding="utf-8")) or {})
    return cfg


def make_streams(seed: int) -> dict[str, np.random.Generator]:
    """One child Generator per name in STREAMS, spawned from a single seeded root."""
    children = np.random.default_rng(seed).spawn(len(STREAMS))
    return dict(zip(STREAMS, children))


# --- routing method interface -----------------------------------------------------------------

class Method:
    """Base class for routing methods; the simulation calls these hooks."""

    name = "method"

    def __init__(self, sim: Simulation) -> None:
        self.sim = sim

    def start(self) -> None:
        """Schedule periodic control-plane work (advertisements, health checks)."""

    def on_request(self, req: Request) -> None:
        """A UE just created ``req``. Default: send it straight to the ingress gNB."""
        self.sim.uplink(req, self.on_ingress)

    def on_ingress(self, req: Request) -> None:
        """``req`` reached its ingress gNB; route it and eventually call ``sim.deliver``."""
        raise NotImplementedError

    def on_task_done(self, req: Request, agent: Agent, task: Task) -> None:
        """An agent finished ``req`` (feedback for learning methods)."""

    def on_task_lost(self, req: Request, agent: Agent) -> None:
        """``req`` was lost inside a crashed agent."""

    def on_timeout(self, req: Request) -> None:
        """``req`` timed out at the client."""

    def on_agent_moved(self, agent: Agent, old_router: str) -> None:
        """``agent`` migrated from ``old_router`` to ``agent.router`` (its address changed)."""


def make_method(name: str, sim: Simulation) -> Method:
    """Instantiate the routing method called ``name`` for ``sim``."""
    # Imported here because the method modules import Method from this module.
    from capnet.baseline import IPDirectory
    from capnet.router import CapQ, CapStatic
    from capnet.semantic import CapQSemantic

    factories: dict[str, Callable[[], Method]] = {
        "ip_directory": lambda: IPDirectory(sim),
        "ip_directory_lb": lambda: IPDirectory(sim, round_robin=True),
        "cap_static": lambda: CapStatic(sim),
        "cap_q": lambda: CapQ(sim),
        "cap_q_semantic": lambda: CapQSemantic(sim),
    }
    if name not in factories:
        raise ValueError(f"unknown method {name!r}; choose from {sorted(factories)}")
    return factories[name]()


# --- simulation --------------------------------------------------------------------------------

class Simulation:
    """One run: one config, one seed, one routing method."""

    def __init__(self, cfg: dict[str, Any], method: str) -> None:
        self.cfg = cfg
        sim = cfg["sim"]
        self.streams = make_streams(sim["seed"])
        self.rng = self.streams["routing"]  # for the method's own random choices
        self.engine = Engine()
        self.topo = Topology.from_config(cfg, self.streams["topology"])
        self.catalog = Catalog.from_config(cfg)
        self.agents = place_agents(cfg, self.catalog, self.topo, self.engine, self.streams["agents"])
        self.metrics = Metrics(sim["warmup_ms"], sim["sim_time_ms"])
        self.users = UserPopulation(cfg, self.catalog, self.topo, self.engine, self.streams["users"],
                                    rate_per_user_ms(cfg, self.catalog, self.agents),
                                    self._on_request, stop_ms=sim["sim_time_ms"])
        self.method = make_method(method, self)
        self.failed_agents: list[Agent] = []
        self.migrations = 0
        self._open: dict[int, tuple[RequestRecord, int]] = {}  # req_id -> (record, timeout event)

    # --- running ---
    def run(self) -> Metrics:
        """Run until every request is closed; returns the collected metrics."""
        sim = self.cfg["sim"]
        self.users.start()
        self.method.start()
        self._schedule_failures()
        self._schedule_migrations()
        self.engine.schedule_at(sim["warmup_ms"], self._end_warmup)
        self.engine.schedule_at(sim["sim_time_ms"], self._snapshot_utilization)
        # After the last request is created, run until every timeout has had time to fire.
        drain_ms = self.cfg["qos"]["timeout_factor"] * max(
            max_latency_ms(self.cfg, self.catalog, c) for c in self.catalog.names)
        self.engine.run(until_ms=sim["sim_time_ms"] + drain_ms)
        assert not self._open, "every request must be closed by its timeout"
        return self.metrics

    def _end_warmup(self) -> None:
        for agent in self.agents:
            agent.reset_stats()

    def _snapshot_utilization(self) -> None:
        for agent in self.agents:
            self.metrics.utilization[agent.agent_id] = agent.utilization()
            self.metrics.agent_capability[agent.agent_id] = agent.capability

    # --- failure injection (failure scenario) ---
    def _schedule_failures(self) -> None:
        f, end = self.cfg["failure"], self.cfg["sim"]["sim_time_ms"]
        if not f["enabled"]:
            return
        self.engine.schedule_at(f["at_frac"] * end, self._fail_agents)
        if f["recover_frac"] is not None:
            self.engine.schedule_at(f["recover_frac"] * end, self._recover_agents)

    def _fail_agents(self) -> None:
        """Crash the largest-capacity agents of the target capability (same for every method)."""
        f = self.cfg["failure"]
        cap = self.catalog.names[0] if f["capability"] == "most_popular" else f["capability"]
        victims = sorted((a for a in self.agents if a.capability == cap),
                         key=lambda a: (-a.capacity_per_ms, a.agent_id))
        self.failed_agents = victims[:min(f["n_agents"], len(victims) - 1)]
        for agent in self.failed_agents:
            agent.fail()

    def _recover_agents(self) -> None:
        for agent in self.failed_agents:
            agent.recover()

    # --- agent migration (mobility scenario) ---
    def _schedule_migrations(self) -> None:
        """Edge (MEC) agents move between neighbouring gNBs, e.g. following their users.

        Live migration: queued and in-service tasks move with the agent and are
        answered from the new location. The migrations are the same for every method.
        """
        if not self.cfg["migration"]["enabled"]:
            return
        for agent in self.agents:
            if self.topo.graph.nodes[agent.router]["tier"] == "edge":
                self._schedule_migration(agent)

    def _schedule_migration(self, agent: Agent) -> None:
        delay = float(self.streams["migration"].exponential(self.cfg["migration"]["interval_ms"]))
        self.engine.schedule(delay, self._migrate, agent)

    def _migrate(self, agent: Agent) -> None:
        targets = self.topo.gnb_neighbors[agent.router]
        if targets:
            old = agent.router
            agent.router = targets[int(self.streams["migration"].integers(len(targets)))]
            self.migrations += 1
            self.method.on_agent_moved(agent, old)
        self._schedule_migration(agent)

    # --- request life cycle ---
    def radio_delay(self) -> float:
        u = self.cfg["users"]
        jitter = u["radio_jitter_ms"]
        return u["radio_ms"] + float(self.streams["radio"].uniform(-jitter, jitter))

    def record(self, req: Request) -> RequestRecord:
        return self.metrics.records[req.req_id]  # records are opened in req_id order

    def is_open(self, req: Request) -> bool:
        return req.req_id in self._open

    def _on_request(self, req: Request) -> None:
        rec = self.metrics.open(RequestRecord(req.req_id, self.method.name, req.capability,
                                              req.user_id, req.created_ms))
        assert rec is self.metrics.records[req.req_id]
        timeout = self.cfg["qos"]["timeout_factor"] * req.qos.max_latency_ms
        self._open[req.req_id] = (rec, self.engine.schedule(timeout, self._timeout, req))
        self.method.on_request(req)

    def uplink(self, req: Request, then: Callable[..., None], *args: Any) -> None:
        """UE -> its current gNB over the radio; then ``then(req, *args)`` at the gNB."""
        delay = self.radio_delay()
        rec = self.record(req)
        rec.access_ms += delay
        req.ingress = rec.ingress = self.users.gnb_of(req.user_id)
        self.engine.schedule(delay, then, req, *args)

    def deliver(self, req: Request, agent: Agent, router: str) -> str:
        """The request reached ``router`` for ``agent``. Returns "ok", "dead", "full",
        or "moved" (the agent has migrated away from ``router``).

        Requests that already timed out are still processed (the agent cannot
        know the client gave up), so they keep consuming capacity, as in reality.
        """
        if agent.router != router:
            return "moved"
        if not agent.alive:
            return "dead"
        task = Task(req, lambda t, completed: self._task_finished(agent, t, completed))
        return "ok" if agent.submit(task) else "full"

    def note_failure(self, req: Request, reason: str) -> None:
        """Remember why a request is going to fail; used if it later times out."""
        if self.is_open(req):
            self.record(req).reason = reason

    def _task_finished(self, agent: Agent, task: Task, completed: bool) -> None:
        req: Request = task.payload
        if not completed:
            self.method.on_task_lost(req, agent)
            self.note_failure(req, "agent_failed")
            return
        self.method.on_task_done(req, agent, task)
        if not self.is_open(req):
            return
        rec = self.record(req)
        rec.agent_id = agent.agent_id
        rec.queue_ms, rec.service_ms = task.wait_ms, task.service_ms
        path = self.topo.shortest_path(agent.router, self.users.gnb_of(req.user_id))
        rec.return_ms = self.topo.path_delay(path, self.cfg["users"]["reply_size_bytes"])
        radio = self.radio_delay()
        rec.access_ms += radio
        self.engine.schedule(rec.return_ms + radio, self._reply, req, agent)

    def _reply(self, req: Request, agent: Agent) -> None:
        if not self.is_open(req):
            return
        rec = self.record(req)
        rec.e2e_ms = self.engine.now - req.created_ms
        if agent.capability != req.capability:  # intent matched to the wrong capability
            self.close(req, False, "wrong_capability")
        elif rec.e2e_ms > req.qos.max_latency_ms:
            self.close(req, False, "deadline")
        elif agent.trust < req.qos.min_trust:
            self.close(req, False, "trust")
        else:
            self.close(req, True)

    def _timeout(self, req: Request) -> None:
        self.close(req, False, self.record(req).reason or "timeout")
        self.method.on_timeout(req)

    def close(self, req: Request, success: bool, reason: str | None = None) -> None:
        """Close a request (no-op if it is already closed)."""
        if req.req_id not in self._open:
            return
        rec, timeout_event = self._open.pop(req.req_id)
        self.engine.cancel(timeout_event)
        rec.closed, rec.success = True, success
        rec.reason = None if success else reason
