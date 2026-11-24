"""Baseline: IP shortest-path routing + a centralised directory (CLAUDE.md section 9.1).

How a request is served today:
1. The UE looks up "who provides capability c?" in a directory that sits at a
   core router (UE -> gNB -> directory -> gNB -> UE round trip), unless it has
   a cached answer that is younger than ``dns_ttl_ms``.
2. The directory returns the registered agent *closest to the UE's current
   location* (DNS-based GSLB). It does not see load. Variant ``ip_directory_lb``
   round-robins over the registered agents instead.
3. The UE sends the request to that agent's address; the network forwards it on
   the delay-weighted shortest path (classic IP).
Failures: a crashed agent silently drops packets, so the client only notices
via its timeout, after which it flushes the cached answer. The directory itself
learns about crashed agents only from health checks every
``health_check_period_ms``; until then it keeps handing out the dead agent.
A full agent queue is answered with an immediate error (like HTTP 503).
Migration (mobility scenario): a migrated agent gets a new address and
re-registers with the directory. Clients keep using their cached old address
until it expires; a request sent there gets an immediate "unreachable" error
(generous to the baseline: no timeout), fails, and flushes the cache entry.
"""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING

from capnet.agents import Agent
from capnet.simulation import Method
from capnet.users import Request

if TYPE_CHECKING:
    from capnet.simulation import Simulation


class IPDirectory(Method):
    """Baseline ``ip_directory`` (closest agent) or ``ip_directory_lb`` (round robin)."""

    def __init__(self, sim: Simulation, round_robin: bool = False) -> None:
        super().__init__(sim)
        self.name = "ip_directory_lb" if round_robin else "ip_directory"
        self.round_robin = round_robin
        self.cfg = sim.cfg["baseline"]
        self.directory_router = sim.topo.routers("core")[0]
        self.registry: dict[str, list[Agent]] = defaultdict(list)  # capability -> agents
        for agent in sim.agents:
            self.registry[agent.capability].append(agent)
        self.believed_alive = {a.agent_id for a in sim.agents}  # directory's (stale) view
        self.address = {a.agent_id: a.router for a in sim.agents}  # registered addresses
        # (UE, capability) -> (agent, its address, expiry)
        self.cache: dict[tuple[int, str], tuple[Agent, str, float]] = {}
        self._waiting: dict[tuple[int, str], list[Request]] = {}     # requests behind a lookup
        self._rr_next: dict[str, int] = defaultdict(int)

    # --- directory ---
    def start(self) -> None:
        self.sim.engine.schedule(self.cfg["health_check_period_ms"], self._health_check)

    def _health_check(self) -> None:
        agents = self.sim.agents
        self.believed_alive = {a.agent_id for a in agents if a.alive}
        self.sim.metrics.count_control("health_check", 2 * len(agents) * self.cfg["query_size_bytes"],
                                       n_msgs=2 * len(agents))  # probe + answer per agent
        self.sim.engine.schedule(self.cfg["health_check_period_ms"], self._health_check)

    def on_agent_moved(self, agent: Agent, old_router: str) -> None:
        """The agent re-registers its new address; the directory learns it one path delay later."""
        size = self.cfg["query_size_bytes"]
        topo = self.sim.topo
        delay = topo.path_delay(topo.shortest_path(agent.router, self.directory_router), size)
        self.sim.metrics.count_control("registration", size)
        self.sim.engine.schedule(delay, self.address.__setitem__, agent.agent_id, agent.router)

    def _resolve(self, capability: str, gnb: str, min_trust: float) -> Agent | None:
        candidates = [a for a in self.registry[capability]
                      if a.agent_id in self.believed_alive and a.trust >= min_trust]
        if not candidates:
            return None
        if self.round_robin:
            i = self._rr_next[capability]
            self._rr_next[capability] = i + 1
            return candidates[i % len(candidates)]
        topo = self.sim.topo
        return min(candidates,
                   key=lambda a: (topo.path_delay(topo.shortest_path(gnb, self.address[a.agent_id]), 0),
                                  a.agent_id))

    # --- client side ---
    def on_request(self, req: Request) -> None:
        """Use the cached answer, join a lookup in flight, or start a new lookup."""
        key = (req.user_id, req.capability)
        cached = self.cache.get(key)
        if cached is not None and cached[2] > self.sim.engine.now:
            self.sim.uplink(req, self._forward, cached[0], cached[1])
        elif key in self._waiting:      # a lookup is already in flight: wait for its answer
            self._waiting[key].append(req)
        else:
            self._waiting[key] = [req]
            self._lookup(req)

    def _lookup(self, req: Request) -> None:
        """Directory round trip: UE -> gNB -> directory -> gNB -> UE."""
        sim, size = self.sim, self.cfg["query_size_bytes"]
        gnb = sim.users.gnb_of(req.user_id)
        one_way = sim.topo.path_delay(sim.topo.shortest_path(gnb, self.directory_router), size)
        rtt = sim.radio_delay() + 2 * one_way + self.cfg["directory_proc_ms"] + sim.radio_delay()
        sim.metrics.count_control("directory", 2 * size, n_msgs=2)
        agent = self._resolve(req.capability, gnb, req.qos.min_trust)
        address = self.address[agent.agent_id] if agent is not None else ""
        sim.engine.schedule(rtt, self._resolved, (req.user_id, req.capability), agent, address)

    def _resolved(self, key: tuple[int, str], agent: Agent | None, address: str) -> None:
        sim = self.sim
        if agent is not None:
            self.cache[key] = (agent, address, sim.engine.now + self.cfg["dns_ttl_ms"])
        for req in self._waiting.pop(key):
            if not sim.is_open(req):
                continue
            sim.record(req).directory_ms = sim.engine.now - req.created_ms
            if agent is None:
                sim.close(req, False, "no_agent")
            else:
                sim.uplink(req, self._forward, agent, address)

    def on_timeout(self, req: Request) -> None:
        self.cache.pop((req.user_id, req.capability), None)  # re-resolve next time

    # --- network: plain IP forwarding ---
    def _forward(self, req: Request, agent: Agent, address: str) -> None:
        sim = self.sim
        path = sim.topo.shortest_path(req.ingress, address)
        delay = sim.topo.path_delay(path, req.size_bytes)
        rec = sim.record(req)
        rec.forward_ms += delay
        rec.hops = len(path) - 1
        sim.engine.schedule(delay, self._arrive, req, agent, address)

    def _arrive(self, req: Request, agent: Agent, address: str) -> None:
        status = self.sim.deliver(req, agent, address)
        if status == "moved":  # host unreachable at the old address
            key = (req.user_id, req.capability)
            if key in self.cache and self.cache[key][1] == address:
                del self.cache[key]
            self.sim.close(req, False, "agent_moved")
        elif status == "dead":
            self.sim.note_failure(req, "agent_dead")  # no answer: the client will time out
        elif status == "full":
            self.sim.close(req, False, "rejected")
