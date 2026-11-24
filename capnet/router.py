"""Capability Router: CAP forwarding, Q-routing and failover (CLAUDE.md sections 8.3-8.5).

A request enters the network at its ingress gNB as a CAP packet. Every router
on its way

1. builds the action set: CRT next hops that match the capability and satisfy
   ``min_trust``, including its own agents (``local:<agent_id>``); neighbours
   already on the packet's path are removed (loop avoidance);
2. picks one action: the lowest CRT estimate (``cap_static``) or epsilon-greedy
   over its Q table (``cap_q``);
3. forwards the packet (TTL - 1, dropped at 0) or hands it to the local agent.
   If that agent is dead or full, the router penalises the action and picks
   again among the remaining ones (failover). The client is not involved;
   after ``max_retries`` the request fails. A router with no unvisited option
   left sends the packet back to the previous router (backtracking).

``cap_q`` learns from three signals:
* Q-ack: a router that received a packet from x returns its best remaining
  estimate t; x updates Q_x(c, y) <- Q + alpha * (s + t - Q), s = link delay.
* Local agents: the router sees its agent's queue, so it updates the local
  action with the agent's expected response time at hand-off and at every
  agent report (so an avoided agent recovers), and with the actual
  wait + service time on completion.
* Failure: a dead/full/crashed agent pulls its action towards ``penalty_ms``.

Mobility needs nothing special: after a handover, new requests simply enter at
the new gNB and are routed by its tables (no re-addressing). After an agent
migrates, its old router drops the local route and the agent announces itself
to the new router; the next CAP-ADVs carry the change (ControlPlane.move).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from capnet.agents import Agent, Task
from capnet.crt import LOCAL, ControlPlane, Route, local_hop
from capnet.packets import CAPHeader, CAPPacket
from capnet.qrouting import QTable
from capnet.simulation import Method
from capnet.users import Request

if TYPE_CHECKING:
    from capnet.simulation import Simulation

FAIL_REASON = {"dead": "agent_dead", "full": "rejected", "moved": "agent_moved"}


class CapStatic(Method):
    """CAP addressing + CRT, no learning: always the lowest advertised estimate.

    It has the same failover as ``cap_q``, so the ablation isolates the effect of learning.
    """

    name = "cap_static"

    def __init__(self, sim: Simulation) -> None:
        super().__init__(sim)
        self.cfg = sim.cfg["cap"]
        self.cp = ControlPlane(sim.cfg, sim.engine, sim.topo, sim.agents, sim.metrics)
        self.agent_by_id = {a.agent_id: a for a in sim.agents}

    def start(self) -> None:
        self.cp.start()

    def on_agent_moved(self, agent: Agent, old_router: str) -> None:
        self.cp.move(agent, old_router)

    def on_ingress(self, req: Request) -> None:
        self.send(req, req.capability)

    def send(self, req: Request, capability: str, intent: str | None = None) -> None:
        """Wrap ``req`` in a CAP packet for ``capability`` at its ingress router."""
        header = CAPHeader(capability, intent, req.qos, f"ue-{req.user_id}", req.req_id,
                           self.cfg["ttl"], created_ms=req.created_ms)
        self._at_router(CAPPacket(header, req, req.size_bytes), req.ingress, None, 0.0)

    # --- forwarding ---
    def _at_router(self, pkt: CAPPacket, router: str, prev: str | None, link_ms: float) -> None:
        """``pkt`` arrived at ``router`` from ``prev`` (None at ingress) over a ``link_ms`` link."""
        h, req = pkt.header, pkt.payload
        h.hops.append(router)
        crt = self.cp.crts[router]
        self.observe(router, h.capability, crt.candidates(h.capability))
        routes = crt.candidates(h.capability, h.qos.min_trust)
        tried: set[str] = set()
        status = None
        while True:
            options = {nh: r for nh, r in routes.items() if nh not in tried and nh not in h.hops}
            if not options:
                if prev is not None and h.ttl > 0:  # dead end: backtrack to the previous
                    self._forward(pkt, router, prev)  # router, which then tries its next option
                else:
                    self.sim.close(req, False, FAIL_REASON.get(status, "no_route"))
                break
            action = self.choose(router, h.capability, options)
            if not action.startswith(LOCAL):
                self._forward(pkt, router, action)
                break
            agent = self.agent_by_id[action[len(LOCAL):]]
            expected = agent.expected_response_ms()
            status = self.sim.deliver(req, agent, router)
            if status == "ok":
                self.learn(router, h.capability, action, expected)
                break
            # Failover: penalise and retry at this router with another candidate.
            self.learn(router, h.capability, action, self.cfg["q"]["penalty_ms"])
            tried.add(action)
            h.retries += 1
            self.sim.record(req).retries = h.retries
            if h.retries > self.cfg["max_retries"]:
                self.sim.close(req, False, FAIL_REASON[status])
                break
        if prev is not None:
            self.feedback(router, prev, h, link_ms)

    def _forward(self, pkt: CAPPacket, router: str, next_hop: str) -> None:
        h, req = pkt.header, pkt.payload
        if h.ttl <= 0:
            self.sim.close(req, False, "ttl")
            return
        h.ttl -= 1
        delay = self.sim.topo.link_delay(router, next_hop, pkt.size_bytes)
        rec = self.sim.record(req)
        rec.forward_ms += delay
        rec.hops += 1
        self.sim.engine.schedule(delay, self._at_router, pkt, next_hop, router, delay)

    # --- decision and learning hooks (static: CRT estimate only, nothing learned) ---
    def observe(self, router: str, capability: str, routes: dict[str, Route]) -> None:
        """The router looked up ``capability``; ``routes`` are all CRT candidates."""

    def choose(self, router: str, capability: str, options: dict[str, Route]) -> str:
        """Lowest CRT estimate, optionally using the advertised load (``cap.static_load``):

        * ``none``: ignore load (pure anycast to the nearest/fastest agent);
        * ``threshold``: skip directions whose agent load >= ``load_threshold``
          (load >= 1 means a queue is forming); if all are loaded, the least loaded;
        * ``weighted``: minimise est_latency_ms * (1 + load).
        """
        mode = self.cfg["static_load"]
        if mode == "threshold":
            free = {nh: r for nh, r in options.items() if r.load < self.cfg["load_threshold"]}
            if not free:
                return min(options, key=lambda nh: (options[nh].load, options[nh].est_latency_ms, nh))
            options = free
        elif mode not in ("none", "weighted"):
            raise ValueError(f"unknown cap.static_load: {mode}")
        weight = (lambda r: 1.0 + r.load) if mode == "weighted" else (lambda r: 1.0)
        return min(options, key=lambda nh: (options[nh].est_latency_ms * weight(options[nh]), nh))

    def learn(self, router: str, capability: str, action: str, target_ms: float) -> None:
        """Observed cost ``target_ms`` of ``action`` at ``router``."""

    def feedback(self, router: str, prev: str, header: CAPHeader, link_ms: float) -> None:
        """Q-ack from ``router`` back to ``prev``."""


class CapQ(CapStatic):
    """The proposed method: CAP + CRT + Q-routing + failover."""

    name = "cap_q"

    def __init__(self, sim: Simulation) -> None:
        super().__init__(sim)
        q = self.cfg["q"]
        self.alpha, self.epsilon0, self.epsilon_decay = q["alpha"], q["epsilon"], q["epsilon_decay"]
        self.penalty_ms = q["penalty_ms"]
        self.q = {r: QTable(q["recovery_ms"]) for r in sim.topo.graph.nodes}

    def start(self) -> None:
        super().start()
        self.sim.engine.schedule(0.0, self._agent_reports)

    def _agent_reports(self) -> None:
        """Each router samples its live agents' expected response (the same report the
        CAP-ADV daemon receives), so a local action it currently avoids still recovers."""
        for agent in self.sim.agents:
            if agent.alive:
                self.learn(agent.router, agent.capability, local_hop(agent),
                           agent.expected_response_ms())
        self.sim.engine.schedule(self.cfg["adv_period_ms"], self._agent_reports)

    @property
    def epsilon(self) -> float:
        periods = int(self.sim.engine.now // self.cfg["adv_period_ms"])
        return self.epsilon0 * self.epsilon_decay ** periods

    def observe(self, router: str, capability: str, routes: dict[str, Route]) -> None:
        self.q[router].sync(capability, {nh: r.est_latency_ms for nh, r in routes.items()},
                            self.sim.engine.now)

    def choose(self, router: str, capability: str, options: dict[str, Route]) -> str:
        return self.q[router].choose(capability, options, self.epsilon, self.sim.rng,
                                     self.sim.engine.now)

    def learn(self, router: str, capability: str, action: str, target_ms: float) -> None:
        self.q[router].update(capability, action, target_ms, self.alpha, self.sim.engine.now)

    def feedback(self, router: str, prev: str, header: CAPHeader, link_ms: float) -> None:
        """Send t = best estimate among actions not leading back along the path."""
        q = self.q[router].estimates(header.capability, self.sim.engine.now)
        estimates = [v for action, v in q.items() if action not in header.hops]
        t = min(estimates) if estimates else self.penalty_ms
        size = self.sim.cfg["packets"]["q_ack"]
        self.sim.metrics.count_control("q_ack", size)
        self.sim.engine.schedule(self.sim.topo.link_delay(router, prev, size), self.learn,
                                 prev, header.capability, router, link_ms + t)

    def on_task_done(self, req: Request, agent: Agent, task: Task) -> None:
        self.learn(agent.router, agent.capability, local_hop(agent), task.wait_ms + task.service_ms)

    def on_task_lost(self, req: Request, agent: Agent) -> None:
        self.learn(agent.router, agent.capability, local_hop(agent), self.penalty_ms)
