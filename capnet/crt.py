"""Capability Routing Table (CRT) and CAP-ADV propagation (CLAUDE.md section 8.2).

Control plane, every ``adv_period_ms``:
1. Every live agent reports (capability, load, expected response time, trust)
   to the router it is attached to; the router stores it as a *local* route
   with next hop ``local:<agent_id>``. A crashed agent stops reporting.
2. Routes not refreshed within ``adv_timeout_ms`` are removed. This is how the
   control plane learns about agent failures.
3. Every router sends each neighbour a CAP-ADV with its best route per
   capability (distance vector). Split horizon: a route is never advertised
   back to the neighbour it was learned from.
A CAP-ADV is a full table, so a capability missing from it withdraws the
receiver's route via that sender immediately (faster than waiting for the
timeout). Routes longer than ``max_hops`` are not accepted, which bounds
count-to-infinity on loops that split horizon cannot prevent.

Aggregation (``cap.aggregate``): a core router replaces its routes via a
neighbour X for all known members of a branch (e.g. ``vision/object_detection``
and ``vision/image_captioning``) by a single ``vision/*`` route via X, but only
when X offers *every* member of that branch the router knows about. This keeps
aggregation sound: any ``vision/...`` request sent via X can be served behind X.
The aggregated metrics are conservative (worst latency/hops/load, lowest trust).
A core router that reaches every known member of a branch also *advertises*
only ``branch/*`` (route summarisation). Non-core routers expand a received
``branch/*`` back into the members they know before re-advertising it, so the
loss of precision stays inside the core.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from typing import Any, Sequence

from capnet.agents import Agent
from capnet.capabilities import SEP, WILDCARD, matches, parent
from capnet.engine import Engine
from capnet.metrics import Metrics
from capnet.packets import CapAdv, CapAdvEntry, agent_report_size, cap_adv_size
from capnet.topology import Topology

LOCAL = "local:"  # next-hop prefix for agents attached to the router itself


def local_hop(agent: Agent) -> str:
    return LOCAL + agent.agent_id


@dataclass
class Route:
    """CRT entry for one (capability prefix, next hop)."""

    est_latency_ms: float  # expected time until the task is completed, via this next hop
    hops: int              # router hops to the agent (0 = attached locally)
    load: float            # load of the agent behind the best route
    trust: float           # highest trust reachable via this next hop
    updated_ms: float


class CRT:
    """One router's table: capability prefix -> {next hop -> Route}."""

    def __init__(self, router: str) -> None:
        self.router = router
        self.routes: dict[str, dict[str, Route]] = {}
        self.known: set[str] = set()  # specific capability names ever seen (for aggregation)

    def update(self, prefix: str, next_hop: str, route: Route) -> None:
        self.routes.setdefault(prefix, {})[next_hop] = route
        if not prefix.endswith(WILDCARD):
            self.known.add(prefix)

    def _remove(self, prefix: str, next_hop: str) -> None:
        del self.routes[prefix][next_hop]
        if not self.routes[prefix]:
            del self.routes[prefix]

    def withdraw_missing(self, next_hop: str, advertised: set[str]) -> None:
        """Drop routes via ``next_hop`` for prefixes it no longer advertises."""
        for prefix in [p for p, hops in self.routes.items() if next_hop in hops and p not in advertised]:
            self._remove(prefix, next_hop)

    def expire(self, now_ms: float, timeout_ms: float) -> None:
        stale = [(p, nh) for p, hops in self.routes.items() for nh, r in hops.items()
                 if now_ms - r.updated_ms > timeout_ms]
        for prefix, next_hop in stale:
            self._remove(prefix, next_hop)

    def candidates(self, capability: str, min_trust: float = 0.0) -> dict[str, Route]:
        """Next hops that can serve ``capability`` (exact or aggregate routes), best route each."""
        result: dict[str, Route] = {}
        for prefix, hops in self.routes.items():
            if not matches(capability, prefix):
                continue
            for next_hop, route in hops.items():
                if route.trust >= min_trust and (
                        next_hop not in result or route.est_latency_ms < result[next_hop].est_latency_ms):
                    result[next_hop] = route
        return result

    def advert_for(self, neighbor: str | None, max_hops: int, summarize: bool = False
                   ) -> list[CapAdvEntry]:
        """Entries of the CAP-ADV sent to ``neighbor`` (split horizon unless it is None).

        With ``summarize``, every branch whose known members are all reachable
        is advertised as one conservative ``branch/*`` entry instead of one
        entry per member (route summarisation, as with IP prefixes).
        """
        entries: dict[str, CapAdvEntry] = {}
        for prefix, hops in self.routes.items():
            usable = [r for nh, r in hops.items() if nh != neighbor and r.hops < max_hops]
            if not usable:
                continue
            best = min(usable, key=lambda r: r.est_latency_ms)
            entries[prefix] = CapAdvEntry(prefix, best.load, best.est_latency_ms,
                                          min(r.hops for r in usable), max(r.trust for r in usable))
        for branch, names in self._branches().items():
            wildcard = branch + SEP + WILDCARD
            if not summarize:
                # Expand a received summary back into the members we know, keeping
                # the best estimate per member: aggregation stays inside the core.
                w = entries.pop(wildcard, None)
                if w is not None:
                    for name in names:
                        if name not in entries or w.est_latency_ms < entries[name].est_latency_ms:
                            entries[name] = replace(w, capability=name)
            else:
                per_member = []
                for name in names:  # best entry serving each member (specific or wildcard)
                    options = [e for e in (entries.get(name), entries.get(wildcard)) if e]
                    if not options:
                        break
                    per_member.append(min(options, key=lambda e: e.est_latency_ms))
                else:
                    for name in names:
                        entries.pop(name, None)
                    entries[wildcard] = CapAdvEntry(
                        wildcard,
                        best_load=max(e.best_load for e in per_member),
                        est_latency_ms=max(e.est_latency_ms for e in per_member),
                        min_hops=max(e.min_hops for e in per_member),
                        max_trust=min(e.max_trust for e in per_member))
        return list(entries.values())

    def _branches(self) -> dict[str, list[str]]:
        """Known capability branches with at least two members (aggregation candidates).

        Sorted, because set iteration order varies between Python runs and the
        order of entries must not change the results (reproducibility).
        """
        members: dict[str, list[str]] = defaultdict(list)
        for name in sorted(self.known):
            if parent(name):
                members[parent(name)].append(name)
        return {b: names for b, names in members.items() if len(names) > 1}

    def aggregate_via(self, next_hop: str) -> None:
        """Merge the routes via ``next_hop`` into ``branch/*`` where that is sound (see module doc)."""
        for branch, names in self._branches().items():
            if not all(next_hop in self.routes.get(n, {}) for n in names):
                continue  # next_hop does not offer the whole branch: keep specific routes
            routes = [self.routes[n][next_hop] for n in names]
            for n in names:
                self._remove(n, next_hop)
            self.routes.setdefault(branch + SEP + WILDCARD, {})[next_hop] = Route(
                est_latency_ms=max(r.est_latency_ms for r in routes),
                hops=max(r.hops for r in routes),
                load=max(r.load for r in routes),
                trust=min(r.trust for r in routes),
                updated_ms=min(r.updated_ms for r in routes),
            )

    def size(self) -> int:
        """Number of (prefix, next hop) entries."""
        return sum(len(hops) for hops in self.routes.values())


class ControlPlane:
    """All routers' CRTs plus the periodic agent reports and CAP-ADV exchange."""

    def __init__(self, cfg: dict[str, Any], engine: Engine, topo: Topology,
                 agents: Sequence[Agent], metrics: Metrics) -> None:
        cap = cfg["cap"]
        self.engine, self.topo, self.agents, self.metrics = engine, topo, agents, metrics
        self.sizes = cfg["packets"]
        self.period_ms = cap["adv_period_ms"]
        self.timeout_ms = cap["adv_timeout_ms"]
        self.max_hops = cap["ttl"]
        self.split_horizon = cap["split_horizon"]
        self.aggregate = cap["aggregate"]
        self.data_size = cfg["users"]["size_bytes"]  # latency estimates are for a data packet
        self.crts = {r: CRT(r) for r in topo.graph.nodes}
        self._seq = 0
        self._last_seq: dict[tuple[str, str], int] = {}  # (receiver, sender) -> last seq_no

    def start(self) -> None:
        self.engine.schedule(0.0, self._tick)

    def report(self, agent: Agent) -> None:
        """Agent report to its router (local, no link delay).

        The DV metric is the *idle* response time: a load-driven metric would rise
        and fall every period, and rising metrics leave stale low estimates
        circulating in >=3-router loops (count-to-infinity). Load is carried
        separately (best_load); the data plane learns the current delay (Q-routing).
        """
        self.crts[agent.router].update(agent.capability, local_hop(agent), Route(
            agent.service_ms_mean, 0, agent.load(), agent.trust, self.engine.now))
        self.metrics.count_control("agent_report", agent_report_size(self.sizes))

    def move(self, agent: Agent, old_router: str) -> None:
        """Agent migration: the old router drops its local route as the agent detaches,
        and the agent announces itself to its new router at once. Nothing is
        re-addressed; the next CAP-ADVs spread the change (implicit withdrawal)."""
        if local_hop(agent) in self.crts[old_router].routes.get(agent.capability, {}):
            self.crts[old_router]._remove(agent.capability, local_hop(agent))
        if agent.alive:
            self.report(agent)

    def _tick(self) -> None:
        now = self.engine.now
        for agent in self.agents:  # 1. agent reports
            if agent.alive:
                self.report(agent)
        for crt in self.crts.values():  # 2. expiry
            crt.expire(now, self.timeout_ms)
        self._seq += 1
        for router, crt in self.crts.items():  # 3. CAP-ADV to every neighbour
            summarize = self.aggregate and self.topo.graph.nodes[router]["tier"] == "core"
            for neighbor in self.topo.neighbors(router):
                horizon = neighbor if self.split_horizon else None
                adv = CapAdv(router, self._seq, crt.advert_for(horizon, self.max_hops, summarize))
                size = cap_adv_size(self.sizes, len(adv.entries))
                self.metrics.count_control("cap_adv", size)
                self.engine.schedule(self.topo.link_delay(router, neighbor, size),
                                     self._receive, neighbor, adv)
        self.engine.schedule(self.period_ms, self._tick)

    def _receive(self, router: str, adv: CapAdv) -> None:
        sender = adv.origin_router
        if adv.seq_no <= self._last_seq.get((router, sender), -1):
            return  # stale
        self._last_seq[(router, sender)] = adv.seq_no
        crt = self.crts[router]
        crt.withdraw_missing(sender, {e.capability for e in adv.entries})
        link = self.topo.link_delay(router, sender, self.data_size)
        for e in adv.entries:
            if e.min_hops + 1 > self.max_hops:
                continue
            crt.update(e.capability, sender, Route(e.est_latency_ms + link, e.min_hops + 1,
                                                   e.best_load, e.max_trust, self.engine.now))
        if self.aggregate and self.topo.graph.nodes[router]["tier"] == "core":
            crt.aggregate_via(sender)

    def crt_sizes(self) -> dict[str, int]:
        return {r: crt.size() for r, crt in self.crts.items()}
