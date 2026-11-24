"""User equipment (UEs): Poisson request generation and gNB handover.

Each UE is attached to one gNB and sends requests as a Poisson process. A
request asks for a capability (drawn from the popularity distribution, or the
hotspot capability for UEs in the hot region) with QoS derived from the
capability's base service time. With mobility enabled, UEs hand over to a
neighbouring gNB after exponentially distributed intervals (random walk).
Request generation stops at ``stop_ms`` so that open requests can drain.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np

from capnet.agents import Agent
from capnet.capabilities import Catalog
from capnet.engine import Engine
from capnet.packets import QoS
from capnet.topology import Topology


@dataclass(eq=False)
class Request:
    """A task request sent by a UE (the payload of a CAP packet)."""

    req_id: int
    user_id: int
    capability: str
    qos: QoS
    size_bytes: int
    created_ms: float
    ingress: str  # gNB the UE was attached to when it sent the request


@dataclass
class UE:
    """User equipment and the gNB it is currently attached to."""

    user_id: int
    gnb: str
    handovers: int = 0


def offered_rate_per_ms(load_factor: float, catalog: Catalog, agents: Sequence[Agent]) -> float:
    """Total request rate (req/ms) at which the *bottleneck* capability runs at ``load_factor``.

    Capability c receives rate lambda * p_c and has capacity C_c = sum of
    n_servers / service_ms_mean over its agents, so its utilisation is
    rho_c = lambda * p_c / C_c. Choosing lambda = load_factor * min_c(C_c / p_c)
    gives rho_c <= load_factor for every capability (ideal load balancing).
    """
    capacity = {c: 0.0 for c in catalog.names}
    for agent in agents:
        capacity[agent.capability] += agent.capacity_per_ms
    return load_factor * min(capacity[c] / p for c, p in zip(catalog.names, catalog.popularity))


def max_latency_ms(cfg: dict[str, Any], catalog: Catalog, capability: str) -> float:
    """QoS deadline: base_service_ms * latency_factor + latency_slack_ms."""
    q = cfg["qos"]
    return catalog.base_service_ms[capability] * q["latency_factor"] + q["latency_slack_ms"]


def rate_per_user_ms(cfg: dict[str, Any], catalog: Catalog, agents: Sequence[Agent]) -> float:
    """Per-UE request rate: ``lambda_per_user`` (req/s) if set, else derived from ``load_factor``."""
    u = cfg["users"]
    if u["lambda_per_user"] is not None:
        return u["lambda_per_user"] / 1000.0
    return offered_rate_per_ms(u["load_factor"], catalog, agents) / u["n_users"]


class UserPopulation:
    """All UEs; calls ``on_request(request)`` whenever a UE sends a request."""

    def __init__(self, cfg: dict[str, Any], catalog: Catalog, topo: Topology, engine: Engine,
                 rng: np.random.Generator, rate_per_user_ms: float,
                 on_request: Callable[[Request], None], stop_ms: float = math.inf) -> None:
        self.cfg, self.catalog, self.topo = cfg, catalog, topo
        self.engine, self.rng = engine, rng
        self.rate = rate_per_user_ms
        self.on_request = on_request
        self.stop_ms = stop_ms
        self._ids = itertools.count()
        u = cfg["users"]
        self.ues = [UE(i, topo.gnbs[int(rng.integers(len(topo.gnbs)))])
                    for i in range(u["n_users"])]
        hot = cfg["hotspot"]
        if hot["enabled"] and hot["capability"] not in catalog.names:
            raise ValueError(f"unknown hotspot capability: {hot['capability']}")
        # consecutive gNBs (ring neighbours in the tiered topology) form the hot region
        self.hot_gnbs = set(topo.gnbs[:hot["n_gnbs"]]) if hot["enabled"] else set()

    def start(self) -> None:
        """Schedule each UE's first request (and first handover if mobility is on)."""
        for ue in self.ues:
            self.engine.schedule(self.rng.exponential(1.0 / self.rate), self._send, ue)
            if self.cfg["users"]["mobility"]:
                self._schedule_handover(ue)

    def gnb_of(self, user_id: int) -> str:
        """The UE's *current* gNB (replies are delivered here)."""
        return self.ues[user_id].gnb

    def _send(self, ue: UE) -> None:
        if self.engine.now >= self.stop_ms:
            return
        self.on_request(self._make_request(ue))
        self.engine.schedule(self.rng.exponential(1.0 / self.rate), self._send, ue)

    def _make_request(self, ue: UE) -> Request:
        hot = self.cfg["hotspot"]
        if ue.gnb in self.hot_gnbs and self.rng.random() < hot["fraction"]:
            cap = hot["capability"]
        else:
            cap = self.catalog.sample(self.rng)
        return Request(
            req_id=next(self._ids),
            user_id=ue.user_id,
            capability=cap,
            qos=QoS(max_latency_ms(self.cfg, self.catalog, cap), self.cfg["qos"]["min_trust"]),
            size_bytes=self.cfg["users"]["size_bytes"],
            created_ms=self.engine.now,
            ingress=ue.gnb,
        )

    def _schedule_handover(self, ue: UE) -> None:
        delay = self.rng.exponential(self.cfg["users"]["handover_interval_ms"])
        self.engine.schedule(delay, self._handover, ue)

    def _handover(self, ue: UE) -> None:
        targets = self.topo.gnb_neighbors[ue.gnb]
        if targets:
            ue.gnb = targets[int(self.rng.integers(len(targets)))]
            ue.handovers += 1
        self._schedule_handover(ue)
