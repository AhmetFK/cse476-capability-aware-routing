"""Per-request records, control-overhead counters and summary statistics.

Only requests created inside the measurement window [warmup_ms, sim_time_ms)
are summarised. Latency statistics use every request that received a reply
(on time or late); requests that never got one (timeout, rejection, lost to a
failure) count only in the success rate. This avoids rewarding a method for
dropping its slowest requests.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable

import numpy as np

# Latency components; for every replied request they sum to e2e_ms.
COMPONENTS = ("access_ms", "directory_ms", "forward_ms", "queue_ms", "service_ms", "return_ms")


@dataclass
class RequestRecord:
    """Everything measured about one request (one row of the raw CSV)."""

    req_id: int
    method: str
    capability: str
    user_id: int
    created_ms: float
    ingress: str = ""             # gNB where the request entered the network
    agent_id: str | None = None   # agent that finally served it
    hops: int = 0                 # router hops on the forward path
    access_ms: float = 0.0        # radio, UE <-> gNB (both directions)
    directory_ms: float = 0.0     # name resolution: directory round trip (baseline) or
                                  # intent matching at the ingress (cap_q_semantic)
    forward_ms: float = 0.0       # ingress gNB -> agent's router
    queue_ms: float = 0.0
    service_ms: float = 0.0
    return_ms: float = 0.0        # agent's router -> UE's current gNB
    e2e_ms: float = math.nan      # NaN if no reply was received
    success: bool = False
    reason: str | None = None     # failure reason (None on success)
    retries: int = 0
    closed: bool = False


def jain_index(values: Iterable[float]) -> float:
    """Jain's fairness index (sum x)^2 / (n * sum x^2); 1 = perfectly even."""
    x = np.asarray(list(values), dtype=float)
    if len(x) == 0 or not np.any(x):
        return 1.0
    return float(x.sum() ** 2 / (len(x) * (x * x).sum()))


@dataclass
class Metrics:
    """All records and counters of one simulation run."""

    warmup_ms: float
    end_ms: float
    records: list[RequestRecord] = field(default_factory=list)
    control_msgs: Counter = field(default_factory=Counter)   # kind -> messages
    control_bytes: Counter = field(default_factory=Counter)  # kind -> bytes
    utilization: dict[str, float] = field(default_factory=dict)        # agent_id -> utilisation
    agent_capability: dict[str, str] = field(default_factory=dict)     # agent_id -> capability

    def open(self, rec: RequestRecord) -> RequestRecord:
        self.records.append(rec)
        return rec

    def count_control(self, kind: str, n_bytes: int, n_msgs: int = 1) -> None:
        self.control_msgs[kind] += n_msgs
        self.control_bytes[kind] += n_bytes

    def measured(self) -> list[RequestRecord]:
        return [r for r in self.records if self.warmup_ms <= r.created_ms < self.end_ms]

    def jain(self) -> float:
        """Jain index of agent utilisation per capability, averaged over capabilities."""
        per_cap: dict[str, list[float]] = defaultdict(list)
        for agent_id, util in self.utilization.items():
            per_cap[self.agent_capability[agent_id]].append(util)
        return float(np.mean([jain_index(v) for v in per_cap.values()])) if per_cap else 1.0

    def summary(self) -> dict[str, Any]:
        """Summary metrics of the measurement window (one row of runs_<scenario>.csv)."""
        recs = self.measured()
        replied = [r for r in recs if not math.isnan(r.e2e_ms)]
        lat = np.array([r.e2e_ms for r in replied])
        pct = (lambda q: float(np.percentile(lat, q))) if len(lat) else (lambda q: math.nan)
        out: dict[str, Any] = {
            "requests": len(recs),
            "success_rate": sum(r.success for r in recs) / len(recs) if recs else math.nan,
            "latency_mean_ms": float(lat.mean()) if len(lat) else math.nan,
            "latency_p50_ms": pct(50),
            "latency_p95_ms": pct(95),
            "latency_p99_ms": pct(99),
            "hops_mean": float(np.mean([r.hops for r in replied])) if replied else math.nan,
            "retries_mean": float(np.mean([r.retries for r in recs])) if recs else math.nan,
            "jain": self.jain(),
            "control_msgs": sum(self.control_msgs.values()),
            "control_bytes": sum(self.control_bytes.values()),
        }
        for c in COMPONENTS:
            out[c.replace("_ms", "_mean_ms")] = (float(np.mean([getattr(r, c) for r in replied]))
                                                 if replied else math.nan)
        for reason, n in Counter(r.reason for r in recs if not r.success).items():
            out[f"fail_{reason}"] = n
        return out

    def rows(self) -> list[dict[str, Any]]:
        """All records as dicts (for pandas / CSV)."""
        return [asdict(r) for r in self.records]
