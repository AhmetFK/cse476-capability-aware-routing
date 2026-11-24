"""Protocol data structures of the Capability Network Layer (CLAUDE.md section 8.1).

The fields mirror the protocol specification in the report, so this module is
a runnable reference of the wire format. On-the-wire field sizes come from
``packets`` in the config and are used for the control-overhead metrics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class QoS:
    """QoS constraints carried in every request (CAP header or baseline request)."""

    max_latency_ms: float
    min_trust: float = 0.0
    max_cost: float = float("inf")  # part of the header; not enforced in the simulation


@dataclass
class CAPHeader:
    """Replaces the destination IP address: *what* is wanted, not *where*."""

    capability: str          # requested capability (or result of semantic matching)
    intent: str | None       # optional free-text intent
    qos: QoS
    src_agent_id: str        # requesting UE / agent
    flow_id: int
    ttl: int                 # decremented at every router; 0 -> drop
    # Simulation-only helpers (not part of the protocol):
    hops: list[str] = field(default_factory=list)  # routers visited (loop avoidance, hop metric)
    created_ms: float = 0.0
    retries: int = 0


@dataclass
class CAPPacket:
    """A CAP packet: header + task payload."""

    header: CAPHeader
    payload: Any             # the task data; in the simulation, the Request object
    size_bytes: int          # payload size (header size is added on the wire)


@dataclass(frozen=True)
class CapAdvEntry:
    """Best route a router knows for one capability (or aggregate prefix)."""

    capability: str          # exact name or prefix such as "vision/*"
    best_load: float         # load of the agent behind the best route
    est_latency_ms: float    # expected time to task completion via the sender
    min_hops: int            # router hops from the sender to the nearest agent
    max_trust: float         # highest trust reachable via the sender


@dataclass
class CapAdv:
    """CAP-ADV: a router's periodic advertisement to one neighbour (full table)."""

    origin_router: str
    seq_no: int              # per-sender counter; stale (reordered) adverts are ignored
    entries: list[CapAdvEntry]


def cap_header_size(sizes: dict[str, Any], header: CAPHeader) -> int:
    """Bytes of a CAP header: fixed fields + optional UTF-8 intent text."""
    fixed = sum(sizes["cap_header"].values())
    return fixed + (len(header.intent.encode("utf-8")) if header.intent else 0)


def cap_adv_size(sizes: dict[str, Any], n_entries: int) -> int:
    """Bytes of a CAP-ADV message with ``n_entries`` entries."""
    adv = sizes["cap_adv"]
    return adv["origin_router"] + adv["seq_no"] + adv["entry_count"] + n_entries * sum(adv["entry"].values())


def agent_report_size(sizes: dict[str, Any]) -> int:
    """Bytes of an agent -> router report (one CAP-ADV entry + sender id)."""
    return sizes["cap_header"]["src_agent_id"] + sum(sizes["cap_adv"]["entry"].values())
