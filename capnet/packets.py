"""Protocol data structures (fields mirror the protocol specification in the report).

So far: QoS. CAPHeader, CAPPacket and CapAdv (+ byte-size helpers) follow in
step 4 (CLAUDE.md section 8.1).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class QoS:
    """QoS constraints carried in every request (CAP header or baseline request)."""

    max_latency_ms: float
    min_trust: float = 0.0
    max_cost: float = float("inf")
