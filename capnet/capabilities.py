"""Hierarchical capability namespace: prefix matching, aggregation, popularity.

Capability names are '/'-separated paths such as ``vision/object_detection``.
A name ending in ``/*`` is a *prefix* that covers every capability below it,
e.g. ``vision/*`` covers ``vision/object_detection`` and ``vision/image_captioning``.
This plays the role of IP prefixes: CRT entries can be aggregated the same way.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np

SEP = "/"
WILDCARD = "*"


def parent(name: str) -> str:
    """``vision/object_detection`` -> ``vision``; ``vision/*`` -> ``vision``."""
    return name.rsplit(SEP, 1)[0] if SEP in name else ""


def covers(pattern: str, name: str) -> bool:
    """True if ``pattern`` (exact name or ``prefix/*``) includes ``name``."""
    if pattern == name:
        return True
    if pattern.endswith(SEP + WILDCARD):
        return name.startswith(pattern[:-1])  # keep the trailing '/' as a boundary
    return False


def matches(requested: str, advertised: str) -> bool:
    """Can a route advertised for ``advertised`` serve a request for ``requested``?

    Either side may be a prefix: an aggregate route ``vision/*`` serves a request
    for ``vision/object_detection``, and a request for "any vision agent"
    (``vision/*``) is served by a route to ``vision/object_detection``.
    """
    return covers(advertised, requested) or covers(requested, advertised)


def aggregate(names: Iterable[str]) -> list[str]:
    """Merge names that share a parent into ``parent/*`` (like IP prefix aggregation).

    A branch with a single member is kept as-is: aggregating it would only make
    the entry less specific without saving space. Output is sorted (deterministic).
    """
    groups: dict[str, set[str]] = defaultdict(set)
    for name in names:
        groups[parent(name)].add(name)
    result: list[str] = []
    for branch, members in groups.items():
        if branch and len(members) > 1:
            result.append(branch + SEP + WILDCARD)
        else:
            result.extend(members)
    return sorted(result)


@dataclass(frozen=True)
class Catalog:
    """The set of capabilities in the simulation with their service times and popularity."""

    names: tuple[str, ...]           # in popularity order (rank 1 first)
    base_service_ms: dict[str, float]
    popularity: np.ndarray           # request probability per name, Zipf-like

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> Catalog:
        services = cfg["capabilities"]["base_service_ms"]
        names = tuple(services)
        ranks = np.arange(1, len(names) + 1, dtype=float)
        weights = ranks ** -cfg["capabilities"]["zipf_s"]
        return cls(names, dict(services), weights / weights.sum())

    def sample(self, rng: np.random.Generator) -> str:
        """Draw a capability according to the popularity distribution."""
        return self.names[rng.choice(len(self.names), p=self.popularity)]
