"""Simulation set-up: configuration loading and random streams.

The Simulation class that wires topology, agents, users and a routing method
together follows in step 3 (CLAUDE.md section 7.5).
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import yaml

# Independent random streams, all derived from the one seed. Keeping them
# separate means e.g. the routing method's random choices do not shift the
# topology, agent placement or arrival times (common random numbers).
STREAMS = ("topology", "agents", "users", "routing")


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
