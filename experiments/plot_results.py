"""Figures for the report: results/*.csv -> results/figures/*.png|pdf.

So far only ``fig_topology``; result plots are added in step 7.
Usage: python -m experiments.plot_results [--config configs/base.yaml]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # file output only, no display needed
import matplotlib.pyplot as plt  # noqa: E402

from capnet.agents import place_agents  # noqa: E402
from capnet.capabilities import Catalog  # noqa: E402
from capnet.engine import Engine  # noqa: E402
from capnet.simulation import load_config, make_streams  # noqa: E402
from capnet.topology import Topology  # noqa: E402

FIG_DIR = Path("results/figures")


def save_figure(fig: plt.Figure, name: str) -> None:
    """Save as 300 dpi PNG and as PDF (vector) for the report."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_topology(cfg: dict) -> None:
    """Topology and agent placement exactly as the simulation builds them for this seed."""
    streams = make_streams(cfg["sim"]["seed"])
    topo = Topology.from_config(cfg, streams["topology"])
    agents = place_agents(cfg, Catalog.from_config(cfg), topo, Engine(), streams["agents"])
    fig, ax = plt.subplots(figsize=(9, 4.5))
    topo.draw(agents, ax=ax)
    save_figure(fig, "fig_topology")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/base.yaml")
    args = parser.parse_args()
    plot_topology(load_config(args.config))


if __name__ == "__main__":
    main()
