"""Run the CAAR scenarios with the Sionna-based radio access model.

The simulator in ``capnet/`` is not changed: ``SionnaSimulation`` overrides
only the radio part of ``capnet.simulation``: each UE gets a position (hence
UL/DL SINR) in its cell, redrawn after every handover, and every radio transfer
takes ``RadioModel.delay`` instead of the fixed ``radio_ms +- radio_jitter_ms``.
Everything else (topology, agents, routing methods, metrics) is the original code.

Usage (from the repository root):
    python sionna_radio/run_sionna_radio.py --seeds 10
    RADIO_CFG=sionna_radio/radio_edge.yaml python sionna_radio/run_sionna_radio.py --seeds 10 --out sionna_radio/results_edge
Outputs: sionna_radio/results/summary_<scenario>.csv and runs_<scenario>.csv
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))  # capnet/ and experiments/ live in the repository root

from capnet.simulation import Simulation, load_config
from experiments.run_scenario import METHODS, run_many, summarize
from radio_model import RadioModel

RADIO = RadioModel(Path(os.environ.get("RADIO_CFG", HERE / "radio.yaml")))


class SionnaSimulation(Simulation):
    """capnet Simulation whose radio delays come from the Sionna link model."""

    def __init__(self, cfg, method):
        super().__init__(cfg, method)
        self._seed = cfg["sim"]["seed"]
        self._geo: dict[int, tuple[int, float, float]] = {}  # UE -> (handovers, UL SINR, DL SINR)
        self._ctx: tuple[int, str] | None = None            # (UE, "ul" | "dl" | "query")
        self._query_ul = True
        self.radio_samples: list[float] = []

    def _sinr(self, uid: int) -> tuple[float, float]:
        ue = self.users.ues[uid]
        g = self._geo.get(uid)
        if g is None or g[0] != ue.handovers:   # new cell (or first use): new position
            # seeded by (seed, UE, handover count): the same for every routing method
            rng = np.random.default_rng([self._seed, uid, ue.handovers])
            self._geo[uid] = g = (ue.handovers, *RADIO.position_sinr(rng))
        return g[1], g[2]

    def radio_delay(self) -> float:
        if self._ctx is None:                         # not expected; keep the original model
            return super().radio_delay()
        uid, kind = self._ctx
        ul, dl = self._sinr(uid)
        u, rng = self.cfg["users"], self.streams["radio"]
        if kind == "query":                           # directory lookup: query up, answer down
            up, self._query_ul = self._query_ul, not self._query_ul
            size = self.cfg["baseline"]["query_size_bytes"]
            d = RADIO.delay(size, ul if up else dl, up, rng)
        elif kind == "ul":
            d = RADIO.delay(u["size_bytes"], ul, True, rng)
        else:
            d = RADIO.delay(u["reply_size_bytes"], dl, False, rng)
        self.radio_samples.append(d)
        return d

    # Set the context (which UE, which direction) before the original code asks for a delay.
    def _on_request(self, req):
        self._ctx, self._query_ul = (req.user_id, "query"), True
        super()._on_request(req)

    def _timeout(self, req):
        self._ctx, self._query_ul = (req.user_id, "query"), True
        super()._timeout(req)

    def uplink(self, req, then, *args):
        self._ctx = (req.user_id, "ul")
        super().uplink(req, then, *args)

    def _task_finished(self, agent, task, completed):
        self._ctx = (task.payload.user_id, "dl")
        super()._task_finished(agent, task, completed)


def run_one(cfg, method, seed, _raw=None):
    cfg = {**cfg, "sim": {**cfg["sim"], "seed": seed}}
    sim = SionnaSimulation(cfg, method)
    row = {"scenario": cfg["scenario"], "method": method, "seed": seed}
    row.update(sim.run().summary())
    r = np.array(sim.radio_samples)
    row.update(radio_mean_ms=r.mean(), radio_p95_ms=np.percentile(r, 95))
    return row


if __name__ == "__main__":
    import experiments.run_scenario as rs
    p = argparse.ArgumentParser()
    p.add_argument("--repo", default=str(ROOT), help="repository root (for configs/)")
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--scenarios", nargs="+", default=["normal", "heavy", "failure", "mobility"])
    p.add_argument("--out", default=str(HERE / "results"))
    a = p.parse_args()
    rs.run_one = run_one                      # run_many maps rs.run_one over the tasks
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for sc in a.scenarios:
        cfg = load_config(Path(a.repo) / "configs" / f"{sc}.yaml")
        runs = pd.DataFrame(run_many([(cfg, m, s, None) for m in METHODS for s in range(1, a.seeds + 1)]))
        runs.to_csv(out / f"runs_{sc}.csv", index=False)
        summ = summarize(runs)
        extra = runs.groupby("method", sort=False)[["radio_mean_ms", "radio_p95_ms"]].mean()
        summ = summ.join(extra, on="method")
        summ.to_csv(out / f"summary_{sc}.csv", index=False)
        print(summ[["method", "success_rate", "success_rate_ci95", "latency_mean_ms",
                    "access_mean_ms", "radio_mean_ms"]].to_string(index=False), flush=True)
