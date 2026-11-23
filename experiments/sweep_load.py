"""Load sweep: offered load vs latency and success (CLAUDE.md section 10).

Runs the ``normal`` scenario (no hotspot, failure or mobility) for every
``users.load_factor`` in ``--loads`` x methods x seeds 1..N. All runs go to one
process pool; results do not depend on the number of workers.

Outputs (``--out``, default ``results/``):
* ``runs_sweep_load.csv``     one row per (load, method, seed);
* ``summary_sweep_load.csv``  one row per (load, method): mean and 95% CI.

Usage: python -m experiments.sweep_load --seeds 5
"""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from capnet.simulation import deep_merge, load_config
from experiments.run_scenario import METHODS, run_one, summarize

LOADS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)


def sweep_load(config: str | Path = "configs/normal.yaml", loads: Sequence[float] = LOADS,
               methods: Sequence[str] = METHODS, seeds: int = 5, out: str | Path = "results",
               jobs: int | None = None, overrides: dict[str, Any] | None = None) -> pd.DataFrame:
    """Run the sweep; write and return the per-(load, method) summary.

    ``overrides`` updates ``cfg["sim"]`` (e.g. a shorter ``sim_time_ms`` for tests).
    """
    base = load_config(config)
    base["sim"].update(overrides or {})
    cfgs = {x: deep_merge(base, {"users": {"load_factor": x}}) for x in loads}
    tasks = [(cfgs[x], m, s, None) for x in loads for m in methods for s in range(1, seeds + 1)]
    jobs = jobs or min(len(tasks), os.cpu_count() or 1)
    if jobs == 1:
        rows = [run_one(*t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            rows = list(pool.map(run_one, *zip(*tasks)))  # keeps task order
    for row, (cfg, *_) in zip(rows, tasks):
        row["load_factor"] = cfg["users"]["load_factor"]
    runs = pd.DataFrame(rows)
    summary = pd.concat(
        [summarize(g).assign(load_factor=x) for x, g in runs.groupby("load_factor", sort=True)],
        ignore_index=True)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out / "runs_sweep_load.csv", index=False)
    summary.to_csv(out / "summary_sweep_load.csv", index=False)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Sweep the offered load for several methods.")
    p.add_argument("--config", default="configs/normal.yaml")
    p.add_argument("--loads", nargs="+", type=float, default=list(LOADS))
    p.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    p.add_argument("--seeds", type=int, default=5, help="seeds 1..N")
    p.add_argument("--jobs", type=int, default=None, help="worker processes (default: all cores)")
    p.add_argument("--out", default="results")
    a = p.parse_args()
    s = sweep_load(a.config, a.loads, a.methods, a.seeds, a.out, a.jobs)
    print(s.pivot(index="load_factor", columns="method", values="success_rate").round(3))


if __name__ == "__main__":
    main()
