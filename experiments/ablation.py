"""Step 8 studies: ablation, CRT aggregation, control overhead and scale (CLAUDE.md sections 8, 11).

Every study is a list of (label, config override, method) variants, run for seeds
1..N in one process pool (results do not depend on the number of workers):

* ``alpha_eps``   cap_q learning rate x exploration, normal and heavy scenarios;
* ``adv_period``  CAP-ADV period (timeout = 3 periods): control traffic vs performance;
* ``aggregation`` cap.aggregate off/on on the tiered topology: CRT size, CAP-ADV bytes;
* ``scale``       Waxman topologies of growing size, aggregation off/on (short runs:
                  only the converged CRT size and the control traffic matter).

Outputs: ``results/runs_<study>.csv`` (one row per run) and
``results/summary_<study>.csv`` (mean and 95% CI per variant).

Usage: python -m experiments.ablation --seeds 5 [--studies alpha_eps scale]
"""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd

from capnet.simulation import deep_merge, load_config
from experiments.run_scenario import ci95, run_one

ALPHAS = (0.1, 0.3, 0.5, 0.7)
EPSILONS = (0.0, 0.05, 0.1, 0.15)
ADV_PERIODS_MS = (20, 50, 100, 200, 500)
N_ROUTERS = (20, 50, 100, 200)
SCALE_SIM = {"sim_time_ms": 5_000, "warmup_ms": 1_000}
# Reported per variant (mean +/- CI); the CRT columns exist only for CAP methods.
METRICS = ("success_rate", "latency_mean_ms", "latency_p95_ms", "hops_mean", "jain",
           "ctrl_bytes_cap_adv", "ctrl_msgs_q_ack", "crt_entries_mean", "crt_entries_core",
           "crt_entries_agg", "crt_entries_edge")

Variant = tuple[dict[str, Any], dict[str, Any], str]  # (label columns, cfg override, method)


def variants(study: str) -> list[Variant]:
    if study == "alpha_eps":
        return [({"scenario": s, "alpha": a, "epsilon": e},
                 {"_scenario": s, "cap": {"q": {"alpha": a, "epsilon": e}}}, "cap_q")
                for s in ("normal", "heavy") for a in ALPHAS for e in EPSILONS]
    if study == "adv_period":
        return [({"method": m, "adv_period_ms": p},
                 {"cap": {"adv_period_ms": p, "adv_timeout_ms": 3 * p}}, m)
                for m in ("cap_static", "cap_q") for p in ADV_PERIODS_MS]
    if study == "aggregation":
        return [({"aggregate": g}, {"cap": {"aggregate": g}}, "cap_q") for g in (False, True)]
    if study == "scale":
        return [({"n_routers": n, "aggregate": g},
                 {"sim": SCALE_SIM, "cap": {"aggregate": g},
                  "topology": {"type": "waxman", "waxman": {"n_routers": n}}}, "cap_q")
                for n in N_ROUTERS for g in (False, True)]
    raise ValueError(f"unknown study {study!r}")


STUDIES = ("alpha_eps", "adv_period", "aggregation", "scale")


def run_study(study: str, seeds: int = 5, out: str | Path = "results", jobs: int | None = None,
              overrides: dict[str, Any] | None = None) -> pd.DataFrame:
    """Run one study; write and return its per-variant summary.

    ``overrides`` updates ``cfg["sim"]`` of every variant (e.g. shorter runs for tests).
    """
    tasks, labels = [], []
    for label, override, method in variants(study):
        override = dict(override)
        scenario = override.pop("_scenario", "normal")
        cfg = deep_merge(load_config(f"configs/{scenario}.yaml"), override)
        cfg["sim"].update(overrides or {})
        label = {**label, "sim_time_ms": cfg["sim"]["sim_time_ms"]}  # for per-second rates
        for seed in range(1, seeds + 1):
            tasks.append((cfg, method, seed, None))
            labels.append(label)
    jobs = jobs or min(len(tasks), os.cpu_count() or 1)
    if jobs == 1:
        rows = [run_one(*t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            rows = list(pool.map(run_one, *zip(*tasks)))  # keeps task order
    runs = pd.DataFrame([{**row, **label} for row, label in zip(rows, labels)])
    keys = list(labels[0])
    summary = []
    for values, g in runs.groupby(keys, sort=False):
        row = dict(zip(keys, values if isinstance(values, tuple) else (values,)), seeds=len(g))
        for m in METRICS:
            if m in g:
                row[m], row[f"{m}_ci95"] = g[m].mean(), ci95(g[m])
        summary.append(row)
    summary = pd.DataFrame(summary)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out / f"runs_{study}.csv", index=False)
    summary.to_csv(out / f"summary_{study}.csv", index=False)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Ablation, aggregation and scale studies (step 8).")
    p.add_argument("--studies", nargs="+", default=list(STUDIES), choices=STUDIES)
    p.add_argument("--seeds", type=int, default=5, help="seeds 1..N")
    p.add_argument("--jobs", type=int, default=None, help="worker processes (default: all cores)")
    p.add_argument("--out", default="results")
    a = p.parse_args()
    with pd.option_context("display.width", 200, "display.max_columns", 12):
        for study in a.studies:
            s = run_study(study, a.seeds, a.out, a.jobs)
            cols = [c for c in s.columns if not c.endswith("_ci95")][:10]
            print(f"== {study}\n{s[cols].round(3).to_string(index=False)}")


if __name__ == "__main__":
    main()
