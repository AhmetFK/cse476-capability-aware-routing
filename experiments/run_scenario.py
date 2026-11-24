"""Run one scenario for the selected methods over N seeds (CLAUDE.md section 10).

Every (method, seed) pair is an independent simulation; ``run_many`` spreads
them over worker processes (the results do not depend on the number of workers).

Outputs (``--out``, default ``results/``):
* ``runs_<scenario>.csv``     one row per (method, seed): all summary metrics
                              plus control overhead per message kind;
* ``summary_<scenario>.csv``  one row per method: mean and 95% confidence
                              half-width (Student t over seeds) of each metric;
* ``raw/<scenario>/<method>_seed<k>.csv.gz``  every request record, for the
                              CDF and timeline figures (not committed to git).

Usage:
    python -m experiments.run_scenario --config configs/normal.yaml \
        --methods ip_directory cap_static cap_q --seeds 10
"""

from __future__ import annotations

import argparse
import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Sequence

import pandas as pd
from scipy import stats

from capnet.simulation import Simulation, load_config

METHODS = ("ip_directory", "ip_directory_lb", "cap_static", "cap_q")  # main comparison
ALL_METHODS = METHODS + ("cap_q_semantic",)  # step 9, see experiments/semantic_eval.py
# Metrics reported as mean +/- CI in summary_<scenario>.csv
SUMMARY_METRICS = (
    "success_rate", "latency_mean_ms", "latency_p50_ms", "latency_p95_ms", "latency_p99_ms",
    "hops_mean", "retries_mean", "jain", "access_mean_ms", "directory_mean_ms",
    "forward_mean_ms", "queue_mean_ms", "service_mean_ms", "return_mean_ms",
    "control_msgs", "control_bytes",
)


def run_one(cfg: dict[str, Any], method: str, seed: int, raw_dir: Path | None) -> dict[str, Any]:
    """One simulation; returns its summary row (and writes the raw records if asked)."""
    cfg = {**cfg, "sim": {**cfg["sim"], "seed": seed}}
    sim = Simulation(cfg, method)
    metrics = sim.run()
    row: dict[str, Any] = {"scenario": cfg["scenario"], "method": method, "seed": seed}
    row.update(metrics.summary())
    if hasattr(sim.method, "cp"):  # CAP methods: CRT entries per router at the end, by tier
        sizes = pd.Series(sim.method.cp.crt_sizes())
        tiers = pd.Series({r: sim.topo.graph.nodes[r]["tier"] for r in sizes.index})
        row["crt_entries_mean"] = sizes.mean()
        for tier, s in sizes.groupby(tiers):
            row[f"crt_entries_{tier}"] = s.mean()
    for kind in sorted(metrics.control_msgs):
        row[f"ctrl_msgs_{kind}"] = metrics.control_msgs[kind]
        row[f"ctrl_bytes_{kind}"] = metrics.control_bytes[kind]
    if raw_dir is not None:
        raw_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(metrics.rows()).to_csv(raw_dir / f"{method}_seed{seed}.csv.gz", index=False)
    return row


Task = tuple[dict[str, Any], str, int, Path | None]  # (cfg, method, seed, raw_dir) for run_one


def run_many(tasks: Sequence[Task], jobs: int | None = None) -> list[dict[str, Any]]:
    """``run_one`` for every task, over ``jobs`` processes (default: all cores).

    Every task is an independent simulation, so the rows (returned in task
    order) do not depend on the number of workers.
    """
    jobs = jobs or min(len(tasks), os.cpu_count() or 1)
    if jobs == 1:
        return [run_one(*t) for t in tasks]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        return list(pool.map(run_one, *zip(*tasks)))


def ci95(values: pd.Series) -> float:
    """Half-width of the 95% confidence interval of the mean (Student t)."""
    v = values.dropna()
    if len(v) < 2:
        return math.nan
    return float(stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / math.sqrt(len(v)))


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    """Per method: ``<metric>`` (mean over seeds) and ``<metric>_ci95`` columns,
    plus the mean number of failures per reason (``fail_<reason>``)."""
    fails = sorted(c for c in runs.columns if c.startswith("fail_"))
    out = []
    for method, g in runs.groupby("method", sort=False):
        row: dict[str, Any] = {"scenario": g["scenario"].iloc[0], "method": method, "seeds": len(g)}
        for m in SUMMARY_METRICS:
            row[m], row[f"{m}_ci95"] = g[m].mean(), ci95(g[m])
        for m in fails:  # a reason missing from a run means 0 such failures
            row[m] = g[m].fillna(0).mean()
        out.append(row)
    return pd.DataFrame(out)


def run_scenario(config: str | Path, methods: Sequence[str] = METHODS, seeds: int = 10,
                 out: str | Path = "results", jobs: int | None = None, raw: bool = True,
                 overrides: dict[str, Any] | None = None) -> pd.DataFrame:
    """Run ``methods`` x seeds 1..``seeds`` on one scenario; write and return the summary.

    ``overrides`` updates ``cfg["sim"]`` (e.g. a shorter ``sim_time_ms`` for tests).
    """
    cfg = load_config(config)
    cfg["sim"].update(overrides or {})
    out = Path(out)
    scenario = cfg["scenario"]
    raw_dir = out / "raw" / scenario if raw else None
    tasks = [(cfg, m, s, raw_dir) for m in methods for s in range(1, seeds + 1)]
    runs = pd.DataFrame(run_many(tasks, jobs))
    out.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out / f"runs_{scenario}.csv", index=False)
    summary = summarize(runs)
    summary.to_csv(out / f"summary_{scenario}.csv", index=False)
    return summary


def print_summary(summary: pd.DataFrame) -> None:
    cols = ["success_rate", "latency_mean_ms", "latency_p95_ms", "hops_mean", "jain"]
    print(f"== {summary['scenario'].iloc[0]} ({int(summary['seeds'].iloc[0])} seeds)")
    for _, r in summary.iterrows():
        print(f"  {r['method']:16s}" + "".join(
            f"  {c.replace('_ms', '')}={r[c]:.3f}±{r[c + '_ci95']:.3f}" for c in cols))


def main() -> None:
    p = argparse.ArgumentParser(description="Run one scenario for several methods and seeds.")
    p.add_argument("--config", required=True, help="scenario file, e.g. configs/heavy.yaml")
    p.add_argument("--methods", nargs="+", default=list(METHODS), choices=ALL_METHODS)
    p.add_argument("--seeds", type=int, default=10, help="seeds 1..N")
    p.add_argument("--jobs", type=int, default=None, help="worker processes (default: all cores)")
    p.add_argument("--out", default="results")
    p.add_argument("--no-raw", action="store_true", help="skip per-request record files")
    a = p.parse_args()
    print_summary(run_scenario(a.config, a.methods, a.seeds, a.out, a.jobs, raw=not a.no_raw))


if __name__ == "__main__":
    main()
