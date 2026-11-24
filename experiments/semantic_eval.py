"""Step 9: semantic front-end (CLAUDE.md section 12).

1. Matching quality of the configured matcher on the held-out intents:
   accuracy, rejection of out-of-domain intents and the measured time per
   query -> ``results/semantic_accuracy.csv`` and ``semantic_confusion.csv``.
2. ``cap_q_semantic`` on the four scenarios (seeds 1..N), to compare with
   ``cap_q`` in ``summary_all.csv`` -> ``runs_semantic.csv``, ``summary_semantic.csv``.

Usage: python -m experiments.semantic_eval --seeds 10
"""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from capnet.semantic import build_matcher, evaluate
from capnet.simulation import load_config
from experiments.run_all import SCENARIOS
from experiments.run_scenario import run_one, summarize

METHOD = "cap_q_semantic"


def matching_quality(out: Path) -> dict:
    s = load_config("configs/base.yaml")["semantic"]
    result = evaluate(build_matcher(s["model"], s["similarity_threshold"]))
    pd.DataFrame(result.pop("confusion"), columns=["true", "predicted"]).fillna("no match") \
        .to_csv(out / "semantic_confusion.csv", index=False)
    pd.DataFrame([result]).to_csv(out / "semantic_accuracy.csv", index=False)
    return result


def run_semantic(seeds: int = 10, out: str | Path = "results", jobs: int | None = None,
                 overrides: dict | None = None) -> pd.DataFrame:
    """``cap_q_semantic`` on every scenario; ``overrides`` updates ``cfg["sim"]``."""
    tasks = []
    for scenario in SCENARIOS:
        cfg = load_config(f"configs/{scenario}.yaml")
        cfg["sim"].update(overrides or {})
        tasks += [(cfg, METHOD, seed, None) for seed in range(1, seeds + 1)]
    jobs = jobs or min(len(tasks), os.cpu_count() or 1)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        runs = pd.DataFrame(pool.map(run_one, *zip(*tasks)))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out / "runs_semantic.csv", index=False)
    summary = pd.concat([summarize(g) for _, g in runs.groupby("scenario", sort=False)])
    summary.to_csv(out / "summary_semantic.csv", index=False)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Semantic front-end: matching quality + cap_q_semantic.")
    p.add_argument("--seeds", type=int, default=10, help="seeds 1..N")
    p.add_argument("--jobs", type=int, default=None, help="worker processes (default: all cores)")
    p.add_argument("--out", default="results")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    print("matching:", matching_quality(out))
    summary = run_semantic(a.seeds, out, a.jobs)
    fails = [c for c in summary.columns if c.startswith("fail_")]
    cols = ["scenario", "success_rate", "latency_mean_ms", "directory_mean_ms"] + fails
    print(summary[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
