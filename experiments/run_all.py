"""Run all four scenarios and write a report-ready table (CLAUDE.md sections 10-11).

Outputs, besides those of ``run_scenario`` for each scenario:
* ``summary_all.csv``   the four ``summary_<scenario>.csv`` files stacked;
* ``summary_table.md``  Markdown table, mean ± 95% CI, one row per scenario x method.

Usage: python -m experiments.run_all --seeds 10
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from experiments.run_scenario import METHODS, print_summary, run_scenario

SCENARIOS = ("normal", "heavy", "failure", "mobility")
# (column, header, digits; success rate is shown in %)
TABLE = (("success_rate", "Success (%)", 1), ("latency_mean_ms", "Mean latency (ms)", 1),
         ("latency_p95_ms", "p95 latency (ms)", 1), ("hops_mean", "Hops", 2),
         ("jain", "Jain index", 3))


def markdown_table(summary: pd.DataFrame) -> str:
    """Report table: one row per scenario x method, mean ± 95% CI."""
    lines = ["| Scenario | Method | " + " | ".join(h for _, h, _ in TABLE) + " |",
             "|---|---|" + "---|" * len(TABLE)]
    for _, r in summary.iterrows():
        cells = []
        for col, _, digits in TABLE:
            scale = 100.0 if col == "success_rate" else 1.0
            cells.append(f"{r[col] * scale:.{digits}f} ± {r[col + '_ci95'] * scale:.{digits}f}")
        lines.append(f"| {r['scenario']} | `{r['method']}` | " + " | ".join(cells) + " |")
    seeds = int(summary["seeds"].min())
    lines.append(f"\nMean ± 95% confidence half-width over {seeds} seeds "
                 "(Student t). Latency over every request that got a reply.")
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description="Run every scenario for several methods and seeds.")
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    p.add_argument("--scenarios", nargs="+", default=list(SCENARIOS), choices=SCENARIOS)
    p.add_argument("--jobs", type=int, default=None)
    p.add_argument("--out", default="results")
    p.add_argument("--no-raw", action="store_true")
    a = p.parse_args()
    summaries = []
    for scenario in a.scenarios:
        s = run_scenario(f"configs/{scenario}.yaml", a.methods, a.seeds, a.out, a.jobs,
                         raw=not a.no_raw)
        print_summary(s)
        summaries.append(s)
    out = Path(a.out)
    summary = pd.concat(summaries, ignore_index=True)
    summary.to_csv(out / "summary_all.csv", index=False)
    (out / "summary_table.md").write_text(markdown_table(summary), encoding="utf-8")
    print(f"wrote {out / 'summary_table.md'}")


if __name__ == "__main__":
    main()
