"""LaTeX rows for the Sionna table: success (%) with fixed radio vs the two Sionna radio models.

Usage (from the repository root): python sionna_radio/make_sionna_table.py [results] [sionna.tex]
Defaults: the repository's results/ folder and sionna_radio/results/sionna.tex.
Every number comes from the summary CSVs (mean and 95% CI over 10 seeds).
"""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
M = {"ip_directory": r"\texttt{ip\_directory}", "ip_directory_lb": r"\texttt{ip\_directory\_lb}",
     "cap_static": r"\texttt{cap\_static}", "cap_q": r"\texttt{cap\_q}"}
SCEN = ["normal", "heavy", "failure", "mobility"]


def load(paths):
    out = {}
    for p in paths:
        for r in csv.DictReader(open(p)):
            out[(r["scenario"], r["method"])] = r
    return out


results_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "results"
out_tex = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "results" / "sionna.tex"
fixed = load([results_dir / "summary_all.csv"])
small = load([HERE / "results" / f"summary_{s}.csv" for s in SCEN])
edge = load([HERE / "results_edge" / f"summary_{s}.csv" for s in SCEN])
lines = []
for sc in SCEN:
    for i, m in enumerate(M):
        cells = []
        for d in (fixed, small, edge):
            r = d[(sc, m)]
            cells.append(f"{100 * float(r['success_rate']):.1f}\\,$\\pm$\\,{100 * float(r['success_rate_ci95']):.1f}")
        lead = rf"\multirow{{4}}{{*}}{{{sc}}}" if i == 0 else ""
        lines.append(f"{lead} & {M[m]} & " + " & ".join(cells) + r" \\")
    if sc != SCEN[-1]:
        lines.append(r"\midrule")
out_tex.write_text("\n".join(lines) + "\n")
