"""Figures for the Sionna radio experiment (written to figures/ next to this file).

fig_sionna_bler     BLER vs SNR per MCS (Sionna PUSCH, TDL-C)
fig_sionna_radio    CDF of one radio transfer: fixed 2 +- 1 ms model vs Sionna-based models
fig_sionna_success  success per scenario and method: fixed radio vs Sionna (small cells, degraded)
Usage (from the repository root): python sionna_radio/plot_sionna.py
The success figure also needs results/summary_all.csv (python -m experiments.run_all --seeds 10).
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from radio_model import RadioModel

HERE = Path(__file__).resolve().parent
COLORS = {"cap_q": "#2a78d6", "ip_directory": "#eb6834", "cap_static": "#1baf7a", "ip_directory_lb": "#eda100"}
METHODS = ["ip_directory", "ip_directory_lb", "cap_static", "cap_q"]
SCEN = ["normal", "heavy", "failure", "mobility"]
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    out = HERE / "figures"; out.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_bler():
    t = pd.read_csv(HERE / "bler_tdl.csv")
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    cmap = plt.get_cmap("viridis")
    mcs = sorted(t.mcs.unique())
    for i, m in enumerate(mcs):
        g = t[t.mcs == m].sort_values("snr_db")
        ax.semilogy(g.snr_db, g.bler.clip(lower=1e-3), "o-", ms=2.5, lw=1, color=cmap(i / max(1, len(mcs) - 1)),
                    label=f"MCS {m} (TBS {g.tbs_bits.iloc[0]})")
    ax.axhline(0.1, color="0.4", lw=0.7, ls="--")
    ax.set(xlabel="Average SNR (dB)", ylabel="Transport block error rate", ylim=(1e-3, 1.2))
    ax.legend(fontsize=5.5, frameon=False, ncol=2, loc="lower left")
    save(fig, "fig_sionna_bler")


def fig_radio():
    rm, rng = RadioModel(), np.random.default_rng(0)
    edge = RadioModel(HERE / "radio_edge.yaml")
    pos = [rm.position_sinr(rng) for _ in range(20000)]
    ul = np.sort([rm.delay(2000, u, True, rng) for u, _ in pos])
    dl = np.sort([rm.delay(1000, d, False, rng) for _, d in pos])
    pos_e = [edge.position_sinr(rng) for _ in range(20000)]
    ul_e = np.sort([edge.delay(2000, u, True, rng) for u, _ in pos_e])
    fixed = np.sort(rng.uniform(1.0, 3.0, 20000))
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    y = np.arange(1, 20001) / 20000
    ax.plot(fixed, y, color="0.5", ls=":", label="fixed model (2 ± 1 ms)")
    ax.plot(ul, y, color="#2a78d6", label="Sionna: uplink request (2000 B)")
    ax.plot(dl, y, color="#6250d6", ls="--", label="Sionna: downlink reply (1000 B)")
    ax.plot(ul_e, y, color="#d6452a", ls="-.", label="Sionna, degraded radio: uplink")
    ax.set(xscale="log", xlabel="One-way radio delay (ms)", ylabel="CDF")
    ax.legend(fontsize=6, frameon=False, loc="lower right")
    save(fig, "fig_sionna_radio")
    return {"ul_mean": ul.mean(), "ul_p95": np.percentile(ul, 95), "ul_p99": np.percentile(ul, 99),
            "dl_mean": dl.mean(), "dl_p95": np.percentile(dl, 95), "dl_p99": np.percentile(dl, 99),
            "ul_edge_mean": ul_e.mean(), "ul_edge_p50": np.percentile(ul_e, 50), "ul_edge_p95": np.percentile(ul_e, 95),
            "ul_p50": np.percentile(ul, 50), "dl_p50": np.percentile(dl, 50),
            "sinr_ul_p5": np.percentile([u for u, _ in pos], 5), "sinr_ul_p50": np.percentile([u for u, _ in pos], 50),
            "sinr_ul_edge_p5": np.percentile([u for u, _ in pos_e], 5), "sinr_ul_edge_p50": np.percentile([u for u, _ in pos_e], 50),
            "link_fail_ul": np.mean(ul > 50), "link_fail_ul_edge": np.mean(ul_e > 50)}


def fig_success(repo):
    """Fixed radio (light) vs Sionna small cells (mid) vs Sionna degraded radio (dark)."""
    fixed = pd.read_csv(Path(repo) / "results" / "summary_all.csv")
    load = lambda d: pd.concat([pd.read_csv(HERE / d / f"summary_{s}.csv") for s in SCEN])
    runs = [(fixed, 0.3, "fixed radio (2 ± 1 ms)"), (load("results"), 0.65, "Sionna, small cells"),
            (load("results_edge"), 1.0, "Sionna, degraded radio")]
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.3), sharey=True)
    w = 0.27
    for ax, sc in zip(axes, SCEN):
        for i, m in enumerate(METHODS):
            for k, (df, alpha, _) in enumerate(runs):
                r = df[(df.scenario == sc) & (df.method == m)].iloc[0]
                ax.bar(i + (k - 1) * w, 100 * r.success_rate, w * 0.95, color=COLORS[m], alpha=alpha,
                       yerr=100 * r.success_rate_ci95, error_kw={"elinewidth": 0.5, "capsize": 1, "ecolor": "0.3"})
        ax.set_title(sc, fontsize=8); ax.set_xticks(range(4))
        ax.set_xticklabels(["ip_dir", "ip_lb", "static", "cap_q"], rotation=45, fontsize=6)
    axes[0].set_ylabel("Task success (%)")
    from matplotlib.patches import Patch
    handles = [Patch(facecolor="0.25", alpha=alpha, label=label) for _, alpha, label in runs]
    fig.legend(handles=handles, fontsize=6, frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.07))
    save(fig, "fig_sionna_success")


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--repo", default=str(HERE.parent)); a = p.parse_args()
    fig_bler()
    stats = fig_radio(); pd.Series(stats).to_csv(HERE / "results" / "radio_delay_stats.csv")
    print(stats)
    if (HERE / "results" / "summary_mobility.csv").exists():
        fig_success(a.repo)
