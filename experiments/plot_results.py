"""Figures for the report: results/*.csv (+ results/raw) -> results/figures/*.png|pdf.

Inputs come from ``run_all`` (summary_*.csv, raw/<scenario>/*.csv.gz),
``sweep_load`` (summary_sweep_load.csv), ``ablation`` (summary_<study>.csv) and
``semantic_eval`` (summary_semantic.csv, semantic_confusion.csv). A figure whose
input is missing is skipped with a message. Every method has the same colour, marker and line
style in every figure. Also writes ``failover_time.csv`` (CLAUDE.md section 8.4).

Usage: python -m experiments.plot_results
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")  # file output only, no display needed
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from capnet.agents import place_agents  # noqa: E402
from capnet.capabilities import Catalog  # noqa: E402
from capnet.engine import Engine  # noqa: E402
from capnet.simulation import load_config, make_streams  # noqa: E402
from capnet.topology import Topology  # noqa: E402
from experiments.run_all import SCENARIOS  # noqa: E402
from experiments.run_scenario import ALL_METHODS as METHODS  # noqa: E402

RESULTS = Path("results")
FIG_DIR = RESULTS / "figures"

# Fixed identity per method (colour-blind checked palette; markers and dashes are a
# second channel for print and CVD readers). The proposed method gets the strongest hue.
STYLE = {
    "cap_q":           {"color": "#2a78d6", "marker": "o", "ls": "-",  "label": "CAP + Q-routing (cap_q)"},
    "ip_directory":    {"color": "#eb6834", "marker": "s", "ls": "--", "label": "IP + directory (ip_directory)"},
    "cap_static":      {"color": "#1baf7a", "marker": "^", "ls": "-.", "label": "CAP static (cap_static)"},
    "ip_directory_lb": {"color": "#eda100", "marker": "D", "ls": ":",  "label": "IP + directory, round robin (ip_directory_lb)"},
    "cap_q_semantic":  {"color": "#6250d6", "marker": "v", "ls": "-",  "label": "cap_q + free-text intents (cap_q_semantic)"},
}
# Latency components, in the order a request meets them (stacked bottom -> top).
COMPONENTS = {
    "access":    (("access_mean_ms",), "Radio access", "#b5b4ae", ""),
    "directory": (("directory_mean_ms",), "Directory lookup", "#e87ba4", "//"),
    "network":   (("forward_mean_ms", "return_mean_ms"), "Network (forward + return)", "#6250d6", ""),
    "queue":     (("queue_mean_ms",), "Queueing at agent", "#008300", "\\\\"),
    "service":   (("service_mean_ms",), "Service", "#e34948", ""),
}
# Control message kinds (fig_control_overhead): CAP kinds cool, directory kinds warm.
CONTROL = {
    "cap_adv":      ("CAP-ADV (router to router)", "#6250d6", ""),
    "agent_report": ("Agent report (agent to router)", "#b5b4ae", ""),
    "q_ack":        ("Q-routing ack", "#008300", "\\\\"),
    "directory":    ("Directory query + reply", "#e87ba4", "//"),
    "health_check": ("Directory health check", "#e34948", ""),
    "registration": ("Directory re-registration", "#7a3a00", ""),
}
# Aggregation off/on (fig_crt_size): label, colour, line style, marker.
AGG_STYLE = {False: ("Aggregation off", "#8f8e89", "--", "s"),
             True: ("Aggregation on (core keeps vision/*, ...)", "#6250d6", "-", "o")}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "lines.linewidth": 1.6, "lines.markersize": 4,
})


def save_figure(fig: plt.Figure, name: str) -> None:
    """Save as 300 dpi PNG and as PDF (vector) for the report."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def methods_in(df: pd.DataFrame) -> list[str]:
    return [m for m in METHODS if m in set(df["method"])]


def method_legend(fig: plt.Figure, methods: list[str], ncol: int = 2, lines: bool = False) -> None:
    """Shared legend above the axes (patches for bars, lines for curves)."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [Line2D([], [], color=STYLE[m]["color"], marker=STYLE[m]["marker"], ls=STYLE[m]["ls"],
                      label=STYLE[m]["label"]) if lines
               else Patch(facecolor=STYLE[m]["color"], label=STYLE[m]["label"]) for m in methods]
    fig.tight_layout()  # before placing the legend just above the axes
    fig.legend(handles=handles, loc="lower center", ncol=ncol, bbox_to_anchor=(0.5, 1.0))


# --- topology ------------------------------------------------------------------------------------

def plot_topology(cfg: dict[str, Any]) -> None:
    """Topology and agent placement exactly as the simulation builds them for this seed."""
    streams = make_streams(cfg["sim"]["seed"])
    topo = Topology.from_config(cfg, streams["topology"])
    agents = place_agents(cfg, Catalog.from_config(cfg), topo, Engine(), streams["agents"])
    fig, ax = plt.subplots(figsize=(9, 4.5))
    topo.draw(agents, ax=ax)
    save_figure(fig, "fig_topology")


# --- bar charts over the four scenarios (summary_all.csv) --------------------------------------

def grouped_bars(ax: plt.Axes, summary: pd.DataFrame, col: str, scale: float = 1.0,
                 fmt: str = "{:.0f}") -> None:
    """One group per scenario, one bar per method, 95% CI as error bars, value on top."""
    methods = methods_in(summary)
    scenarios = [s for s in SCENARIOS if s in set(summary["scenario"])]
    width = 0.8 / len(methods)
    for i, m in enumerate(methods):
        rows = summary[summary["method"] == m].set_index("scenario").loc[scenarios]
        x = np.arange(len(scenarios)) + (i - (len(methods) - 1) / 2) * width
        y, err = rows[col] * scale, rows[col + "_ci95"] * scale
        ax.bar(x, y, width * 0.92, color=STYLE[m]["color"], edgecolor="white", linewidth=0.8)
        ax.errorbar(x, y, yerr=err, fmt="none", ecolor=INK, elinewidth=0.8, capsize=2)
        for xi, yi, ei in zip(x, y, err):
            ax.text(xi, yi + ei, fmt.format(yi), ha="center", va="bottom", fontsize=6, color=MUTED)
    ax.set_xticks(np.arange(len(scenarios)), scenarios)
    ax.tick_params(axis="x", length=0)


def plot_bars(summary: pd.DataFrame) -> None:
    """fig_success_bar, fig_latency_bar and fig_jain (four scenarios x methods)."""
    methods = methods_in(summary)

    fig, ax = plt.subplots(figsize=(6.5, 3.0))
    grouped_bars(ax, summary, "success_rate", 100.0)
    ax.set_ylabel("Task success rate (%)")
    ax.set_ylim(0, 105)
    method_legend(fig, methods)
    save_figure(fig, "fig_success_bar")

    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.0))
    for ax, col, title in zip(axes, ("latency_mean_ms", "latency_p95_ms"), ("Mean", "95th percentile")):
        grouped_bars(ax, summary, col)
        ax.set_title(title)
    axes[0].set_ylabel("End-to-end latency (ms)")
    method_legend(fig, methods)
    save_figure(fig, "fig_latency_bar")

    fig, ax = plt.subplots(figsize=(6.5, 3.0))
    grouped_bars(ax, summary, "jain", fmt="{:.2f}")
    ax.set_ylabel("Jain fairness index of agent utilisation")
    ax.set_ylim(0, 1.1)
    method_legend(fig, methods)
    save_figure(fig, "fig_jain")


def plot_breakdown(summary: pd.DataFrame) -> None:
    """Stacked mean latency components per method, one panel per scenario."""
    methods = methods_in(summary)
    scenarios = [s for s in SCENARIOS if s in set(summary["scenario"])]
    fig, axes = plt.subplots(1, len(scenarios), figsize=(6.5, 3.2), sharey=True)
    for ax, sc in zip(np.atleast_1d(axes), scenarios):
        rows = summary[summary["scenario"] == sc].set_index("method").loc[methods]
        bottom = np.zeros(len(methods))
        for cols, label, color, hatch in COMPONENTS.values():
            h = rows[list(cols)].sum(axis=1).to_numpy()
            ax.bar(range(len(methods)), h, 0.7, bottom=bottom, color=color, hatch=hatch,
                   edgecolor="white", linewidth=1.0, label=label)
            bottom += h
        ax.set_title(sc)
        ax.set_xticks(range(len(methods)), methods, rotation=45, ha="right", fontsize=7)
        ax.tick_params(axis="x", length=0)
    np.atleast_1d(axes)[0].set_ylabel("Mean latency of answered requests (ms)")
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], loc="center left", bbox_to_anchor=(1.0, 0.55))
    fig.tight_layout()
    save_figure(fig, "fig_latency_breakdown")


# --- per-request records (results/raw) ---------------------------------------------------------

def load_raw(scenario: str) -> pd.DataFrame:
    """Every request record of a scenario, all methods and seeds (empty if not run)."""
    frames = []
    for path in sorted((RESULTS / "raw" / scenario).glob("*_seed*.csv.gz")):
        method, seed = path.name[:-len(".csv.gz")].rsplit("_seed", 1)
        frames.append(pd.read_csv(path, usecols=["capability", "created_ms", "e2e_ms", "success"])
                      .assign(method=method, seed=int(seed)))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def measured(raw: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    sim = cfg["sim"]
    return raw[(raw["created_ms"] >= sim["warmup_ms"]) & (raw["created_ms"] < sim["sim_time_ms"])]


def windowed(raw: pd.DataFrame, window_ms: float) -> pd.DataFrame:
    """Per method, seed and window (by creation time): success rate and mean latency."""
    w = raw.assign(t_s=(raw["created_ms"] // window_ms) * window_ms / 1000.0)
    return (w.groupby(["method", "seed", "t_s"])
            .agg(success=("success", "mean"), latency=("e2e_ms", "mean")).reset_index())


def timeline(ax: plt.Axes, win: pd.DataFrame, col: str, scale: float = 1.0) -> None:
    """Seed-averaged curve per method (window midpoints)."""
    mean = win.groupby(["method", "t_s"])[col].mean().reset_index()
    width_s = np.diff(np.sort(win["t_s"].unique()))[:1].sum() or 1.0
    for m in methods_in(win):
        d = mean[mean["method"] == m]
        ax.plot(d["t_s"] + width_s / 2, d[col] * scale, color=STYLE[m]["color"],
                ls=STYLE[m]["ls"], lw=1.4)
    ax.set_xlabel("Simulation time (s)")


def shade_warmup(ax: plt.Axes, cfg: dict[str, Any]) -> None:
    ax.axvspan(0, cfg["sim"]["warmup_ms"] / 1000.0, color=GRID, alpha=0.6, lw=0)
    ax.text(cfg["sim"]["warmup_ms"] / 2000.0, 0.02, "warm-up", transform=ax.get_xaxis_transform(),
            ha="center", va="bottom", fontsize=7, color=MUTED)


def plot_cdf(scenario: str, raw: pd.DataFrame, cfg: dict[str, Any]) -> None:
    """CDF of end-to-end latency over all answered requests (all seeds pooled)."""
    raw = measured(raw, cfg).dropna(subset=["e2e_ms"])
    fig, ax = plt.subplots(figsize=(4.5, 3.0))
    for m in methods_in(raw):
        x = np.sort(raw.loc[raw["method"] == m, "e2e_ms"].to_numpy())
        ax.plot(x, np.arange(1, len(x) + 1) / len(x), color=STYLE[m]["color"], ls=STYLE[m]["ls"])
    ax.set_xlim(0, float(raw["e2e_ms"].quantile(0.99)))
    ax.set_ylim(0, 1.0)
    ax.grid(axis="x")
    ax.set_xlabel("End-to-end latency (ms)")
    ax.set_ylabel("Fraction of answered requests")
    ax.set_title(f"{scenario} scenario")
    method_legend(fig, methods_in(raw), ncol=1, lines=True)
    save_figure(fig, f"fig_latency_cdf_{scenario}")


def failure_time_ms(cfg: dict[str, Any]) -> float:
    return cfg["failure"]["at_frac"] * cfg["sim"]["sim_time_ms"]


def failed_capability(cfg: dict[str, Any]) -> str:
    f = cfg["failure"]
    return Catalog.from_config(cfg).names[0] if f["capability"] == "most_popular" else f["capability"]


def failover_times(raw: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Failover time per method and seed (CLAUDE.md section 8.4), on the failed capability:
    time from the crash until the windowed success rate is back at ``recovery_fraction``
    of its pre-failure level (resolution: one window; NaN = never within the run)."""
    window, frac = cfg["metrics"]["window_ms"], cfg["metrics"]["recovery_fraction"]
    t_fail = failure_time_ms(cfg)
    rows = []
    win = windowed(measured(raw[raw["capability"] == failed_capability(cfg)], cfg), window)
    for (m, seed), g in win.groupby(["method", "seed"]):
        before = g[g["t_s"] * 1000 + window <= t_fail]["success"].mean()
        after = g[g["t_s"] * 1000 >= t_fail]
        ok = after[after["success"] >= frac * before]
        end = (ok["t_s"].iloc[0] * 1000 + window - t_fail) if len(ok) else np.nan
        rows.append({"method": m, "seed": seed, "pre_failure_success": before,
                     "failover_ms": end})
    return pd.DataFrame(rows)


def plot_failure(raw: pd.DataFrame, cfg: dict[str, Any]) -> None:
    """fig_failure_timeline and failover_time.csv (failed capability only)."""
    cap = failed_capability(cfg)
    win = windowed(raw[raw["capability"] == cap], cfg["metrics"]["window_ms"])
    fig, ax = plt.subplots(figsize=(6.5, 3.0))
    timeline(ax, win, "success", 100.0)
    shade_warmup(ax, cfg)
    t = failure_time_ms(cfg) / 1000.0
    ax.axvline(t, color=INK, lw=0.8, ls="-")
    label = " agent crashes" if cfg["failure"]["n_agents"] == 1 else " agents crash"
    ax.text(t, 1.0, label, transform=ax.get_xaxis_transform(), va="top", fontsize=7)
    ax.set_ylabel(f"Success rate of {cap} (%)")
    ax.set_ylim(0, 105)
    method_legend(fig, methods_in(win), lines=True)
    save_figure(fig, "fig_failure_timeline")

    ft = failover_times(raw, cfg)
    ft.to_csv(RESULTS / "failover_time.csv", index=False)
    print(ft.groupby("method", sort=False)["failover_ms"].describe()[["count", "mean", "50%", "max"]])


def plot_two_timelines(raw: pd.DataFrame, cfg: dict[str, Any], name: str, title: str,
                       window_ms: float | None = None, until_s: float | None = None) -> None:
    """Windowed mean latency (top) and success rate (bottom), whole run or the first ``until_s``."""
    if until_s is not None:
        raw = raw[raw["created_ms"] < until_s * 1000]
    win = windowed(raw, window_ms or cfg["metrics"]["window_ms"])
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(6.5, 4.2), sharex=True)
    timeline(top, win, "latency")
    timeline(bottom, win, "success", 100.0)
    for ax in (top, bottom):
        shade_warmup(ax, cfg)
    top.set_xlabel("")
    top.set_ylabel("Mean latency (ms)")
    bottom.set_ylabel("Success rate (%)")
    top.set_title(title)
    method_legend(fig, methods_in(win), lines=True)
    save_figure(fig, name)


# --- load sweep ----------------------------------------------------------------------------------

def plot_sweep(sweep: pd.DataFrame) -> None:
    """fig_load_sweep: offered load vs mean latency and vs success rate."""
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.0))
    for ax, col, scale, label in ((axes[0], "latency_mean_ms", 1.0, "Mean end-to-end latency (ms)"),
                                  (axes[1], "success_rate", 100.0, "Task success rate (%)")):
        for m in methods_in(sweep):
            d = sweep[sweep["method"] == m].sort_values("load_factor")
            x, y, e = d["load_factor"] * 100, d[col] * scale, d[col + "_ci95"] * scale
            ax.fill_between(x, y - e, y + e, color=STYLE[m]["color"], alpha=0.15, lw=0)
            ax.plot(x, y, color=STYLE[m]["color"], marker=STYLE[m]["marker"], ls=STYLE[m]["ls"])
        ax.set_xlabel("Offered load (% of bottleneck capacity)")
        ax.set_ylabel(label)
        ax.grid(axis="x")
    axes[1].set_ylim(0, 102)
    method_legend(fig, methods_in(sweep), lines=True)
    save_figure(fig, "fig_load_sweep")


# --- step 8: control overhead, ablation, aggregation and scale --------------------------------

def plot_control_overhead() -> None:
    """Control traffic per method (kB/s), stacked by message kind, one panel per scenario."""
    fig, axes = plt.subplots(1, len(SCENARIOS), figsize=(6.5, 2.8), sharey=True)
    handles: dict[str, Any] = {}
    for ax, scenario in zip(axes, SCENARIOS):
        runs = pd.read_csv(RESULTS / f"runs_{scenario}.csv")
        seconds = load_config(f"configs/{scenario}.yaml")["sim"]["sim_time_ms"] / 1000
        methods = methods_in(runs)
        bottom = np.zeros(len(methods))
        for kind, (label, color, hatch) in CONTROL.items():
            col = f"ctrl_bytes_{kind}"
            if col not in runs:
                continue
            y = np.array([runs.loc[runs["method"] == m, col].fillna(0).mean() for m in methods])
            y = y / seconds / 1000
            handles[label] = ax.bar(range(len(methods)), y, 0.7, bottom=bottom, color=color,
                                    hatch=hatch, edgecolor="white", linewidth=0.8)
            bottom += y
        for x, total in enumerate(bottom):
            ax.text(x, total, f"{total:.0f}", ha="center", va="bottom", fontsize=6, color=MUTED)
        ax.set_xticks(range(len(methods)), methods, rotation=45, ha="right", fontsize=7)
        ax.tick_params(axis="x", length=0)
        ax.set_title(scenario)
    axes[0].set_ylabel("Control traffic (kB/s, whole network)")
    fig.tight_layout()
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, 1.0), fontsize=7)
    save_figure(fig, "fig_control_overhead")


def plot_alpha_eps(s: pd.DataFrame) -> None:
    """cap_q success rate over the learning rate x exploration grid; the default is boxed."""
    q = load_config("configs/base.yaml")["cap"]["q"]
    scenarios = list(dict.fromkeys(s["scenario"]))
    fig, axes = plt.subplots(1, len(scenarios), figsize=(6.5, 2.8))
    for ax, scenario in zip(np.atleast_1d(axes), scenarios):
        grid = s[s["scenario"] == scenario].pivot(index="alpha", columns="epsilon",
                                                  values="success_rate") * 100
        lo, hi = grid.values.min(), grid.values.max()
        ax.imshow(grid.values, cmap="Blues", vmin=lo - (hi - lo) * 0.3, vmax=hi, aspect="auto")
        for (i, j), v in np.ndenumerate(grid.values):
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7,
                    color="white" if v > lo + (hi - lo) * 0.6 else INK)
        i, j = list(grid.index).index(q["alpha"]), list(grid.columns).index(q["epsilon"])
        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=INK, lw=1.4))
        ax.set_xticks(range(len(grid.columns)), [f"{e:g}" for e in grid.columns])
        ax.set_yticks(range(len(grid.index)), [f"{a:g}" for a in grid.index])
        ax.set_xlabel("Exploration rate ε")
        ax.set_ylabel("Learning rate α")
        ax.set_title(f"{scenario}: cap_q success rate (%)")
        ax.grid(False)
    fig.tight_layout()
    save_figure(fig, "fig_ablation_alpha_eps")


def plot_adv_period(s: pd.DataFrame) -> None:
    """CAP-ADV period: success vs control traffic (the control/performance trade-off)."""
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.8))
    periods = sorted(set(s["adv_period_ms"]))
    for m in methods_in(s):
        d = s[s["method"] == m].sort_values("adv_period_ms")
        st = dict(color=STYLE[m]["color"], marker=STYLE[m]["marker"], ls=STYLE[m]["ls"])
        y, e = d["success_rate"] * 100, d["success_rate_ci95"] * 100
        axes[0].fill_between(d["adv_period_ms"], y - e, y + e, color=st["color"], alpha=0.15, lw=0)
        axes[0].plot(d["adv_period_ms"], y, **st)
    # CAP-ADV traffic does not depend on the method (both run the same control plane)
    d = s[s["method"] == methods_in(s)[0]].sort_values("adv_period_ms")
    kbps = d["ctrl_bytes_cap_adv"] / d["sim_time_ms"]  # bytes per ms = kB/s
    axes[1].plot(d["adv_period_ms"], kbps, color=MUTED, marker="o")
    for x, y in zip(d["adv_period_ms"], kbps):
        axes[1].text(x, y * 1.12, f"{y:.0f}", ha="center", va="bottom", fontsize=6, color=MUTED)
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks(periods, [f"{p:g}" for p in periods])
        ax.minorticks_off()
        ax.set_xlabel("CAP-ADV period (ms, log scale)")
        ax.grid(axis="x")
    axes[0].set_ylabel("Task success rate (%)")
    axes[1].set_ylabel("CAP-ADV traffic (kB/s, log scale)")
    axes[1].set_yscale("log")
    axes[1].set_ylim(kbps.min() / 1.5, kbps.max() * 2)
    axes[1].yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    axes[1].set_title("same for both methods", fontsize=8, color=MUTED)
    method_legend(fig, methods_in(s), lines=True)
    save_figure(fig, "fig_adv_period")


def plot_crt_size(agg: pd.DataFrame, scale: pd.DataFrame | None) -> None:
    """CRT entries per router by tier (tiered topology), then vs network size (Waxman)."""
    fig, axes = plt.subplots(1, 3 if scale is not None else 1,
                             figsize=(6.5, 2.8) if scale is not None else (3.2, 2.8))
    axes = np.atleast_1d(axes)
    tiers = (("core", "Core"), ("agg", "Aggr."), ("edge", "Edge"))
    for k, g in enumerate((False, True)):
        label, color, _, _ = AGG_STYLE[g]
        row = agg[agg["aggregate"] == g].iloc[0]
        x = np.arange(len(tiers)) + (k - 0.5) * 0.38
        y = [row[f"crt_entries_{t}"] for t, _ in tiers]
        axes[0].bar(x, y, 0.36, color=color, edgecolor="white", linewidth=0.8, label=label)
        for xi, yi in zip(x, y):
            axes[0].text(xi, yi, f"{yi:.0f}", ha="center", va="bottom", fontsize=6, color=MUTED)
    axes[0].set_xticks(range(len(tiers)), [name for _, name in tiers])
    axes[0].tick_params(axis="x", length=0)
    axes[0].set_ylabel("CRT entries per router")
    axes[0].set_title("Tiered, 20 routers")
    if scale is not None:
        for g in (False, True):
            _, color, ls, marker = AGG_STYLE[g]
            d = scale[scale["aggregate"] == g].sort_values("n_routers")
            axes[1].errorbar(d["n_routers"], d["crt_entries_core"], yerr=d["crt_entries_core_ci95"],
                             color=color, ls=ls, marker=marker, capsize=2)
            axes[2].plot(d["n_routers"], d["ctrl_bytes_cap_adv"] / d["sim_time_ms"] / d["n_routers"],
                         color=color, ls=ls, marker=marker)
        axes[1].set_ylabel("CRT entries per core router")
        axes[2].set_ylabel("CAP-ADV traffic per router (kB/s)")
        for ax in axes[1:]:
            ax.set_xlabel("Routers")
            ax.set_title("Waxman topology")
            ax.set_xticks(sorted(set(scale["n_routers"])))
            ax.set_ylim(bottom=0)
            ax.grid(axis="x")
    fig.tight_layout()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, 1.0))
    save_figure(fig, "fig_crt_size")


# --- step 9: semantic front-end ---------------------------------------------------------------

def plot_semantic(confusion: pd.DataFrame, semantic: pd.DataFrame, summary: pd.DataFrame) -> None:
    """Held-out intent matching (confusion matrix) and its cost in task success."""
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.9), gridspec_kw={"width_ratios": [1.15, 1]})
    caps = list(dict.fromkeys(confusion["true"]))
    cols = caps + ["no match"]
    grid = pd.crosstab(confusion["true"], confusion["predicted"]).reindex(index=caps, columns=cols,
                                                                          fill_value=0)
    ax = axes[0]
    ax.imshow(grid.values, cmap="Blues", vmin=0, vmax=grid.values.max() * 1.3, aspect="auto")
    for (i, j), v in np.ndenumerate(grid.values):
        if v:
            ax.text(j, i, str(v), ha="center", va="center", fontsize=7,
                    color="white" if v > grid.values.max() * 0.6 else INK)
    short = [c.split("/")[-1].replace("_", " ") for c in caps]
    ax.set_xticks(range(len(cols)), short + ["no match"], rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(len(caps)), short, fontsize=7)
    ax.set_xlabel("Matched capability")
    ax.set_ylabel("Intended capability")
    acc = (confusion["true"] == confusion["predicted"]).mean()
    ax.set_title(f"Held-out intents (accuracy {acc:.0%})")
    ax.grid(False)
    both = pd.concat([summary[summary["method"] == "cap_q"], semantic])
    grouped_bars(axes[1], both, "success_rate", 100, fmt="{:.1f}")
    axes[1].set_ylabel("Task success rate (%)")
    method_legend(fig, methods_in(both), ncol=2)
    save_figure(fig, "fig_semantic")


# --- driver --------------------------------------------------------------------------------------

def run_if(path: Path, what: str, fn: Callable[[], None]) -> None:
    if path.exists():
        fn()
        print(f"done: {what}")
    else:
        print(f"skipped {what}: {path} not found")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/base.yaml", help="for fig_topology")
    args = parser.parse_args()
    plot_topology(load_config(args.config))

    summary_path = RESULTS / "summary_all.csv"
    run_if(summary_path, "bars + breakdown", lambda: (plot_bars(pd.read_csv(summary_path)),
                                                      plot_breakdown(pd.read_csv(summary_path))))
    run_if(RESULTS / "summary_sweep_load.csv", "load sweep",
           lambda: plot_sweep(pd.read_csv(RESULTS / "summary_sweep_load.csv")))
    run_if(RESULTS / "runs_normal.csv", "control overhead", plot_control_overhead)
    run_if(RESULTS / "summary_alpha_eps.csv", "alpha x epsilon",
           lambda: plot_alpha_eps(pd.read_csv(RESULTS / "summary_alpha_eps.csv")))
    run_if(RESULTS / "summary_adv_period.csv", "CAP-ADV period",
           lambda: plot_adv_period(pd.read_csv(RESULTS / "summary_adv_period.csv")))
    scale_path = RESULTS / "summary_scale.csv"
    run_if(RESULTS / "summary_aggregation.csv", "CRT size",
           lambda: plot_crt_size(pd.read_csv(RESULTS / "summary_aggregation.csv"),
                                 pd.read_csv(scale_path) if scale_path.exists() else None))

    run_if(RESULTS / "summary_semantic.csv", "semantic front-end",
           lambda: plot_semantic(pd.read_csv(RESULTS / "semantic_confusion.csv"),
                                 pd.read_csv(RESULTS / "summary_semantic.csv"),
                                 pd.read_csv(summary_path)))

    for scenario in SCENARIOS:
        raw = load_raw(scenario)
        if raw.empty:
            print(f"skipped {scenario} CDF/timelines: no raw records")
            continue
        cfg = load_config(f"configs/{scenario}.yaml")
        plot_cdf(scenario, raw, cfg)
        if scenario == "normal":
            # zoom on the start (fine windows): Q tables and CRTs start empty at t = 0
            plot_two_timelines(raw, cfg, "fig_convergence",
                               "Normal scenario, first 15 s: learning and convergence",
                               window_ms=250.0, until_s=15.0)
        elif scenario == "failure":
            plot_failure(raw, cfg)
        elif scenario == "mobility":
            plot_two_timelines(raw, cfg, "fig_mobility_timeline",
                               "Mobility scenario: UE handovers (mean 3 s) + agent migration (mean 10 s)")
        print(f"done: {scenario} CDF/timelines")


if __name__ == "__main__":
    main()
