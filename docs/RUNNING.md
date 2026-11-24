# Running the simulation

Step-by-step guide: what to run, in which order, what each step produces and how long it takes.
All commands are run from the repository root. Times were measured on a 12-core laptop; every
script spreads its runs over all cores (`--jobs N` to limit), so expect proportionally longer on
fewer cores.

## 0. One-time setup

```bash
python -m venv .venv
# Windows:      .venv\Scripts\activate
# Linux/macOS:  source .venv/bin/activate
pip install -r requirements.txt
```

Windows console: the summaries print `±`. If it shows up as `�`, run `chcp 65001` once in the
terminal (or set `PYTHONIOENCODING=utf-8`).

## 1. Check that everything works (~45 s)

```bash
pytest -q
```

All tests must pass (85 at the time of writing). They cover the engine, the model, the CRT and
Q-routing, end-to-end invariants (every request is closed exactly once, the same seed gives the
same result) and short runs of every experiment script.

## 2. Full pipeline, in order

| # | Command | Time | Writes to `results/` | Needed by |
|---|---|---|---|---|
| 1 | `python -m experiments.run_all --seeds 10` | ~6–7 min | `runs_<scenario>.csv`, `summary_<scenario>.csv`, `summary_all.csv`, `summary_table.md`, `raw/` (~210 MB) | almost every figure |
| 2 | `python -m experiments.sweep_load --seeds 5` | ~6 min | `runs_sweep_load.csv`, `summary_sweep_load.csv` | `fig_load_sweep` |
| 3 | `python -m experiments.ablation --seeds 5` | ~9 min | `runs_<study>.csv`, `summary_<study>.csv` for `alpha_eps`, `adv_period`, `aggregation`, `scale` | `fig_ablation_alpha_eps`, `fig_adv_period`, `fig_crt_size` |
| 4 | `python -m experiments.semantic_eval --seeds 10` | ~2 min | `semantic_accuracy.csv`, `semantic_confusion.csv`, `runs_semantic.csv`, `summary_semantic.csv` | `fig_semantic` |
| 5 | `python -m experiments.plot_results` | ~10 s | `figures/*.png` + `*.pdf`, `failover_time.csv` | — |

Steps 1–4 are independent of each other; step 5 must come last. `plot_results` skips (with a
message) every figure whose input file is missing, so it can also be run after only some of the
steps. Step 1 is the only one that writes `results/raw/` (per-request records, not committed to
git); the CDF, failure, mobility and convergence figures need it.

The committed `results/` already contain the outputs of all steps (10 seeds), so re-running is
only needed after changing code or configs.

## 3. Smaller runs

**One scenario, chosen methods:**

```bash
python -m experiments.run_scenario --config configs/heavy.yaml --methods ip_directory cap_q --seeds 10
```

Scenarios: `configs/normal.yaml`, `heavy.yaml`, `failure.yaml`, `mobility.yaml`. Methods:
`ip_directory`, `ip_directory_lb`, `cap_static`, `cap_q` (default: these four) and
`cap_q_semantic`.

**Quick demo without touching the committed results (~25 s):**

```bash
python -m experiments.run_scenario --config configs/normal.yaml --seeds 2 --no-raw --out demo_out
```

It prints success rate, mean and p95 latency, hops and Jain index per method (mean ± 95% CI over
the seeds) and writes the CSVs to `demo_out/`. Note that `--out` changes where results go, but
`plot_results` always reads `results/`.

**A single simulation from Python (~8 s):**

```python
from capnet.simulation import Simulation, load_config

cfg = load_config("configs/heavy.yaml")
cfg["sim"]["seed"] = 3
metrics = Simulation(cfg, "cap_q").run()
print(metrics.summary())          # success_rate, latency_*, hops_mean, jain, fail_<reason>, ...
records = metrics.rows()          # one dict per request
```

**Only some ablation studies:**

```bash
python -m experiments.ablation --seeds 5 --studies aggregation scale
```

## 4. Changing parameters

Every parameter is in `configs/base.yaml` (with comments); a scenario file overrides only what it
changes. To try a variant, copy a scenario file, change it, and pass it with `--config`. Examples:

| What | Key |
|---|---|
| Offered load | `users.load_factor` (utilisation of the bottleneck capability) |
| Simulation length / warm-up | `sim.sim_time_ms`, `sim.warmup_ms` |
| Q-routing | `cap.q.alpha`, `cap.q.epsilon`, `cap.q.penalty_ms` |
| Control plane | `cap.adv_period_ms`, `cap.adv_timeout_ms`, `cap.aggregate` |
| Baseline fairness knobs | `baseline.dns_ttl_ms`, `baseline.health_check_period_ms` |
| Failure / mobility | `failure.*`, `users.handover_interval_ms`, `migration.*` |

`scenario:` in the file names the output files (`summary_<scenario>.csv`), so give a copied
scenario a new name or it overwrites the original's results.

## 5. Reproducibility

A run is fully determined by its config and seed: the same seed gives bit-identical records.
Seeds are 1..N for `--seeds N`. Each simulation derives separate random streams (topology, agents,
users, radio, routing, migration, semantic) from its seed, so all methods see exactly the same
topology, agents and requests; only the routing differs.
