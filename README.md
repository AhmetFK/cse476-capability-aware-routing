# cse476-capability-aware-routing
AI-native network layer that forwards packets by agent capability instead of IP address — CSE 476/575 Term Project (Fall 2026)

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pytest -q
```

## Running experiments

```bash
# one scenario, chosen methods, seeds 1..10 (uses all CPU cores; --jobs to limit)
python -m experiments.run_scenario --config configs/heavy.yaml --methods ip_directory cap_static cap_q --seeds 10
# all four scenarios -> results/summary_<scenario>.csv, summary_all.csv, summary_table.md
python -m experiments.run_all --seeds 10
# offered load 20%..100% -> results/summary_sweep_load.csv
python -m experiments.sweep_load --seeds 5
# step 8: alpha x epsilon, CAP-ADV period, aggregation, Waxman scale -> results/summary_<study>.csv
python -m experiments.ablation --seeds 5
python -m experiments.semantic_eval --seeds 10
# every figure -> results/figures/*.png|pdf (+ results/failover_time.csv)
python -m experiments.plot_results
```

Per-request records go to `results/raw/` (not committed; needed for CDF/timeline figures).

Project guide and design decisions: see `CLAUDE.md`.
