# cse476-capability-aware-routing

AI-native network layer that forwards packets by agent **capability** instead of IP address —
CSE 476/575 term project (Fall 2026, GTU).

A client does not want a particular machine but "any agent that can do object detection within
50 ms". The proposed **Capability Network Layer** replaces the destination IP address with the
requested capability and QoS constraints (CAP header). Routers learn which capabilities are
reachable through which neighbours from periodic advertisements (CAP-ADV → Capability Routing
Table, CRT) and choose among those directions with Q-routing (Boyan & Littman), learning the
current delay and load from packet feedback. Failover and mobility need no client involvement and
no re-addressing.

This repository is a small discrete-event simulation (Python, ~2100 lines in `capnet/` + ~1000 in `experiments/`) that compares the design
against IP routing + a central directory under normal load, heavy load with a hotspot, agent
failure, and user/agent mobility. The design decisions and their measurements are documented in
`CLAUDE.md` (project guide) and `history.txt` (decision log).

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pytest -q
```

Python 3.11+. `sentence-transformers` is optional; without it the semantic front-end uses TF-IDF.

## Methods

| Name | Description |
|---|---|
| `ip_directory` | Baseline: directory lookup (closest registered agent, cached for `dns_ttl_ms`) + shortest-path IP forwarding |
| `ip_directory_lb` | Stronger baseline: the directory round-robins over registered agents |
| `cap_static` | CAP addressing + CRT, lowest advertised estimate (skips loaded directions), same failover as `cap_q` |
| `cap_q` | **Proposed:** CAP + CRT + Q-routing + in-network failover |
| `cap_q_semantic` | `cap_q` with free-text intents mapped to capabilities at the ingress router |

## Running experiments

All parameters live in `configs/base.yaml`; scenario files (`normal`, `heavy`, `failure`,
`mobility`) override only what they change. Runs use seeds 1..N and are spread over all CPU cores
(`--jobs` to limit); results do not depend on the number of workers, and the same seed gives the
same result.

```bash
# one scenario, chosen methods
python -m experiments.run_scenario --config configs/heavy.yaml --methods ip_directory cap_static cap_q --seeds 10
# all four scenarios -> results/summary_<scenario>.csv, summary_all.csv, summary_table.md
python -m experiments.run_all --seeds 10
# offered load 20%..100% -> results/summary_sweep_load.csv
python -m experiments.sweep_load --seeds 5
# alpha x epsilon, CAP-ADV period, CRT aggregation, Waxman scale -> results/summary_<study>.csv
python -m experiments.ablation --seeds 5
# intent matching accuracy + cap_q_semantic on the four scenarios
python -m experiments.semantic_eval --seeds 10
# every figure -> results/figures/*.png|pdf (+ results/failover_time.csv)
python -m experiments.plot_results
```

Per-request records go to `results/raw/` (not committed; needed for the CDF and timeline figures,
so run `run_all` before `plot_results`). Step-by-step guide with outputs and run times:
[docs/RUNNING.md](docs/RUNNING.md).

## Repository layout

```
configs/       base.yaml + scenario overrides
capnet/        the simulation package
  engine.py        discrete-event engine (heapq)
  packets.py       CAP header, CAP-ADV message and their sizes in bytes
  capabilities.py  hierarchical capability names, prefix matching, aggregation
  topology.py      tiered core/aggregation/gNB topology (or Waxman), drawing
  agents.py        agent model: M/M/c-like queue, failures
  users.py         UEs: Poisson requests, hotspot, handover
  crt.py           Capability Routing Table + CAP-ADV distance-vector control plane
  qrouting.py      Q(capability, next hop) table and update rule
  router.py        cap_static / cap_q forwarding, learning and failover
  baseline.py      IP + directory baseline
  semantic.py      free-text intent -> capability matcher, cap_q_semantic
  metrics.py       per-request records, Jain index, summary statistics
  simulation.py    builds the world, request life cycle shared by all methods
experiments/   scenario runners, load sweep, ablation, semantic evaluation, figures
sionna_radio/  rerun of the scenarios with a 5G NR radio model from Sionna (own README)
results/       summary CSVs, summary_table.md, figures/
tests/         pytest suite
```

## Results

`results/summary_table.md` has the main table (success rate, mean/p95 latency, hops and Jain index,
mean ± 95% CI over 10 seeds); `results/figures/` has every figure of the report. In short:
`cap_q` has the highest success rate and the lowest latency of all methods in the normal, failure
and mobility scenarios, and beats the plain directory baseline everywhere. Under heavy load with a
hotspot, the round-robin directory (`ip_directory_lb`) is on par with `cap_q` (65.1 ± 9.1 % vs
63.4 ± 11.4 % success).

## Modelling limits

The radio link is a fixed delay with jitter; the physical and transport layers are not modelled.
`sionna_radio/` checks the main results with a 5G NR radio model built from Sionna link-level
simulations instead (see its README).
Agent service times are synthetic distributions, not real model inference. Trust is only a score
filter, and the cost field is carried but not used for routing.
