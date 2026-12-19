# Sionna radio access experiment

The main simulation models the UE <-> gNB radio link as a fixed delay (`users.radio_ms` ±
`users.radio_jitter_ms`). This folder replaces that delay with a 5G NR radio model built from
NVIDIA Sionna link-level simulations, and reruns the four scenarios with it, to check whether the
routing results depend on the radio model. The code in `capnet/` and `experiments/` is not
changed: `run_sionna_radio.py` subclasses `capnet.simulation.Simulation` and overrides only the
radio delay.

## How it works

1. `bler_table.py` (Sionna): 5G NR PUSCH, 30 kHz SCS, 24 PRBs, LDPC, MCS table 1, LS channel
   estimation + LMMSE detection over a 3GPP TR 38.901 TDL-C channel. For MCS 4, 8, ..., 27 it
   sweeps the SNR and counts transport-block errors. Output: `bler_tdl.csv`.
2. `radio_model.py` + `radio.yaml`: each UE gets a position in its cell (redrawn after every
   handover), hence an UL/DL SINR (TR 38.901 UMi street-canyon path loss + shadowing). Link
   adaptation picks the highest MCS with BLER <= 10%; one transfer then takes processing, the UL
   grant, slot alignment, the transport-block slots and HARQ/RLC retransmissions drawn with the
   Sionna BLER. `radio_edge.yaml` is a degraded variant (250 m cells, 6 dB interference margin).
3. `run_sionna_radio.py` runs the four scenarios with the four main methods using this delay.
4. `plot_sionna.py` and `make_sionna_table.py` produce the figures and the LaTeX table rows used
   in the report.

The UE positions are seeded by (seed, UE, handover count), so every routing method sees the same
radio conditions.

## Running

From the repository root, with the main `requirements.txt` installed. Only step 1 needs Sionna
(`pip install -r sionna_radio/requirements.txt`); the committed `bler_tdl.csv` lets you skip it.

```bash
# 1. BLER table (optional, ~30 min on CPU; resumes if interrupted)
python sionna_radio/bler_table.py
# 2. four scenarios x four methods x 10 seeds with the Sionna radio model
python sionna_radio/run_sionna_radio.py --seeds 10
RADIO_CFG=sionna_radio/radio_edge.yaml python sionna_radio/run_sionna_radio.py --seeds 10 --out sionna_radio/results_edge
# 3. figures (needs results/summary_all.csv from experiments.run_all) and the table rows
python sionna_radio/plot_sionna.py
python sionna_radio/make_sionna_table.py
```

## Files

| File | Content |
|---|---|
| `bler_table.py` | Sionna PUSCH BLER sweep -> `bler_tdl.csv` |
| `bler_tdl.csv` | BLER vs SNR per MCS (columns `mcs, tbs_bits, snr_db, n_tb, n_err, bler`) |
| `radio_model.py` | `RadioModel`: SINR from position, link adaptation, delay of one transfer |
| `radio.yaml`, `radio_edge.yaml` | radio parameters: small cells and degraded radio |
| `run_sionna_radio.py` | `SionnaSimulation` and the scenario runner |
| `plot_sionna.py` | `fig_sionna_bler`, `fig_sionna_radio`, `fig_sionna_success` -> `figures/` |
| `make_sionna_table.py` | success table rows (fixed radio vs both Sionna models) |
| `results/`, `results_edge/` | `runs_<scenario>.csv`, `summary_<scenario>.csv` (10 seeds), `radio_delay_stats.csv` |
| `figures/` | the three figures (`.png` and `.pdf`) |

## Results in short

In small cells the Sionna model changes success rates by at most 1.3 points and the ranking of the
methods stays the same. With degraded radio all methods lose 10 to 30 points; `cap_q` is still the
best in the normal, failure and mobility scenarios, and in the heavy scenario `ip_directory_lb`
(45.5%) and `cap_q` (42.3%) overlap within their confidence intervals.

## Limits

HARQ combining gain is ignored (pessimistic), inter-cell interference is a fixed SINR margin,
and there is one antenna at each end. The degraded-radio latency numbers are biased: the
baselines lose UEs with bad radio to directory lookup timeouts, so their surviving requests look
faster.
