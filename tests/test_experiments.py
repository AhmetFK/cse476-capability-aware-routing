"""Tests for the experiment runners (step 6)."""

import pandas as pd
import pytest

from experiments.run_all import markdown_table
from experiments.run_scenario import ci95, run_scenario

SHORT = {"sim_time_ms": 3_000, "warmup_ms": 500}


def test_ci95():
    assert ci95(pd.Series([1.0, 1.0, 1.0])) == 0.0
    # n = 2, sd = sqrt(2): t(0.975, 1) * sqrt(2) / sqrt(2) = 12.706
    assert ci95(pd.Series([1.0, 3.0])) == pytest.approx(12.706, abs=1e-3)
    assert pd.isna(ci95(pd.Series([5.0])))


def test_run_scenario_outputs_and_parallel_determinism(tmp_path):
    methods = ["ip_directory", "cap_q"]
    serial = run_scenario("configs/failure.yaml", methods, seeds=2, out=tmp_path / "a",
                          jobs=1, overrides=SHORT)
    parallel = run_scenario("configs/failure.yaml", methods, seeds=2, out=tmp_path / "b",
                            jobs=2, overrides=SHORT)
    pd.testing.assert_frame_equal(serial, parallel)
    runs = pd.read_csv(tmp_path / "a" / "runs_failure.csv")
    assert len(runs) == 4 and set(runs["method"]) == set(methods)
    assert list(serial["method"]) == methods and (serial["seeds"] == 2).all()
    assert {"success_rate", "success_rate_ci95"} <= set(serial.columns)
    assert runs.query("method == 'cap_q'")["ctrl_msgs_cap_adv"].gt(0).all()
    assert runs.query("method == 'ip_directory'")["ctrl_msgs_directory"].gt(0).all()
    # raw files hold every request, including warm-up; the summary counts the measured ones
    raw = pd.read_csv(tmp_path / "a" / "raw" / "failure" / "cap_q_seed2.csv.gz")
    measured = runs.query("method == 'cap_q' and seed == 2")["requests"].iloc[0]
    assert len(raw) > measured > 0 and raw["closed"].all()
    table = markdown_table(serial)
    assert "`cap_q`" in table and "±" in table


def test_sweep_load_outputs(tmp_path):
    from experiments.sweep_load import sweep_load
    s = sweep_load("configs/normal.yaml", loads=[0.2, 0.6], methods=["cap_q"], seeds=2,
                   out=tmp_path, jobs=1, overrides=SHORT)
    assert list(s["load_factor"]) == [0.2, 0.6] and (s["seeds"] == 2).all()
    runs = pd.read_csv(tmp_path / "runs_sweep_load.csv")
    assert len(runs) == 4 and set(runs["load_factor"]) == {0.2, 0.6}


def test_failover_time():
    """Pre-failure success 1.0, crash at ~20 s (at_frac 0.333), back above 90% from the 23-24 s window."""
    from capnet.simulation import load_config
    from experiments.plot_results import failed_capability, failover_times, failure_time_ms
    cfg = load_config("configs/failure.yaml")
    cap = failed_capability(cfg)
    t = [s * 1000 + 500.0 for s in range(5, 30)]           # one request per 1 s window
    ok = [s < 20 or s >= 23 for s in range(5, 30)]
    raw = pd.DataFrame({"capability": cap, "created_ms": t, "e2e_ms": 10.0, "success": ok,
                        "method": "cap_q", "seed": 1})
    ft = failover_times(raw, cfg)
    assert ft["pre_failure_success"].iloc[0] == 1.0
    assert ft["failover_ms"].iloc[0] == pytest.approx(24_000 - failure_time_ms(cfg))


def test_ablation_aggregation_shrinks_core_crt(tmp_path):
    from experiments.ablation import run_study
    s = run_study("aggregation", seeds=1, out=tmp_path, jobs=1, overrides=SHORT).set_index("aggregate")
    assert s.loc[True, "crt_entries_core"] < s.loc[False, "crt_entries_core"]
    assert s.loc[True, "ctrl_bytes_cap_adv"] < s.loc[False, "ctrl_bytes_cap_adv"]
    assert (tmp_path / "runs_aggregation.csv").exists()
