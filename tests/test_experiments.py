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
