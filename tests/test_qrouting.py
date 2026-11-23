"""Tests for the Q table, CAP forwarding (loops, TTL) and failover."""

from types import SimpleNamespace

import numpy as np
import pytest

from capnet.crt import Route
from capnet.qrouting import QTable
from capnet.router import CapStatic
from capnet.simulation import Simulation, load_config


def small_cfg(scenario="normal", **sim):
    cfg = load_config(f"configs/{scenario}.yaml")
    cfg["sim"].update({"sim_time_ms": 10_000, "warmup_ms": 1_000, **sim})
    return cfg


def run(cfg, method):
    sim = Simulation(cfg, method)
    return sim, sim.run()


# --- Q table ----------------------------------------------------------------------------

def test_sync_warm_starts_and_forgets():
    q = QTable()
    q.sync("c", {"y": 10.0, "local:a": 20.0}, now_ms=0)
    assert q.estimates("c", 0) == {"y": 10.0, "local:a": 20.0}
    q.update("c", "y", 50.0, alpha=0.5, now_ms=0)
    q.sync("c", {"y": 99.0, "z": 30.0}, now_ms=0)   # y keeps its value, a is forgotten, z is new
    assert q.estimates("c", 0) == {"y": 30.0, "z": 30.0}
    q.update("c", "gone", 1.0, alpha=0.5, now_ms=0)  # feedback for a forgotten action is ignored
    assert "gone" not in q.estimates("c", 0)


def test_update_rule():
    q = QTable()
    q.sync("c", {"y": 100.0}, now_ms=0)
    q.update("c", "y", 40.0, alpha=0.25, now_ms=0)   # Q + alpha * (target - Q)
    assert q.estimates("c", 0)["y"] == pytest.approx(85.0)
    q.update("c", "y", 40.0, alpha=0.0, now_ms=0)
    assert q.estimates("c", 1e9)["y"] == pytest.approx(85.0)  # no recovery: value is kept


def test_recovery_drifts_back_to_the_crt_estimate():
    q = QTable(recovery_ms=100.0)
    q.sync("c", {"y": 20.0}, now_ms=0)
    q.update("c", "y", 420.0, alpha=0.5, now_ms=0)    # a burst: Q = 220
    assert q.estimates("c", 0)["y"] == pytest.approx(220.0)
    assert q.estimates("c", 100)["y"] == pytest.approx(20 + 200 / np.e)
    assert q.estimates("c", 10_000)["y"] == pytest.approx(20.0)
    q.update("c", "y", 20.0, alpha=0.0, now_ms=100)   # an update restarts the clock from Q(100)
    assert q.estimates("c", 100)["y"] == pytest.approx(20 + 200 / np.e)


def test_epsilon_greedy():
    q = QTable()
    q.sync("c", {"a": 3.0, "b": 1.0, "c": 2.0}, now_ms=0)
    rng = np.random.default_rng(0)
    assert all(q.choose("c", ["a", "b", "c"], 0.0, rng, 0) == "b" for _ in range(50))
    assert q.choose("c", ["a", "c"], 0.0, rng, 0) == "c"   # best among the allowed options only
    picks = {q.choose("c", ["a", "b", "c"], 1.0, rng, 0) for _ in range(100)}
    assert picks == {"a", "b", "c"}


# --- cap_static decision rule ----------------------------------------------------------------

@pytest.mark.parametrize("mode, expected", [
    ("none", "near"),        # lowest estimate, load ignored
    ("threshold", "far"),    # near is loaded (load >= 1): skipped
    ("weighted", "far"),     # 10 * (1 + 2) = 30 > 25 * (1 + 0) = 25
])
def test_static_load_modes(mode, expected):
    me = SimpleNamespace(cfg={"static_load": mode, "load_threshold": 1.0})
    options = {"near": Route(10.0, 1, 2.0, 1.0, 0.0), "far": Route(25.0, 3, 0.0, 1.0, 0.0)}
    assert CapStatic.choose(me, "x", "c", options) == expected


def test_threshold_falls_back_to_least_loaded():
    me = SimpleNamespace(cfg={"static_load": "threshold", "load_threshold": 1.0})
    options = {"a": Route(10.0, 1, 3.0, 1.0, 0.0), "b": Route(40.0, 3, 1.5, 1.0, 0.0)}
    assert CapStatic.choose(me, "x", "c", options) == "b"  # all loaded: least loaded wins


# --- forwarding ---------------------------------------------------------------------------

@pytest.mark.parametrize("method", ["cap_static", "cap_q"])
def test_no_forwarding_loops(method, monkeypatch):
    """A packet never revisits a router, except when backtracking out of a dead end."""
    moves = []
    original = CapStatic._forward

    def spy(self, pkt, router, next_hop):
        moves.append((list(pkt.header.hops), next_hop))
        original(self, pkt, router, next_hop)

    monkeypatch.setattr(CapStatic, "_forward", spy)
    run(small_cfg(sim_time_ms=5_000), method)
    assert moves
    for hops, next_hop in moves:
        if next_hop in hops:
            assert len(hops) >= 2 and next_hop == hops[-2], f"loop: {hops} -> {next_hop}"


def test_ttl_limits_the_path():
    sim = Simulation(small_cfg(sim_time_ms=5_000), "cap_q")
    sim.method.cfg = {**sim.method.cfg, "ttl": 1}  # data plane only; CRT keeps its hop limit
    m = sim.run()
    assert max(r.hops for r in m.records) <= 1
    assert any(r.reason == "ttl" for r in m.records)


def test_q_without_learning_equals_static():
    """alpha = epsilon = 0: Q stays at the CRT warm start, so cap_q ~ cap_static.

    Not bit-identical: a Q entry keeps the estimate it was created with during the
    first CRT periods, while cap_static always reads the converged CRT.
    """
    cfg = small_cfg()
    cfg["users"]["load_factor"] = 0.05  # at high load cap_static's herding makes runs chaotic
    cfg["cap"]["static_load"] = "none"  # like frozen Q, ignore the advertised load
    cfg["cap"]["q"].update(alpha=0.0, epsilon=0.0)
    static = run(cfg, "cap_static")[1].summary()
    frozen = run(cfg, "cap_q")[1].summary()
    assert frozen["success_rate"] == pytest.approx(static["success_rate"], abs=0.03)
    assert frozen["latency_mean_ms"] == pytest.approx(static["latency_mean_ms"], rel=0.05)
    assert frozen["hops_mean"] == pytest.approx(static["hops_mean"], rel=0.05)


def test_q_acks_are_counted():
    _, m = run(small_cfg(sim_time_ms=3_000), "cap_q")
    forwards = sum(r.hops for r in m.records)
    assert 0 < m.control_msgs["q_ack"] <= forwards


# --- failover ------------------------------------------------------------------------------

def test_failover_reroutes_without_the_client():
    cfg = small_cfg("failure", sim_time_ms=30_000)
    cfg["failure"]["n_agents"] = 2  # two victims: in this short run the single largest one is never hit
    attempts = []
    sim = Simulation(cfg, "cap_q")
    original = sim.deliver

    def spy(req, agent, router):
        status = original(req, agent, router)
        attempts.append((sim.engine.now, status))
        return status

    sim.deliver = spy
    m = sim.run()
    fail_t = cfg["failure"]["at_frac"] * cfg["sim"]["sim_time_ms"]
    dead = [t for t, status in attempts if status == "dead"]
    assert dead, "routers must hit the dead agent before its CRT route expires"
    # The local route expires after adv_timeout_ms; afterwards nobody tries the dead agent.
    assert max(dead) <= fail_t + cfg["cap"]["adv_timeout_ms"] + cfg["cap"]["adv_period_ms"]
    # Each failed hand-off was retried in the network, not by the client.
    assert sum(r.retries for r in m.records) >= len(dead)
    assert not any(r.reason == "agent_dead" for r in m.records)


def test_cap_q_beats_baseline_under_heavy_load():
    cfg = small_cfg("heavy", sim_time_ms=15_000)
    _, base = run(cfg, "ip_directory")
    _, capq = run(cfg, "cap_q")
    assert capq.summary()["success_rate"] > base.summary()["success_rate"]
    assert capq.summary()["jain"] > base.summary()["jain"]
