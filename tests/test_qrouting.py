"""Tests for the Q table, CAP forwarding (loops, TTL) and failover."""

import numpy as np
import pytest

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
    q.sync("c", {"y": 10.0, "local:a": 20.0})
    assert q.row("c") == {"y": 10.0, "local:a": 20.0}
    q.update("c", "y", 50.0, alpha=0.5)
    q.sync("c", {"y": 99.0, "z": 30.0})   # y keeps its learned value, a is forgotten, z is new
    assert q.row("c") == {"y": 30.0, "z": 30.0}
    q.update("c", "gone", 1.0, alpha=0.5)  # feedback for a forgotten action is ignored
    assert "gone" not in q.row("c")


def test_update_rule():
    q = QTable()
    q.sync("c", {"y": 100.0})
    q.update("c", "y", 40.0, alpha=0.25)   # Q + alpha * (target - Q)
    assert q.row("c")["y"] == pytest.approx(85.0)
    q.update("c", "y", 40.0, alpha=0.0)
    assert q.row("c")["y"] == pytest.approx(85.0)


def test_epsilon_greedy():
    q = QTable()
    q.sync("c", {"a": 3.0, "b": 1.0, "c": 2.0})
    rng = np.random.default_rng(0)
    assert all(q.choose("c", ["a", "b", "c"], 0.0, rng) == "b" for _ in range(50))
    assert q.choose("c", ["a", "c"], 0.0, rng) == "c"   # best among the allowed options only
    picks = {q.choose("c", ["a", "b", "c"], 1.0, rng) for _ in range(100)}
    assert picks == {"a", "b", "c"}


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
    attempts = []
    sim = Simulation(cfg, "cap_q")
    original = sim.deliver

    def spy(req, agent):
        status = original(req, agent)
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
