"""End-to-end sanity checks on full simulation runs (CLAUDE.md section 13)."""

import math

import pytest

from capnet.metrics import COMPONENTS, jain_index
from capnet.simulation import Simulation, load_config
from capnet.users import max_latency_ms

METHODS = ("ip_directory", "ip_directory_lb", "cap_static", "cap_q")


def small_cfg(scenario="normal", **sim):
    cfg = load_config(f"configs/{scenario}.yaml")
    cfg["sim"].update({"sim_time_ms": 10_000, "warmup_ms": 1_000, **sim})
    return cfg


def run(cfg, method="ip_directory"):
    sim = Simulation(cfg, method)
    return sim, sim.run()


def test_jain_index():
    assert jain_index([1, 1, 1]) == pytest.approx(1.0)
    assert jain_index([1, 0, 0]) == pytest.approx(1 / 3)
    assert jain_index([0, 0]) == 1.0


@pytest.mark.parametrize("method", METHODS)
def test_every_request_is_closed_once(method):
    _, m = run(small_cfg(), method)
    assert m.records and all(r.closed for r in m.records)
    assert all(r.success == (r.reason is None) for r in m.records)
    s = m.summary()
    fails = sum(v for k, v in s.items() if k.startswith("fail_"))
    assert round(s["success_rate"] * s["requests"]) + fails == s["requests"]


@pytest.mark.parametrize("method", METHODS)
def test_latency_components_sum_to_e2e(method):
    _, m = run(small_cfg(), method)
    replied = [r for r in m.records if not math.isnan(r.e2e_ms)]
    assert replied
    for r in replied:
        assert sum(getattr(r, c) for c in COMPONENTS) == pytest.approx(r.e2e_ms)
        assert r.agent_id is not None and r.hops >= 0


def test_same_seed_same_result():
    _, a = run(small_cfg())
    _, b = run(small_cfg())
    assert a.rows() == b.rows()
    _, c = run(small_cfg(seed=2))
    assert a.rows() != c.rows()


def test_methods_see_the_same_workload():
    """Common random numbers: arrivals do not depend on the routing method."""
    key = lambda r: (r.req_id, r.user_id, r.capability, r.created_ms)  # noqa: E731
    _, a = run(small_cfg(), "ip_directory")
    _, b = run(small_cfg(), "ip_directory_lb")
    assert list(map(key, a.records)) == list(map(key, b.records))


def test_low_load_latency_is_network_plus_service():
    cfg = small_cfg()
    cfg["users"]["load_factor"] = 0.02
    _, m = run(cfg)
    s = m.summary()
    assert s["queue_mean_ms"] < 1.0
    assert s["success_rate"] > 0.85  # remaining misses: exponential service-time tail


def test_directory_answers_are_cached():
    cfg = small_cfg()
    sim, m = run(cfg)
    n_caps = len(sim.catalog.names)
    # at most one lookup per (UE, capability) per DNS TTL (plus re-lookups after timeouts)
    lookups = m.control_msgs["directory"] / 2
    timeouts = sum(r.reason == "timeout" for r in m.records)
    assert lookups <= len(sim.users.ues) * n_caps + timeouts
    assert sum(r.directory_ms == 0 for r in m.records) > 0.5 * len(m.records)


def test_nearest_agent_is_chosen():
    sim, m = run(small_cfg())
    topo = sim.topo
    by_id = {a.agent_id: a for a in sim.agents}
    for r in m.records[:200]:
        if r.directory_ms > 0 and r.agent_id is not None:  # fresh lookup from r.ingress
            chosen = by_id[r.agent_id]
            best = min(topo.path_delay(topo.shortest_path(r.ingress, a.router), 0)
                       for a in sim.agents if a.capability == r.capability)
            assert topo.path_delay(topo.shortest_path(r.ingress, chosen.router), 0) == pytest.approx(best)


def test_baseline_stops_using_dead_agents_after_health_check():
    cfg = small_cfg("failure", sim_time_ms=30_000)
    cfg["failure"]["n_agents"] = 2  # two victims: in this short run the single largest one is never hit
    sim, m = run(cfg)
    assert len(sim.failed_agents) >= 1
    assert all(not a.alive for a in sim.failed_agents)
    fail_t = cfg["failure"]["at_frac"] * cfg["sim"]["sim_time_ms"]
    dead = [r for r in m.records if r.reason == "agent_dead"]
    assert dead, "requests must hit the dead agent before the directory notices"
    # After the next health check, plus one timeout to flush each stale cache entry,
    # nobody is sent to a dead agent any more.
    worst_timeout = cfg["qos"]["timeout_factor"] * max(
        max_latency_ms(cfg, sim.catalog, c) for c in sim.catalog.names)
    horizon = fail_t + cfg["baseline"]["health_check_period_ms"] + 2 * worst_timeout
    assert max(r.created_ms for r in dead) < horizon


def test_agent_migration_is_the_same_for_every_method():
    cfg = small_cfg("mobility", sim_time_ms=20_000)
    sims = {m: run(cfg, m) for m in ("ip_directory", "cap_q")}
    start = {a.agent_id: a.router for a in Simulation(cfg, "cap_q").agents}
    (s1, m1), (s2, m2) = sims["ip_directory"], sims["cap_q"]
    assert s1.migrations == s2.migrations > 0
    assert [a.router for a in s1.agents] == [a.router for a in s2.agents]
    for a in s1.agents:  # only edge (MEC) agents move, and only between gNBs
        tier = s1.topo.graph.nodes[start[a.agent_id]]["tier"]
        assert (s1.topo.graph.nodes[a.router]["tier"] == "edge") if tier == "edge" \
            else a.router == start[a.agent_id]
    # Stale cached addresses hurt the baseline; CAP never addresses an agent directly.
    assert any(r.reason == "agent_moved" for r in m1.records)
    assert not any(r.reason == "agent_moved" for r in m2.records)
    assert m1.control_msgs["registration"] == s1.migrations


def test_deliver_to_old_address_reports_moved():
    sim = Simulation(small_cfg(), "ip_directory")
    agent = sim.agents[0]
    assert sim.deliver(None, agent, "nowhere") == "moved"
