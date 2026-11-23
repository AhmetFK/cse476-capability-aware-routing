"""Tests for CAP packets, CRT convergence, failure handling and aggregation."""

import pytest

from capnet.capabilities import matches
from capnet.crt import CRT, LOCAL, ControlPlane, Route
from capnet.packets import CAPHeader, QoS, cap_adv_size, cap_header_size
from capnet.simulation import Simulation, load_config


def control_plane(aggregate=False, seed=1):
    """A world (topology + agents) with only the control plane running, no traffic."""
    cfg = load_config("configs/base.yaml")
    cfg["sim"]["seed"] = seed
    cfg["cap"]["aggregate"] = aggregate
    sim = Simulation(cfg, "ip_directory")
    cp = ControlPlane(cfg, sim.engine, sim.topo, sim.agents, sim.metrics)
    cp.start()
    return sim, cp


def follow_best(cp, router, capability, max_steps=30):
    """Greedily follow the lowest-latency next hop; return (agent_id, path)."""
    path = [router]
    for _ in range(max_steps):
        cands = cp.crts[router].candidates(capability)
        assert cands, f"{router} has no route for {capability} (path {path})"
        next_hop = min(cands, key=lambda nh: (cands[nh].est_latency_ms, nh))
        if next_hop.startswith(LOCAL):
            return next_hop[len(LOCAL):], path
        router = next_hop
        assert router not in path, f"routing loop: {path + [router]}"
        path.append(router)
    raise AssertionError("path too long")


# --- packets ---------------------------------------------------------------------

def test_packet_sizes():
    sizes = load_config("configs/base.yaml")["packets"]
    h = CAPHeader("vision/object_detection", None, QoS(90.0), "ue-1", 7, 16)
    assert cap_header_size(sizes, h) == 4 + 8 + 8 + 4 + 1
    h.intent = "find the cars"
    assert cap_header_size(sizes, h) == 25 + len("find the cars")
    assert cap_adv_size(sizes, 0) == 8 + 4 + 2
    assert cap_adv_size(sizes, 5) == 14 + 5 * (4 + 1 + 2 + 2 + 1 + 1)


# --- CRT unit behaviour -------------------------------------------------------------

def test_crt_withdraw_expire_and_candidates():
    crt = CRT("x")
    r = lambda lat, t=0.0, trust=1.0: Route(lat, 1, 0.0, trust, t)  # noqa: E731
    crt.update("vision/object_detection", "y", r(10))
    crt.update("vision/object_detection", "z", r(20, t=50))
    crt.update("vision/*", "w", r(5, trust=0.3))
    assert set(crt.candidates("vision/object_detection")) == {"y", "z", "w"}
    assert set(crt.candidates("vision/object_detection", min_trust=0.5)) == {"y", "z"}
    assert crt.candidates("language/translation") == {}
    crt.withdraw_missing("y", advertised=set())
    assert set(crt.candidates("vision/object_detection")) == {"z", "w"}
    crt.expire(now_ms=100, timeout_ms=60)  # w (t=0) is stale, z (t=50) is fresh
    assert set(crt.candidates("vision/object_detection")) == {"z"}
    assert crt.size() == 1


def test_split_horizon():
    crt = CRT("x")
    crt.update("language/translation", "y", Route(10, 2, 0.0, 1.0, 0.0))
    assert crt.advert_for("y", max_hops=16) == []          # only known via y
    assert len(crt.advert_for("z", max_hops=16)) == 1


# --- convergence and loop freedom -----------------------------------------------------

def test_every_router_reaches_every_capability():
    sim, cp = control_plane()
    sim.engine.run(until_ms=1000)
    by_id = {a.agent_id: a for a in sim.agents}
    for router in sim.topo.graph.nodes:
        for cap in sim.catalog.names:
            agent_id, path = follow_best(cp, router, cap)
            agent = by_id[agent_id]
            assert agent.capability == cap
            assert path[-1] == agent.router
            # the estimate is at least the real network delay + service time
            est = min(r.est_latency_ms for r in cp.crts[router].candidates(cap).values())
            nearest = min(sim.topo.path_delay(sim.topo.shortest_path(router, a.router), 0)
                          + a.service_ms_mean for a in sim.agents if a.capability == cap)
            assert est >= nearest - 1e-9


def test_idle_network_learns_shortest_paths():
    """With idle agents the DV estimate equals min over agents of path delay + service."""
    sim, cp = control_plane()
    sim.engine.run(until_ms=1000)
    size = sim.cfg["users"]["size_bytes"]
    for router in sim.topo.graph.nodes:
        for cap in sim.catalog.names:
            est = min(r.est_latency_ms for r in cp.crts[router].candidates(cap).values())
            best = min(sim.topo.path_delay(sim.topo.shortest_path(router, a.router), size)
                       + a.service_ms_mean for a in sim.agents if a.capability == cap)
            assert est == pytest.approx(best)


def test_control_traffic_is_counted():
    sim, cp = control_plane()
    sim.engine.run(until_ms=1000)
    n_links = sim.topo.graph.number_of_edges()
    ticks = 1000 // sim.cfg["cap"]["adv_period_ms"] + 1
    assert sim.metrics.control_msgs["cap_adv"] == ticks * 2 * n_links
    assert sim.metrics.control_msgs["agent_report"] == ticks * len(sim.agents)
    assert sim.metrics.control_bytes["cap_adv"] > 0


# --- failures --------------------------------------------------------------------------

def test_dead_agent_disappears_from_all_tables():
    sim, cp = control_plane()
    sim.engine.run(until_ms=1000)
    victim = next(a for a in sim.agents if a.capability == sim.catalog.names[0])
    victim.fail()
    sim.engine.run(until_ms=1000 + 2000)
    for router in sim.topo.graph.nodes:
        agent_id, _ = follow_best(cp, router, victim.capability)
        assert agent_id != victim.agent_id
    assert not any(nh == LOCAL + victim.agent_id
                   for hops in cp.crts[victim.router].routes.values() for nh in hops)


def test_capability_without_agents_is_withdrawn_everywhere():
    """Hop limit + withdrawal: no route survives (no endless count-to-infinity)."""
    sim, cp = control_plane()
    sim.engine.run(until_ms=1000)
    cap = sim.catalog.names[0]
    for a in sim.agents:
        if a.capability == cap:
            a.fail()
    sim.engine.run(until_ms=1000 + 3000)
    assert all(not crt.candidates(cap) for crt in cp.crts.values())


# --- aggregation ---------------------------------------------------------------------

def test_aggregation_shrinks_core_tables_and_stays_sound():
    sim_a, plain = control_plane(aggregate=False)
    sim_b, agg = control_plane(aggregate=True)
    sim_a.engine.run(until_ms=1000)
    sim_b.engine.run(until_ms=1000)
    core = sim_a.topo.routers("core")
    plain_sizes, agg_sizes = plain.crt_sizes(), agg.crt_sizes()
    assert sum(agg_sizes[r] for r in core) < sum(plain_sizes[r] for r in core)
    assert sum(agg_sizes.values()) < sum(plain_sizes.values())       # no growth elsewhere
    assert all(agg_sizes[g] == plain_sizes[g] for g in sim_a.topo.gnbs)  # summaries stay in the core
    assert any(p.endswith("/*") for r in core for p in agg.crts[r].routes)
    by_id = {a.agent_id: a for a in sim_b.agents}
    for router in sim_b.topo.graph.nodes:  # every request still reaches a matching agent
        for cap in sim_b.catalog.names:
            agent_id, _ = follow_best(agg, router, cap)
            assert matches(cap, by_id[agent_id].capability)
            assert by_id[agent_id].capability == cap


def test_tables_do_not_depend_on_python_hash_seed():
    """Set iteration order changes with PYTHONHASHSEED; results must not."""
    import os
    import subprocess
    import sys

    script = (
        "import sys; sys.path.insert(0, 'tests')\n"
        "from test_crt import control_plane\n"
        "sim, cp = control_plane(aggregate=True)\n"
        "sim.engine.run(until_ms=1000)\n"
        "print(sorted((r, p, nh, round(x.est_latency_ms, 9)) for r, c in cp.crts.items()"
        " for p, hops in c.routes.items() for nh, x in hops.items()))\n"
        "print([list(c.routes) for c in cp.crts.values()])\n"
    )
    outputs = set()
    for hash_seed in ("1", "2"):
        env = {**os.environ, "PYTHONHASHSEED": hash_seed}
        result = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True,
                                text=True, check=True)
        outputs.add(result.stdout)
    assert len(outputs) == 1


def test_migrated_agent_is_rerouted_without_readdressing():
    sim, cp = control_plane()
    sim.engine.run(until_ms=1000)
    agent = next(a for a in sim.agents if sim.topo.graph.nodes[a.router]["tier"] == "edge")
    old = agent.router
    agent.router = sim.topo.gnb_neighbors[old][0]
    cp.move(agent, old)
    local = LOCAL + agent.agent_id
    # The old router forgets the agent at once; the new one knows it at once.
    assert local not in cp.crts[old].routes.get(agent.capability, {})
    assert local in cp.crts[agent.router].routes[agent.capability]
    sim.engine.run(until_ms=1000 + 2000)
    for router in sim.topo.graph.nodes:  # every route to the agent now ends at its new router
        agent_id, path = follow_best(cp, router, agent.capability)
        if agent_id == agent.agent_id:
            assert path[-1] == agent.router
