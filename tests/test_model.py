"""Tests for the system model: config loading, topology, agents and users."""

import networkx as nx
import numpy as np
import pytest

from capnet.agents import Agent, Task, place_agents
from capnet.capabilities import Catalog
from capnet.engine import Engine
from capnet.simulation import deep_merge, load_config, make_streams
from capnet.topology import Topology
from capnet.users import UserPopulation, offered_rate_per_ms, rate_per_user_ms


@pytest.fixture
def cfg():
    return load_config("configs/base.yaml")


def build(cfg, seed=1):
    streams = make_streams(seed)
    topo = Topology.from_config(cfg, streams["topology"])
    catalog = Catalog.from_config(cfg)
    engine = Engine()
    agents = place_agents(cfg, catalog, topo, engine, streams["agents"])
    return topo, catalog, engine, agents, streams


def make_agent(engine, n_servers=1, max_queue=2, mean=10.0):
    return Agent("a", "vision/object_detection", "g0", mean, n_servers, 1.0, 1.0, max_queue,
                 engine, np.random.default_rng(0))


# --- config ---------------------------------------------------------------------

def test_deep_merge_keeps_unrelated_keys():
    merged = deep_merge({"a": {"x": 1, "y": 2}, "b": 3}, {"a": {"y": 20}})
    assert merged == {"a": {"x": 1, "y": 20}, "b": 3}


def test_scenario_overrides_base():
    heavy = load_config("configs/heavy.yaml")
    assert heavy["users"]["load_factor"] == 0.90
    assert heavy["hotspot"]["enabled"] is True
    assert heavy["users"]["n_users"] == load_config("configs/base.yaml")["users"]["n_users"]


# --- topology -------------------------------------------------------------------

def test_tiered_topology_structure(cfg):
    topo, *_ = build(cfg)
    g, t = topo.graph, cfg["topology"]
    core, agg, edge = topo.routers("core"), topo.routers("agg"), topo.routers("edge")
    assert (len(core), len(agg), len(edge)) == (t["n_core"], t["n_aggregation"], t["n_edge"])
    assert nx.is_connected(g)
    assert all(g.has_edge(u, v) for u in core for v in core if u != v)      # core mesh
    assert all(sum(n in core for n in g[a]) == 2 for a in agg)              # 2 core uplinks
    for e in edge:
        assert 1 <= sum(n in agg for n in g[e]) <= 2                        # 1-2 agg uplinks
        assert sum(n in edge for n in g[e]) == 2                            # ring neighbours
    lo, hi = t["core_core_delay_ms"]
    assert all(lo <= g.edges[u, v]["delay_ms"] <= hi for u in core for v in core if u != v)


def test_topology_is_deterministic(cfg):
    a, b = build(cfg, seed=7)[0].graph, build(cfg, seed=7)[0].graph
    assert list(a.edges(data=True)) == list(b.edges(data=True))
    c = build(cfg, seed=8)[0].graph
    assert list(a.edges(data=True)) != list(c.edges(data=True))


def test_path_delay(cfg):
    topo, *_ = build(cfg)
    path = topo.shortest_path("g0", "c0")
    assert path[0] == "g0" and path[-1] == "c0"
    d = topo.path_delay(path, size_bytes=0)
    expected = sum(topo.graph.edges[u, v]["delay_ms"] + topo.proc_ms for u, v in zip(path, path[1:]))
    assert d == pytest.approx(expected)
    assert topo.path_delay(path, 1000) > d                  # serialisation adds delay
    assert topo.path_delay(["g0"], 1000) == 0.0


def test_gnb_neighbours_are_ring_neighbours(cfg):
    topo, *_ = build(cfg)
    n = len(topo.gnbs)
    for i, g in enumerate(topo.gnbs):
        assert set(topo.gnb_neighbors[g]) == {topo.gnbs[(i - 1) % n], topo.gnbs[(i + 1) % n]}


def test_waxman_topology_is_connected(cfg):
    cfg["topology"]["type"] = "waxman"
    topo = Topology.from_config(cfg, np.random.default_rng(3))
    assert topo.graph.number_of_nodes() == cfg["topology"]["waxman"]["n_routers"]
    assert nx.is_connected(topo.graph)
    assert topo.routers("core") and topo.routers("agg") and topo.gnbs


# --- agents ---------------------------------------------------------------------

def test_agent_fifo_queue_and_rejection():
    eng = Engine()
    agent = make_agent(eng, n_servers=1, max_queue=2)
    done = []
    tasks = [Task(i, lambda t, ok: done.append((t.payload, ok))) for i in range(4)]
    accepted = [agent.submit(t) for t in tasks]
    assert accepted == [True, True, True, False]  # 1 in service + 2 queued, 4th rejected
    assert agent.load() == 3.0
    eng.run()
    assert done == [(0, True), (1, True), (2, True)]
    assert all(t.start_ms >= t.arrival_ms and t.finish_ms > t.start_ms for t in tasks[:3])
    assert tasks[1].start_ms == tasks[0].finish_ms  # FIFO, single server
    assert (agent.completed, agent.rejected) == (3, 1)


def test_agent_parallel_servers():
    eng = Engine()
    agent = make_agent(eng, n_servers=3, max_queue=0)
    assert all(agent.submit(Task(i, lambda t, ok: None)) for i in range(3))
    assert not agent.submit(Task(3, lambda t, ok: None))
    assert agent.busy == 3 and not agent.queue


def test_agent_failure_loses_tasks():
    eng = Engine()
    agent = make_agent(eng, n_servers=1, max_queue=5)
    done = []
    for i in range(3):
        agent.submit(Task(i, lambda t, ok: done.append((t.payload, ok))))
    agent.fail()
    assert done == [(1, False), (2, False), (0, False)]  # queued first, then in service
    assert not agent.submit(Task(9, lambda t, ok: None))  # dead agents reject
    eng.run()
    assert len(done) == 3  # cancelled service completion never fires
    agent.recover()
    assert agent.submit(Task(10, lambda t, ok: None))


def test_expected_response_time():
    eng = Engine()
    agent = make_agent(eng, n_servers=2, max_queue=10, mean=10.0)
    assert agent.expected_response_ms() == 10.0           # idle: service only
    for i in range(3):
        agent.submit(Task(i, lambda t, ok: None))          # 2 busy + 1 queued
    assert agent.expected_response_ms() == pytest.approx(2 * 10.0 / 2 + 10.0)


def test_utilization_matches_mm1_theory():
    """M/M/1 with rho = 0.5: long-run busy fraction ~ 0.5."""
    eng = Engine()
    rng = np.random.default_rng(1)
    agent = make_agent(eng, n_servers=1, max_queue=1000, mean=10.0)

    def arrive():
        agent.submit(Task(None, lambda t, ok: None))
        eng.schedule(rng.exponential(20.0), arrive)

    eng.schedule(0.0, arrive)
    eng.run(until_ms=200_000)
    assert agent.utilization() == pytest.approx(0.5, abs=0.03)


def test_lognormal_service_mean():
    eng = Engine()
    agent = make_agent(eng, mean=20.0)
    agent.service_dist = "lognormal"
    samples = [agent._sample_service() for _ in range(20000)]
    assert np.mean(samples) == pytest.approx(20.0, rel=0.03)


def test_agent_placement(cfg):
    topo, catalog, _, agents, _ = build(cfg)
    edge = set(topo.gnbs)
    lo, hi = cfg["agents"]["per_capability"]
    for cap in catalog.names:
        mine = [a for a in agents if a.capability == cap]
        assert lo <= len(mine) <= hi
        assert any(a.router in edge for a in mine)       # at least one near users
        assert any(a.router not in edge for a in mine)   # at least one central
    assert len({a.agent_id for a in agents}) == len(agents)


# --- users ----------------------------------------------------------------------

def test_offered_rate_hits_bottleneck_load(cfg):
    _, catalog, _, agents, _ = build(cfg)
    lam = offered_rate_per_ms(0.4, catalog, agents)
    rho = {c: 0.0 for c in catalog.names}
    for a in agents:
        rho[a.capability] += a.capacity_per_ms
    rho = {c: lam * p / rho[c] for c, p in zip(catalog.names, catalog.popularity)}
    assert max(rho.values()) == pytest.approx(0.4)


def run_users(cfg, until_ms, seed=1):
    topo, catalog, engine, agents, streams = build(cfg, seed)
    requests = []
    rate = rate_per_user_ms(cfg, catalog, agents)
    users = UserPopulation(cfg, catalog, topo, engine, streams["users"], rate, requests.append)
    users.start()
    engine.run(until_ms=until_ms)
    return users, requests, rate


def test_poisson_request_rate(cfg):
    users, requests, rate = run_users(cfg, until_ms=20_000)
    expected = rate * len(users.ues) * 20_000
    assert len(requests) == pytest.approx(expected, rel=0.05)
    r = requests[0]
    base = Catalog.from_config(cfg).base_service_ms[r.capability]
    assert r.qos.max_latency_ms == base * cfg["qos"]["latency_factor"] + cfg["qos"]["latency_slack_ms"]


def test_no_handover_without_mobility(cfg):
    users, _, _ = run_users(cfg, until_ms=10_000)
    assert all(ue.handovers == 0 for ue in users.ues)


def test_handover_moves_to_neighbour(cfg):
    cfg["users"]["mobility"] = True
    topo, catalog, engine, agents, streams = build(cfg)
    users = UserPopulation(cfg, catalog, topo, engine, streams["users"], 1e-6, lambda r: None)
    moves, original = [], users._handover

    def spy(ue):
        before = ue.gnb
        original(ue)
        moves.append((before, ue.gnb))

    users._handover = spy
    users.start()
    engine.run(until_ms=20_000)
    expected = len(users.ues) * 20_000 / cfg["users"]["handover_interval_ms"]
    assert len(moves) == pytest.approx(expected, rel=0.15)
    assert all(new in topo.gnb_neighbors[old] for old, new in moves)


def test_hotspot_concentrates_requests(cfg):
    cfg["hotspot"]["enabled"] = True
    users, requests, _ = run_users(cfg, until_ms=20_000)
    hot_cap = cfg["hotspot"]["capability"]
    hot = [r for r in requests if r.ingress in users.hot_gnbs]
    cold = [r for r in requests if r.ingress not in users.hot_gnbs]
    share = lambda rs: sum(r.capability == hot_cap for r in rs) / len(rs)  # noqa: E731
    assert share(hot) > share(cold) + 0.3


def test_users_are_deterministic(cfg):
    _, a, _ = run_users(cfg, until_ms=5_000, seed=4)
    _, b, _ = run_users(cfg, until_ms=5_000, seed=4)
    key = lambda r: (r.req_id, r.user_id, r.capability, r.created_ms, r.ingress)  # noqa: E731
    assert list(map(key, a)) == list(map(key, b))
