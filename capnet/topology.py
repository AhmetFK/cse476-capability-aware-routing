"""Mobile edge network topology on NetworkX.

Default ("tiered"): a 3-tier network
    core (full mesh)  --  aggregation (2 core uplinks each)  --  edge gNB/MEC
where each edge router has 1-2 aggregation uplinks and is linked to its two
ring neighbours (inter-gNB links, used for handover neighbourhoods too).
Consecutive edge routers share aggregation routers, mimicking geographic locality.

Optional ("waxman"): a random Waxman graph for scalability studies; nodes are
assigned to tiers by degree (highest degree -> core).

Every node has attributes ``tier`` in {core, agg, edge} and ``pos`` (for drawing);
every link has ``delay_ms`` and ``bandwidth_bps``.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Sequence

import networkx as nx
import numpy as np

if TYPE_CHECKING:
    import matplotlib.axes

    from capnet.agents import Agent

TIERS = ("core", "agg", "edge")
TIER_Y = {"core": 2.0, "agg": 1.0, "edge": 0.0}  # drawing rows for the tiered layout


def _uniform(rng: np.random.Generator, bounds: Sequence[float]) -> float:
    return float(rng.uniform(bounds[0], bounds[1]))


def build_tiered(cfg: dict[str, Any], rng: np.random.Generator) -> nx.Graph:
    """The default core / aggregation / edge topology (see module doc)."""
    t = cfg["topology"]
    bw = t["bandwidth_bps"]
    names = {
        "core": [f"c{i}" for i in range(t["n_core"])],
        "agg": [f"a{i}" for i in range(t["n_aggregation"])],
        "edge": [f"g{i}" for i in range(t["n_edge"])],
    }
    g = nx.Graph()
    for tier in TIERS:
        for i, node in enumerate(names[tier]):
            g.add_node(node, tier=tier, pos=((i + 0.5) / len(names[tier]), TIER_Y[tier]))

    def link(u: str, v: str, delay_bounds: Sequence[float]) -> None:
        g.add_edge(u, v, delay_ms=_uniform(rng, delay_bounds), bandwidth_bps=bw)

    core, agg, edge = names["core"], names["agg"], names["edge"]
    for i, u in enumerate(core):                      # core full mesh
        for v in core[i + 1:]:
            link(u, v, t["core_core_delay_ms"])
    for a in agg:                                     # 2 core uplinks per aggregation router
        for c in rng.choice(len(core), size=2, replace=False):
            link(a, core[c], t["agg_core_delay_ms"])
    lo, hi = t["edge_agg_links"]
    for i, e in enumerate(edge):                      # 1-2 uplinks to nearby aggregation routers
        first = i * len(agg) // len(edge)
        for k in range(int(rng.integers(lo, hi + 1))):
            link(e, agg[(first + k) % len(agg)], t["edge_agg_delay_ms"])
    if len(edge) > 1:                                 # gNB ring
        for i in range(len(edge) if len(edge) > 2 else 1):
            link(edge[i], edge[(i + 1) % len(edge)], t["edge_ring_delay_ms"])
    return g


def build_waxman(cfg: dict[str, Any], rng: np.random.Generator) -> nx.Graph:
    """A connected Waxman random graph with tiers assigned by degree."""
    w = cfg["topology"]["waxman"]
    bw = cfg["topology"]["bandwidth_bps"]
    raw = nx.waxman_graph(w["n_routers"], beta=w["beta"], alpha=w["alpha"],
                          seed=int(rng.integers(2**31)))
    pos = nx.get_node_attributes(raw, "pos")

    def dist(u: int, v: int) -> float:
        return math.dist(pos[u], pos[v])

    # Waxman graphs can be disconnected: attach each smaller component to the
    # geographically closest node of the largest one.
    comps = sorted(nx.connected_components(raw), key=lambda c: (-len(c), min(c)))
    for comp in comps[1:]:
        u, v = min(((u, v) for u in comp for v in comps[0]), key=lambda uv: dist(*uv))
        raw.add_edge(u, v)

    # Tiers by degree: top core_frac -> core, next agg_frac -> agg, rest -> edge.
    order = sorted(raw.nodes, key=lambda n: (-raw.degree(n), n))
    n_core = max(1, round(w["core_frac"] * len(order)))
    n_agg = round(w["agg_frac"] * len(order))
    tier_of = {n: "core" if r < n_core else "agg" if r < n_core + n_agg else "edge"
               for r, n in enumerate(order)}

    g = nx.Graph()
    for n in sorted(raw.nodes):
        g.add_node(f"r{n}", tier=tier_of[n], pos=pos[n])
    lo, hi = w["delay_ms"]
    for u, v in raw.edges:  # delay grows with distance (unit square, max distance sqrt(2))
        g.add_edge(f"r{u}", f"r{v}", delay_ms=lo + (hi - lo) * dist(u, v) / math.sqrt(2),
                   bandwidth_bps=bw)
    return g


class Topology:
    """Graph + precomputed delay-weighted shortest paths and gNB neighbourhoods."""

    def __init__(self, graph: nx.Graph, router_proc_ms: float) -> None:
        self.graph = graph
        self.proc_ms = router_proc_ms
        self._paths: dict[str, dict[str, list[str]]] = {}
        for src, (_, paths) in nx.all_pairs_dijkstra(graph, weight="delay_ms"):
            self._paths[src] = paths
        self.gnbs: list[str] = self.routers("edge")
        self.gnb_neighbors: dict[str, list[str]] = self._nearest_gnbs()
        self._tiered = all(d["pos"][1] in TIER_Y.values() for _, d in graph.nodes(data=True))

    @classmethod
    def from_config(cls, cfg: dict[str, Any], rng: np.random.Generator) -> Topology:
        kind = cfg["topology"]["type"]
        builders = {"tiered": build_tiered, "waxman": build_waxman}
        if kind not in builders:
            raise ValueError(f"unknown topology type: {kind}")
        return cls(builders[kind](cfg, rng), cfg["topology"]["router_proc_ms"])

    def routers(self, tier: str) -> list[str]:
        return [n for n, d in self.graph.nodes(data=True) if d["tier"] == tier]

    def neighbors(self, router: str) -> list[str]:
        return list(self.graph.neighbors(router))

    def link_delay(self, u: str, v: str, size_bytes: float) -> float:
        """One hop u -> v: propagation + serialisation + processing at v (ms)."""
        link = self.graph.edges[u, v]
        return link["delay_ms"] + size_bytes * 8 / link["bandwidth_bps"] * 1000 + self.proc_ms

    def shortest_path(self, src: str, dst: str) -> list[str]:
        """Delay-weighted shortest path (classic IP routing), including both ends."""
        return self._paths[src][dst]

    def path_delay(self, path: Sequence[str], size_bytes: float) -> float:
        return sum(self.link_delay(u, v, size_bytes) for u, v in zip(path, path[1:]))

    def _nearest_gnbs(self) -> dict[str, list[str]]:
        """Handover targets: the other gNBs with the fewest hops (ring neighbours when tiered)."""
        result = {}
        for g in self.gnbs:
            hops = nx.single_source_shortest_path_length(self.graph, g)
            others = [o for o in self.gnbs if o != g]
            if others:
                best = min(hops[o] for o in others)
                result[g] = [o for o in others if hops[o] == best]
            else:
                result[g] = []
        return result

    def draw(self, agents: Sequence[Agent] = (), ax: matplotlib.axes.Axes | None = None
             ) -> matplotlib.axes.Axes:
        """Draw routers coloured by tier and agents as squares coloured by capability."""
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D

        if ax is None:
            _, ax = plt.subplots(figsize=(8, 4.5))
        g, pos = self.graph, nx.get_node_attributes(self.graph, "pos")
        # Links between non-adjacent routers of the same row (e.g. the ring's
        # closing gNB link) would hide behind the row; draw them as arcs.
        def same_row_far(u: str, v: str) -> bool:
            row = self.routers(g.nodes[u]["tier"])
            return g.nodes[u]["tier"] == g.nodes[v]["tier"] and abs(row.index(u) - row.index(v)) > 1
        arcs = [(u, v) for u, v in g.edges if self._tiered and same_row_far(u, v)]
        straight = [e for e in g.edges if e not in arcs]
        nx.draw_networkx_edges(g, pos, edgelist=straight, ax=ax, edge_color="#b0b0b0", width=1.0)
        if arcs:
            nx.draw_networkx_edges(g, pos, edgelist=arcs, ax=ax, edge_color="#b0b0b0", width=1.0,
                                   arrows=True, arrowstyle="-", connectionstyle="arc3,rad=0.12")
        styles = {"core": ("#4a4a4a", 520, "Core router"),
                  "agg": ("#7f7f7f", 380, "Aggregation router"),
                  "edge": ("#c7c7c7", 300, "gNB / MEC")}
        for tier, (color, size, _) in styles.items():
            nx.draw_networkx_nodes(g, pos, nodelist=self.routers(tier), node_color=color,
                                   node_size=size, edgecolors="black", ax=ax)
        nx.draw_networkx_labels(g, pos, ax=ax, font_size=7, font_color="white")

        # Agents: squares next to their router (below gNBs, above other routers),
        # centred as a group, coloured by capability.
        ys = [p[1] for p in pos.values()]
        off = 0.12 * ((max(ys) - min(ys)) or 1.0)
        caps = sorted({a.capability for a in agents})
        colors = dict(zip(caps, plt.get_cmap("tab10").colors))
        by_router: dict[str, list[Agent]] = {}
        for agent in agents:
            by_router.setdefault(agent.router, []).append(agent)
        for router, group in by_router.items():
            x, y = pos[router]
            sign = -1 if g.nodes[router]["tier"] == "edge" else 1
            for k, agent in enumerate(group):
                ax.scatter(x + (k - (len(group) - 1) / 2) * 0.12 * off, y + sign * off,
                           marker="s", s=40, color=colors[agent.capability],
                           edgecolors="black", linewidths=0.5, zorder=3)

        handles = [Line2D([], [], marker="o", ls="", markersize=9, markerfacecolor=c,
                          markeredgecolor="black", label=label)
                   for c, _, label in styles.values()]
        handles += [Line2D([], [], marker="s", ls="", markersize=7, markerfacecolor=colors[c],
                           markeredgecolor="black", label=f"Agent: {c}") for c in caps]
        ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8,
                  frameon=False)
        ax.set_axis_off()
        return ax
