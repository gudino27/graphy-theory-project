from __future__ import annotations
from dataclasses import dataclass
import networkx as nx
import numpy as np
from scipy.sparse.linalg import eigsh
from scipy.spatial import cKDTree

@dataclass
class SwarmConfig:
    n_bots: int = 500
    link_range: float = 0.18
    long_links: int = 0
    hops: int = 2
    parities_per_bot: int = 2
    check_size: int = 6

@dataclass
class Swarm:
    cfg: SwarmConfig
    pos: np.ndarray
    graph: nx.Graph
    long_edges: list[tuple[int, int]]

def build_swarm(cfg: SwarmConfig, rng: np.random.Generator) -> Swarm:
    pos = rng.random((cfg.n_bots, 3))
    g = nx.Graph()
    g.add_nodes_from(range(cfg.n_bots))
    for i, j in cKDTree(pos).query_pairs(cfg.link_range):
        g.add_edge(i, j)

    long_edges = []
    while len(long_edges) < cfg.long_links:
        i, j = rng.choice(cfg.n_bots, 2, replace=False)
        if not g.has_edge(i, j):
            g.add_edge(int(i), int(j))
            long_edges.append((int(i), int(j)))
    return Swarm(cfg, pos, g, long_edges)

# Laplacian spectral gap (algebraic connectivity) of the swarm graph
def spectral_gap(g: nx.Graph) -> float:
    big = g.subgraph(max(nx.connected_components(g), key=len))
    L = nx.normalized_laplacian_matrix(big).astype(float)
    vals = eigsh(L, k=2, which="SM", return_eigenvectors=False, tol=1e-6)
    return float(sorted(vals)[1])

# Rounds of neighbour averaging until all bots agree within tol
def consensus_rounds(g: nx.Graph, rng: np.random.Generator, tol: float = 1e-3, max_rounds: int = 5000) -> int:
    big = g.subgraph(max(nx.connected_components(g), key=len))
    nodes = list(big.nodes)
    idx = {v: k for k, v in enumerate(nodes)}
    deg = np.array([big.degree(v) for v in nodes])
    edges = np.array([(idx[a], idx[b]) for a, b in big.edges])
    w = 1.0 / (1 + np.maximum(deg[edges[:, 0]], deg[edges[:, 1]]))

    x = rng.random(len(nodes))
    target = x.mean()
    for t in range(1, max_rounds + 1):
        flow = w * (x[edges[:, 1]] - x[edges[:, 0]])
        x = x + np.bincount(edges[:, 0], flow, len(x)) - np.bincount(edges[:, 1], flow, len(x))
        if np.abs(x - target).max() < tol:
            return t
    return max_rounds

# Each bot gets parity checks over bits held by bots within 2 hops
def build_memory_code(sw: Swarm, rng: np.random.Generator) -> list[tuple[int, np.ndarray]]:
    cfg = sw.cfg
    checks = []
    for b in range(cfg.n_bots):
        reach = nx.single_source_shortest_path_length(sw.graph, b, cutoff=cfg.hops)
        others = np.array([v for v in reach if v != b])
        k = min(cfg.check_size - 1, len(others))
        for _ in range(cfg.parities_per_bot):
            partners = rng.choice(others, k, replace=False) if k else np.array([], int)
            checks.append((b, np.concatenate(([b], partners)).astype(int)))
    return checks

def destroy_region(sw: Swarm, fraction: float, rng: np.random.Generator) -> np.ndarray:
    centre = rng.random(3)
    dist = np.linalg.norm(sw.pos - centre, axis=1)
    n_dead = int(round(fraction * sw.cfg.n_bots))
    alive = np.ones(sw.cfg.n_bots, bool)
    alive[np.argsort(dist)[:n_dead]] = False
    return alive

def destroy_random(sw: Swarm, fraction: float, rng: np.random.Generator) -> np.ndarray:
    n_dead = int(round(fraction * sw.cfg.n_bots))
    alive = np.ones(sw.cfg.n_bots, bool)
    alive[rng.choice(sw.cfg.n_bots, n_dead, replace=False)] = False
    return alive

# Copy of the swarm with a random fraction of links removed
def drop_links(sw: Swarm, fraction: float, rng: np.random.Generator) -> Swarm:
    edges = list(sw.graph.edges)
    keep = rng.random(len(edges)) >= fraction
    g = nx.Graph()
    g.add_nodes_from(sw.graph.nodes)
    g.add_edges_from(e for e, k in zip(edges, keep) if k)
    return Swarm(sw.cfg, sw.pos, g, [e for e in sw.long_edges if g.has_edge(*e)])

# Peels lost bits using checks held by the largest surviving group; returns fractions known
def recover(sw: Swarm, checks, alive: np.ndarray, rng: np.random.Generator) -> dict:
    n = sw.cfg.n_bots
    truth = rng.integers(0, 2, n)
    parity = [(h, cov, int(truth[cov].sum() & 1)) for h, cov in checks]

    survivors = sw.graph.subgraph(np.flatnonzero(alive))
    if survivors.number_of_nodes() == 0:
        return {"main_group": 0.0, "known_before": 0.0, "known_after": 0.0, "verified": True}
    main = max(nx.connected_components(survivors), key=len)
    in_main = np.zeros(n, bool)
    in_main[list(main)] = True

    known = in_main.copy()
    value = np.where(known, truth, -1)
    usable = [(cov, bit) for h, cov, bit in parity if in_main[h]]
    known_before = known.mean()

    changed = True
    while changed:
        changed = False
        for cov, bit in usable:
            missing = cov[~known[cov]]
            if len(missing) == 1:
                v = missing[0]
                rest = cov[cov != v]
                value[v] = (bit + value[rest].sum()) & 1
                known[v] = True
                changed = True

    verified = bool((value[known] == truth[known]).all())
    return {"main_group": in_main.mean(), "known_before": known_before, "known_after": known.mean(), "verified": verified}