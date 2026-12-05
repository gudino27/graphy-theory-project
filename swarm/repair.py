from __future__ import annotations
import networkx as nx
import numpy as np

# Erasure decoding: a check with one unknown bit fixes it; repeat until nothing changes
def peel(checks, truth, known):
    value = np.where(known, truth, -1)
    changed = True
    while changed:
        changed = False
        for cov, bit in checks:
            missing = cov[~known[cov]]
            if len(missing) == 1:
                v = missing[0]
                value[v] = (bit + value[cov[cov != v]].sum()) & 1
                known[v] = True
                changed = True
    assert (value[known] == truth[known]).all(), "peeling produced a wrong bit"
    return value

# Each bot stores parity checks over bits held within `hops` of it
def encode(graph: nx.Graph, host: np.ndarray, truth: np.ndarray, rng: np.random.Generator, hops: int = 2, check_size: int = 6, per_bit: int = 2):
    stored: dict[int, list[int]] = {}
    for b, h in enumerate(host):
        if h >= 0:
            stored.setdefault(int(h), []).append(b)
    checks = []
    for h, own in stored.items():
        reach = nx.single_source_shortest_path_length(graph, h, cutoff=hops)
        pool = np.array([b for r in reach for b in stored.get(r, [])], dtype=int)
        for b in own:
            others = pool[pool != b]
            k = min(check_size - 1, len(others))
            for _ in range(per_bit):
                cov = np.concatenate(([b], rng.choice(others, k, replace=False) if k else [])).astype(int)
                checks.append((h, cov, int(truth[cov].sum() & 1)))
    return checks

# Kills bots, then peels with the checks held by the largest surviving group
def lose_and_recover(graph: nx.Graph, host: np.ndarray, checks, truth: np.ndarray, killed: set):
    survivors = graph.subgraph(set(graph.nodes) - killed)
    main = max(nx.connected_components(survivors), key=len) if survivors.number_of_nodes() else set()
    known = np.array([h >= 0 and h in main for h in host])
    peel([(cov, bit) for h, cov, bit in checks if h in main], truth, known)
    return known, main

# Rebuilds destroyed bots ring by ring from salvage, carried kits, or converted material
def repair(full: nx.Graph, light: nx.Graph, present: set, sites: list, rng: np.random.Generator,
           kits: set = frozenset(), salvage: set = frozenset(), convert_p: float = 0.0, max_rounds: int = 99,
           convert_ok=None):
    present, kits, todo = set(present), set(kits), set(sites)
    built, hops, used = [], [], {"salvage": 0, "kit": 0, "convert": 0}
    rounds = 0
    while todo and rounds < max_rounds:
        g = light.subgraph(present)
        main = max(nx.connected_components(g), key=len)
        frontier = sorted(s for s in todo if any(nb in main for nb in light.neighbors(s)))
        if not frontier:
            break
        rounds += 1
        dist, paths = (nx.multi_source_dijkstra(g, kits & main) if kits & main else ({}, {}))
        new = []
        for s in frontier:
            if s in salvage:
                used["salvage"] += 1; new.append(s); continue
            starts = [nb for nb in light.neighbors(s) if nb in main and nb in dist]
            if starts:
                nb = min(starts, key=dist.get)
                donor = paths[nb][0]
                if donor in kits:
                    kits.discard(donor); hops.append(dist[nb] + 1)
                    used["kit"] += 1; new.append(s); continue
            if convert_p and rng.random() < convert_p and (convert_ok is None or convert_ok(s)):
                used["convert"] += 1; new.append(s)
        built += new
        present |= set(new)
        todo -= set(new)
    used["kits_left"] = kits
    return built, rounds, hops, used