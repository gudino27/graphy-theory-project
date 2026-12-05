from __future__ import annotations
import networkx as nx
import numpy as np
from swarm.sim import Swarm, SwarmConfig, build_memory_code, build_swarm

BANKS, BANK_CHECKS, CHECK = 25, 20, 6

# Picks k spread-out bots: each new one is the farthest from those already picked
def farthest_points(pos, k, rng):
    chosen = [int(rng.integers(len(pos)))]
    d = np.linalg.norm(pos - pos[chosen[0]], axis=1)
    for _ in range(k - 1):
        chosen.append(int(np.argmax(d)))
        d = np.minimum(d, np.linalg.norm(pos - pos[chosen[-1]], axis=1))
    return chosen

# Swarm with local checks plus extra checks either local (control) or on long-range banks
def build_banked_swarm(rng, cfg: SwarmConfig | None = None, banks: int = BANKS, bank_checks: int = BANK_CHECKS, check: int = CHECK):
    cfg = cfg or SwarmConfig()
    local = build_swarm(cfg, rng)
    ids = farthest_points(local.pos, banks, rng)
    g = local.graph.copy()
    backbone = [(a, b) for i, a in enumerate(ids) for b in ids[i + 1:] if not g.has_edge(a, b)]
    g.add_edges_from(backbone)
    sw = Swarm(cfg, local.pos, g, backbone)
    base = build_memory_code(local, rng)
    one_more = SwarmConfig(n_bots=cfg.n_bots, link_range=cfg.link_range, hops=cfg.hops, parities_per_bot=1, check_size=cfg.check_size)
    extra_local = build_memory_code(Swarm(one_more, local.pos, local.graph, []), rng)
    on_banks = [(b, rng.choice(cfg.n_bots, check, replace=False)) for b in ids for _ in range(bank_checks)]
    return sw, ids, {"A": base, "B": base + extra_local, "C": base + on_banks}

# Which bank checks are still valid after the data changes and banks rotate oldest-first
def fresh_mask(n_bits, bank_checks, per_round, rng, change_prob=0.01, rounds=1000):
    m = len(bank_checks)
    last_change = np.full(n_bits, -1)
    made = np.zeros(m, int)
    covers = np.array([cov for _, cov in bank_checks])
    ptr, credit = 0, 0.0
    for t in range(1, rounds + 1):
        last_change[rng.random(n_bits) < change_prob] = t
        credit += per_round
        while credit >= 1:
            covers[ptr] = rng.choice(n_bits, covers.shape[1], replace=False)
            made[ptr] = t; ptr = (ptr + 1) % m; credit -= 1
    fresh = (last_change[covers] <= made[:, None]).all(axis=1)
    return fresh, covers

# Adds one bridging link from each cut-off piece of survivors to the main group
def regroup(sw: Swarm, alive: np.ndarray) -> Swarm:
    g = sw.graph.copy()
    comps = sorted(nx.connected_components(g.subgraph(np.flatnonzero(alive))), key=len, reverse=True)
    if len(comps) > 1:
        main = np.array(sorted(comps[0]))
        for c in comps[1:]:
            c = np.array(sorted(c))
            d = np.linalg.norm(sw.pos[c][:, None] - sw.pos[main][None], axis=2)
            i, j = np.unravel_index(np.argmin(d), d.shape)
            g.add_edge(int(c[i]), int(main[j]))
    return Swarm(sw.cfg, sw.pos, g, sw.long_edges)