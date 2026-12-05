from __future__ import annotations
from dataclasses import dataclass
import numpy as np

# Bipartite graph: bits on one side, parity checks on the other
@dataclass
class TannerGraph:
    n: int
    m: int
    var_checks: np.ndarray
    check_vars: list[np.ndarray]

    @property
    def c(self) -> int:
        return self.var_checks.shape[1]

    def parity_matrix(self) -> np.ndarray:
        H = np.zeros((self.m, self.n), dtype=np.uint8)
        for v in range(self.n):
            H[self.var_checks[v], v] = 1
        return H

# Builds the check -> bits lists from each bit's list of checks
def _from_edges(n: int, m: int, var_checks: np.ndarray) -> TannerGraph:
    buckets: list[list[int]] = [[] for _ in range(m)]
    for v in range(n):
        for ch in var_checks[v]:
            buckets[ch].append(v)
    return TannerGraph(n, m, var_checks, [np.array(b) for b in buckets])

# Configuration model: random (c, d)-biregular Tanner graph, repeated edges rejected
def random_tanner_graph(n: int, c: int, d: int, rng: np.random.Generator) -> TannerGraph:
    if (n * c) % d:
        raise ValueError("n*c must be divisible by d")
    m = n * c // d
    sockets = np.repeat(np.arange(m), d)
    rng.shuffle(sockets)
    vc = sockets.reshape(n, c)

    for _ in range(100 * n):
        bad = [v for v in range(n) if len(set(vc[v])) < c]
        if not bad:
            break
        v = bad[0]
        i = next(i for i in range(c) if list(vc[v]).count(vc[v][i]) > 1)
        u, j = rng.integers(n), rng.integers(c)
        if vc[u][j] not in vc[v] and vc[v][i] not in vc[u]:
            vc[v][i], vc[u][j] = vc[u][j], vc[v][i]
    return _from_edges(n, m, vc)

# Same degrees, but each bit only joins nearby checks (no expansion)
def local_tanner_graph(n: int, c: int, d: int) -> TannerGraph:
    m = n * c // d
    vc = np.array([[(v * m // n + k) % m for k in range(c)] for v in range(n)])
    return _from_edges(n, m, vc)

# Returns (lambda2, lambda1) of the bipartite graph, for the spectral gap
def second_singular_value(g: TannerGraph) -> tuple[float, float]:
    s = np.linalg.svd(g.parity_matrix().astype(float), compute_uv=False)
    return float(s[1]), float(s[0])

# Average fraction of a set's c*|S| edges that land on distinct checks
def vertex_expansion(g: TannerGraph, size: int, trials: int, rng: np.random.Generator,
                     clustered: bool = False) -> float:
    ratios = []
    for _ in range(trials):
        if clustered:
            start = rng.integers(g.n)
            S = (start + np.arange(size)) % g.n
        else:
            S = rng.choice(g.n, size, replace=False)
        ratios.append(len(np.unique(g.var_checks[S])) / (g.c * size))
    return float(np.mean(ratios))

# Sipser-Spielman: flip a bit with more than half its checks unsatisfied, repeat
def flip_decode(g: TannerGraph, received: np.ndarray, max_flips: int | None = None,
                history: list | None = None) -> np.ndarray:
    word = received.astype(np.uint8).copy()
    syndrome = np.zeros(g.m, dtype=np.uint8)
    for j, vs in enumerate(g.check_vars):
        syndrome[j] = word[vs].sum() & 1
    unsat = syndrome[g.var_checks].sum(axis=1).astype(int)

    limit = max_flips or g.m
    for _ in range(limit):
        if history is not None:
            history.append(int(syndrome.sum()))
        v = int(np.argmax(unsat))
        if 2 * unsat[v] <= g.c:
            break
        word[v] ^= 1
        for ch in g.var_checks[v]:
            syndrome[ch] ^= 1
            delta = 1 if syndrome[ch] else -1
            unsat[g.check_vars[ch]] += delta
    return word

# True if the all-zero word with random errors at rate p decodes back to zero
def decode_trial(g: TannerGraph, p: float, rng: np.random.Generator) -> bool:
    error = (rng.random(g.n) < p).astype(np.uint8)
    return not flip_decode(g, error).any()

# Copy with a fraction of checks dead (they always report satisfied)
def damage_checks(g: TannerGraph, fraction: float, rng: np.random.Generator) -> TannerGraph:
    dead = rng.random(g.m) < fraction
    keep = [vs if not dead[j] else np.array([], dtype=int) for j, vs in enumerate(g.check_vars)]
    return TannerGraph(g.n, g.m, g.var_checks, keep)