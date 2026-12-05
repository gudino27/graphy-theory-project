import csv
import sys
from math import comb
from pathlib import Path
import matplotlib.pyplot as plt
plt.rcParams["mathtext.fontset"] = "cm"
import networkx as nx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from swarm.banks import build_banked_swarm
from swarm.sim import SwarmConfig, build_swarm

OUT = ROOT / "results"
SEED = 453
LONG = [0, 25, 100, 400]
PAIRS, GRAPHS = 40, 5
J = [0, 5, 10, 25, 50, 100, 150]
K = [1, 2, 3, 4]
TARGETS, ATTACKS = 40, 200
from experiments.common import INK, MUTED, PAPER
COLORS = {1: "#52514e", 2: "#eb6834", 3: "#1baf7a", 4: "#2a78d6"}
MARKERS = {1: "x", 2: "s", 3: "^", 4: "o"}

# Menger check: max disjoint paths equals min vertex cut on swarm pairs
def part_a(rng):
    rows = []
    for L in LONG:
        kap, equal = [], 0
        for _ in range(GRAPHS):
            g = build_swarm(SwarmConfig(long_links=L), rng).graph
            big = g.subgraph(max(nx.connected_components(g), key=len)).copy()
            nodes = list(big)
            done = 0
            while done < PAIRS:
                s, t = rng.choice(nodes, 2, replace=False)
                if big.has_edge(s, t):
                    continue
                paths = len(list(nx.node_disjoint_paths(big, s, t)))
                cut = len(nx.minimum_node_cut(big, s, t))
                equal += paths == cut; done += 1; kap.append(paths)
        rows.append(dict(long_links=L, pairs=len(kap), menger_holds=equal, mean_disjoint_paths=np.mean(kap), min_disjoint_paths=min(kap)))
        print(f"A. L={L:3d}: {equal}/{len(kap)} pairs have max disjoint paths = min vertex cut; " f"mean {np.mean(kap):.1f} disjoint paths (min {min(kap)})")
    return rows

# How often a spy reads a command split over k disjoint paths, measured vs theory
def part_b(rng):
    sw, banks, _ = build_banked_swarm(rng)
    g = sw.graph.copy()
    g.add_edges_from(("OP", b) for b in banks)
    n = sw.cfg.n_bots
    others = [v for v in range(n) if v not in banks]
    res = {(k, j): [] for k in K for j in J}
    theory = {(k, j): [] for k in K for j in J}
    for _ in range(TARGETS):
        t = int(rng.choice(others))
        disjoint = sorted(nx.node_disjoint_paths(g, "OP", t), key=len)
        shortest = nx.shortest_path(g, "OP", t)
        for k in K:
            paths = [shortest] if k == 1 else disjoint[:k]
            if len(paths) < k:
                continue
            interiors = [set(p[1:-1]) for p in paths]
            for j in J:
                hits = 0
                for _ in range(ATTACKS):
                    bad = set(rng.choice(n, j, replace=False).tolist()) if j else set()
                    hits += all(bad & I for I in interiors)
                res[(k, j)].append(hits / ATTACKS)
                theory[(k, j)].append(np.prod([1 - comb(n - len(I), j) / comb(n, j) for I in interiors]))
    rows = []
    for k in K:
        for j in J:
            rows.append(dict(k=k, attacker_bots=j, p_read=np.mean(res[(k, j)]), p_read_theory=np.mean(theory[(k, j)]), targets=len(res[(k, j)]), attacks=ATTACKS))
        print(f"B. {'single path' if k == 1 else f'split over {k} disjoint paths'}: P(attacker reads) at j=" +
              " ".join(f"{r['attacker_bots']}:{r['p_read'] * 100:4.1f}%" for r in rows[-len(J):]))
    return rows

def plot(ra, rb):
    fig, axes = plt.subplots(1, 2, figsize=(13.33, 5.6), gridspec_kw={"width_ratios": [1, 1.5]})
    ax = axes[0]
    x = np.arange(len(ra))
    ax.bar(x, [r["mean_disjoint_paths"] for r in ra], 0.6, color="#2a78d6")
    for i, r in enumerate(ra):
        ax.text(i, r["mean_disjoint_paths"] + 0.3, f"{r['mean_disjoint_paths']:.1f}\n{r['menger_holds']}/{r['pairs']} ✓", ha="center", va="bottom", fontsize=10.5, color=INK)
    ax.set_xticks(x, [str(r["long_links"]) for r in ra])
    ax.set_xlabel("Random long links", fontsize=12, color=MUTED)
    ax.set_ylabel("Vertex-disjoint paths between two bots", fontsize=12, color=MUTED)
    ax.set_ylim(0, max(r["mean_disjoint_paths"] for r in ra) * 1.3)
    ax.set_title("Menger: disjoint paths = min cut (✓ = pairs where equal)", fontsize=12.5, loc="left", color=INK)
    ax = axes[1]
    for k in K:
        sel = [r for r in rb if r["k"] == k]
        js = [r["attacker_bots"] for r in sel]
        ax.plot(js, [r["p_read_theory"] * 100 for r in sel], ls="--", lw=1.2, color=COLORS[k])
        ax.plot(js, [r["p_read"] * 100 for r in sel], marker=MARKERS[k], ms=8, lw=2.2, color=COLORS[k],
                label="One shortest path" if k == 1 else f"Split into {k} pieces on {k} disjoint paths")
    ax.set_xlabel("Bots secretly controlled by an attacker (of 500)", fontsize=12, color=MUTED)
    ax.set_ylabel("Chance the attacker reads a command (%)", fontsize=12, color=MUTED)
    ax.set_ylim(0, 102)
    ax.set_title("Operator → bot commands: split across disjoint paths", fontsize=12.5, loc="left", color=INK)
    ax.legend(frameon=False, fontsize=10.5, loc="upper left")
    for ax in axes:
        ax.grid(alpha=0.25, axis="y"); ax.set_axisbelow(True); ax.tick_params(labelsize=11, colors=MUTED)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_facecolor(PAPER)
    fig.suptitle("More disjoint paths = harder to cut, harder to spy on", fontsize=15, x=0.01, ha="left", color=INK)
    fig.text(0.01, 0.01, f"Left: proven theorem checked on swarm graphs (500 bots, range 0.18), {GRAPHS} graphs × {PAIRS} pairs. "
             f"Right: measured, operator linked to 25 memory banks, {TARGETS} target bots × {ATTACKS} random attacks; "
             "\ndashed = theory $\\prod_i \\left(1 - \\binom{N-l_i}{j} / \\binom{N}{j}\\right)$ · seed 453 · tampering is caught by an authentication tag; this plot is the "
             "risk of being READ", fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(OUT / "13_menger.png", dpi=220, facecolor=PAPER)
    print(f"Saved {OUT / '13_menger.png'}")

def main():
    rng = np.random.default_rng(SEED)
    ra, rb = part_a(rng), part_b(rng)
    OUT.mkdir(exist_ok=True)
    with open(OUT / "13_menger.csv", "w", newline="") as fh:
        keys = sorted({k for r in ra + rb for k in r})
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(ra + rb)
    plot(ra, rb)

if __name__ == "__main__":
    main()