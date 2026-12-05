import csv
import sys
from pathlib import Path
import matplotlib.pyplot as plt
plt.rcParams["mathtext.fontset"] = "cm"
import networkx as nx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from swarm.sim import SwarmConfig, build_swarm, destroy_region

OUT = ROOT / "results"
SEED, GRAPHS = 453, 10
LONG = [0, 25, 100, 400]
from experiments.common import INK, MUTED, PAPER

# Kruskal minimum spanning forest with a union-find
def kruskal(g, weight):
    parent = {v: v for v in g}

    def find(v):
        while parent[v] != v:
            parent[v] = parent[parent[v]]; v = parent[v]
        return v
    tree = nx.Graph(); tree.add_nodes_from(g)
    for u, v, d in sorted(g.edges(data=True), key=lambda e: e[2][weight]):
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[ru] = rv; tree.add_edge(u, v, **d)
    return tree

# Kruskal vs BFS tree: broadcast energy, depth, and pieces after damage
def part_a(rng):
    rows = []
    for _ in range(GRAPHS):
        sw = build_swarm(SwarmConfig(), rng)
        g = sw.graph.subgraph(max(nx.connected_components(sw.graph), key=len)).copy()
        for u, v in g.edges:
            g[u][v]["energy"] = float(np.sum((sw.pos[u] - sw.pos[v]) ** 2))
        gateway = min(g, key=lambda v: np.linalg.norm(sw.pos[v]))
        mst = kruskal(g, "energy")
        assert nx.is_tree(mst) and mst.number_of_edges() == g.number_of_nodes() - 1
        prim = nx.minimum_spanning_tree(g, weight="energy", algorithm="prim")
        assert abs(mst.size("energy") - prim.size("energy")) < 1e-9
        bfs = nx.bfs_tree(g, gateway).to_undirected()
        for u, v in bfs.edges:
            bfs[u][v]["energy"] = g[u][v]["energy"]
        depth = lambda t: max(nx.single_source_shortest_path_length(t, gateway).values())
        alive = destroy_region(sw, 0.2, rng)
        old = mst.subgraph([v for v in mst if alive[v]])
        surv = g.subgraph([v for v in g if alive[v]]).copy()
        rebuilt = kruskal(surv, "energy")
        assert nx.is_forest(old) and nx.is_forest(rebuilt)
        assert nx.number_connected_components(rebuilt) == nx.number_connected_components(surv)
        rows.append(dict(bfs_energy=bfs.size("energy"), mst_energy=mst.size("energy"), bfs_depth=depth(bfs),
                         mst_depth=depth(mst), old_tree_pieces=nx.number_connected_components(old),
                         rebuilt_forest_trees=nx.number_connected_components(rebuilt),
                         surviving_components=nx.number_connected_components(surv)))
    m = {k: np.mean([r[k] for r in rows]) for k in rows[0]}
    print(f"A. Kruskal MST vs BFS tree ({GRAPHS} swarms): energy MST {m['mst_energy']:.2f} vs BFS {m['bfs_energy']:.2f} "
          f"({(1 - m['mst_energy'] / m['bfs_energy']) * 100:.0f}% less), depth MST {m['mst_depth']:.1f} hops vs BFS "
          f"{m['bfs_depth']:.1f}; after 20% region: old MST shatters into {m['old_tree_pieces']:.1f} pieces, rebuilt forest has "
          f"{m['rebuilt_forest_trees']:.1f} trees = {m['surviving_components']:.1f} components (Kruskal = Prim in all {GRAPHS})")
    return rows, m

# DFS (Tarjan) cut vertices and bridges, each checked by deleting it
def part_b(rng):
    rows = []
    for L in LONG:
        aps, brs, ok = [], [], 0
        for _ in range(GRAPHS):
            g = build_swarm(SwarmConfig(long_links=L), rng).graph
            big = g.subgraph(max(nx.connected_components(g), key=len)).copy()
            ap = list(nx.articulation_points(big))
            for v in ap:
                h = big.copy(); h.remove_node(v); ok += nx.number_connected_components(h) > 1
            aps.append(len(ap)); brs.append(len(list(nx.bridges(big))))
        checked = sum(aps)
        rows.append(dict(long_links=L, articulation_points=np.mean(aps), bridges=np.mean(brs), definition_checked=f"{ok}/{checked}"))
        print(f"B. L={L:3d}: {np.mean(aps):4.1f} cut bots, {np.mean(brs):4.1f} bridge links per swarm " f"(each cut bot verified: {ok}/{checked})")
    return rows

def plot(ma, rb):
    fig, axes = plt.subplots(1, 2, figsize=(13.33, 5.6))
    ax = axes[0]
    labels = ["Total energy\n(sum of $d^2$, relative)", "Delivery time\n(hops to farthest bot)"]
    bfs = [1.0, ma["bfs_depth"]]; mst = [ma["mst_energy"] / ma["bfs_energy"], ma["mst_depth"]]
    x = np.arange(2); w = 0.36
    ax2 = ax.twinx(); ax2.set_axis_off()
    for i, (b, m) in enumerate(zip(bfs, mst)):
        scale = max(b, m)
        for off, val, color, name in [(-w / 2, b, "#eb6834", "BFS tree (fewest hops)"), (w / 2, m, "#2a78d6", "Kruskal MST (least energy)")]:
            ax.bar(i + off, val / scale, w * 0.94, color=color, label=name if i == 0 else None)
            txt = f"{val:.2f}×" if i == 0 else f"{val:.1f}"
            ax.text(i + off, val / scale + 0.02, txt, ha="center", va="bottom", fontsize=11.5, color=INK)
    ax.set_xticks(x, labels, fontsize=11.5); ax.set_yticks([]); ax.set_ylim(0, 1.45)
    ax.set_title("Kruskal: cheapest broadcast tree, but slower", fontsize=13, loc="left", color=INK)
    ax.legend(frameon=False, fontsize=11, loc="upper center", ncol=2)
    ax = axes[1]
    xs = np.arange(len(rb)); w = 0.36
    ax.bar(xs - w / 2, [r["articulation_points"] for r in rb], w * 0.94, color="#52514e", label="Cut bots (articulation points)")
    ax.bar(xs + w / 2, [r["bridges"] for r in rb], w * 0.94, color="#eda100", label="Bridge links")
    for i, r in enumerate(rb):
        ax.text(i - w / 2, r["articulation_points"] + 0.15, f"{r['articulation_points']:.1f}", ha="center", fontsize=10.5)
        ax.text(i + w / 2, r["bridges"] + 0.15, f"{r['bridges']:.1f}", ha="center", fontsize=10.5)
    ax.set_xticks(xs, [str(r["long_links"]) for r in rb])
    ax.set_xlabel("Random long links", fontsize=12, color=MUTED)
    ax.set_ylabel("Single points of failure per swarm", fontsize=12, color=MUTED)
    ax.set_title("DFS (Tarjan): single points of failure", fontsize=13, loc="left", color=INK)
    ax.legend(frameon=False, fontsize=11, loc="upper right")
    for ax in axes:
        ax.tick_params(labelsize=11, colors=MUTED); ax.grid(alpha=0.25, axis="y"); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_facecolor(PAPER)
    fig.suptitle("Trees and weak points: how the main brain should reach the swarm", fontsize=15, x=0.01, ha="left", color=INK)
    fig.text(0.01, 0.01, f"Measured on swarm graphs (500 bots, range 0.18), {GRAPHS} swarms each, seed {SEED} · energy per link $\\propto d^2$ · "
             f"Kruskal checked = Prim on every swarm\nafter a 20% region the old MST shatters into {ma['old_tree_pieces']:.1f} pieces "
             f"(no spare paths); rebuilt Kruskal forest: {ma['rebuilt_forest_trees']:.1f} trees = 1 per component · cut bots verified",
             fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(OUT / "16_trees_and_weak_points.png", dpi=220, facecolor=PAPER)
    print(f"Saved {OUT / '16_trees_and_weak_points.png'}")

def main():
    rng = np.random.default_rng(SEED)
    ra, ma = part_a(rng)
    rb = part_b(rng)
    OUT.mkdir(exist_ok=True)
    with open(OUT / "16_trees_and_weak_points.csv", "w", newline="") as fh:
        rows = [dict(part="A", **r) for r in ra] + [dict(part="B", **r) for r in rb]
        w = csv.DictWriter(fh, fieldnames=sorted({k for r in rows for k in r})); w.writeheader(); w.writerows(rows)
    plot(ma, rb)

if __name__ == "__main__":
    main()