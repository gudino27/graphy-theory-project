import csv
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from swarm.repair import encode, lose_and_recover, repair
from swarm.sim import SwarmConfig, build_swarm

OUT = ROOT / "results"
SEED, TRIALS, HIT, HITS = 453, 200, 0.20, 6
MAX_ROUNDS = 4
KITS, SALVAGE, CONVERT = 0.25, 0.5, 1 / 3
CONDS = [("none", "No repair"),
         ("kits", "Carried spare kits only (25% of bots, finite)"),
         ("salvage", "Salvage wrecks only (50% usable)"),
         ("convert", "Convert surroundings only (slow, unlimited)"),
         ("all", "All three")]
COLORS = {"none": "#52514e", "kits": "#eb6834", "salvage": "#1baf7a", "convert": "#eda100", "all": "#2a78d6"}
MARKERS = {"none": "x", "kits": "s", "salvage": "^", "convert": "D", "all": "o"}
LONG_LINKS = 100
from experiments.common import INK, MUTED, PAPER, ci95

# The n bots nearest a random point (a regional hit)
def blast(pos, rng, n):
    return set(np.argsort(np.linalg.norm(pos - rng.random(3), axis=1))[:n].tolist())

# Six hits with repair rounds in between; returns knowledge and bots after each hit
def run(sw, light, truth, centres, cond, rng):
    n = len(truth)
    present, host = set(range(n)), np.arange(n)
    kits = {b for b in range(n) if rng.random() < KITS} if cond in ("kits", "all") else set()
    wrecks = set()
    hist = []
    for k in range(HITS):
        g = sw.graph.subgraph(present)
        checks = encode(g, host, truth, rng)
        killed = blast(sw.pos, np.random.default_rng(centres[k]), int(HIT * n)) & present
        known, main = lose_and_recover(g, host, checks, truth, killed)
        alive = present - killed
        held = known | np.array([h >= 0 and h in alive for h in host])
        kits -= killed
        if cond in ("salvage", "all"):
            wrecks |= {d for d in killed if rng.random() < SALVAGE}
        built, used = [], {}
        if cond != "none" and main:
            built, _, _, used = repair(sw.graph, light, alive, sorted(set(range(n)) - alive), rng, kits, wrecks, CONVERT if cond in ("convert", "all") else 0.0, MAX_ROUNDS)
            wrecks -= set(built)
            kits = used["kits_left"]
        present = alive | set(built)
        main_g = sw.graph.subgraph(present)
        big = max(nx.connected_components(main_g), key=len) if present else set()
        big_list = np.array(sorted(big)); tree = cKDTree(sw.pos[big_list]) if len(big_list) else None
        new_host = np.full(n, -1)
        for b in range(n):
            if not held[b]:
                continue
            if b in present:
                new_host[b] = b
            elif host[b] in present:
                new_host[b] = host[b]
            elif tree is not None:
                new_host[b] = big_list[tree.query(sw.pos[b])[1]]
        host = new_host
        deg = 2 * main_g.number_of_edges() / max(len(present), 1)
        hist.append(dict(hit=k + 1, knowledge=known.mean(), bots=len(present) / n, main_group=len(big) / n, mean_degree=deg, rebuilt=len(built)))
    return hist

# One swarm under every repair condition, from the same seed
def trial(L, seed):
    rng = np.random.default_rng(seed)
    sw = build_swarm(SwarmConfig(long_links=L), rng)
    light = sw.graph.copy(); light.remove_edges_from(sw.long_edges)
    truth = rng.integers(0, 2, sw.cfg.n_bots)
    centres = rng.integers(1 << 32, size=HITS)
    return {c: run(sw, light, truth, centres, c, np.random.default_rng((seed, i))) for i, (c, _) in enumerate(CONDS)}

def main():
    rows = []
    for L in (0, LONG_LINKS):
        res = [trial(L, SEED * 1000 + t) for t in range(TRIALS)]
        for cond, label in CONDS:
            for k in range(HITS):
                vals = {key: np.array([r[cond][k][key] for r in res]) for key in res[0][cond][k]}
                kn = vals["knowledge"]
                rows.append(dict(long_links=L, condition=cond, label=label, hit=k + 1, knowledge=kn.mean(),
                                 ci95=ci95(kn), bots=vals["bots"].mean(),
                                 main_group=vals["main_group"].mean(), mean_degree=vals["mean_degree"].mean(),
                                 rebuilt_per_hit=vals["rebuilt"].mean(), trials=TRIALS))
            last = [r for r in rows if r["long_links"] == L and r["condition"] == cond]
            print(f"L={L:3d} {cond:8s}: knowledge after hits 1..6 " +
                  " ".join(f"{r['knowledge'] * 100:5.1f}" for r in last) +
                  f" | bots left {last[-1]['bots'] * 100:5.1f}%, mean degree {last[-1]['mean_degree']:4.1f}", flush=True)
    OUT.mkdir(exist_ok=True)
    with open(OUT / "08_self_repair.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=rows[0].keys())
        w.writeheader(); w.writerows(rows)
    plot(rows)

def plot(rows):
    fig, axes = plt.subplots(1, 2, figsize=(13.33, 5.6))
    sel = lambda c, key: [r[key] for r in rows if r["long_links"] == LONG_LINKS and r["condition"] == c]
    hits = list(range(1, HITS + 1))
    for cond, label in CONDS:
        y = np.array(sel(cond, "knowledge")) * 100; e = np.array(sel(cond, "ci95")) * 100
        for ax, key in [(axes[0], None), (axes[1], "bots")]:
            yy = y if key is None else np.array(sel(cond, key)) * 100
            ax.plot(hits, yy, marker=MARKERS[cond], ms=7, lw=2, color=COLORS[cond], label=label)
            if key is None:
                ax.fill_between(hits, y - e, y + e, color=COLORS[cond], alpha=0.15, lw=0)
    axes[0].set_ylabel("Swarm knowledge still held (%)", fontsize=12, color=MUTED)
    axes[1].set_ylabel("Bots remaining (% of original 500)", fontsize=12, color=MUTED)
    axes[0].set_title("Knowledge after each regional loss", fontsize=13, loc="left", color=INK)
    axes[1].set_title("Bots remaining: fewer bots, more bits each", fontsize=13, loc="left", color=INK)
    for ax in axes:
        ax.set_xlabel("Regional losses so far (each destroys 20% of the volume)", fontsize=12, color=MUTED)
        ax.set_xticks(hits); ax.grid(alpha=0.25); ax.set_axisbelow(True)
        ax.tick_params(labelsize=11, colors=MUTED)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_facecolor(PAPER)
    axes[0].set_ylim(0, 102); axes[1].set_ylim(0, 102)
    axes[0].legend(frameon=False, fontsize=10, loc="lower left")
    fig.suptitle("Self-repair can't restore lost data, but it stops repeated losses from compounding", fontsize=15, x=0.01, ha="left", color=INK)
    fig.text(0.01, 0.01, f"Measured in simulation (graph model, not physics) · 500 bots, range 0.18, {LONG_LINKS} long links, "
             f"2-hop checks of 6 bits · {MAX_ROUNDS} repair rounds between losses · {TRIALS} trials, seed {SEED}, "
             "same blast points for every condition\nband = 95% CI · speculative hardware: kits, salvage and conversion "
             "rates are assumptions", fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(OUT / "08_self_repair.png", dpi=220, facecolor=PAPER)
    print(f"Saved {OUT / '08_self_repair.png'}")

if __name__ == "__main__":
    main()