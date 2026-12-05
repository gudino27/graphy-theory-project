import csv
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from swarm.sim import (SwarmConfig, build_memory_code, build_swarm, destroy_random, destroy_region, drop_links, recover)

OUT = ROOT / "results"
SEED, TRIALS = 453, 200
LONG_LINKS = [0, 100, 400]
FRACTIONS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
MODES = [("regional", "Region destroyed\n(bots nearest one point)"),
         ("random", "Random bots fail\n(scattered)"),
         ("links", "Random links fail\n(all bots survive)")]
COLORS = {0: "#2a78d6", 100: "#eb6834", 400: "#1baf7a"}
MARKERS = {0: "o", 100: "s", 400: "^"}
from experiments.common import INK, MUTED, PAPER, ci95

# Knowledge kept after losing a fraction f by region, random bots, or random links
def one_run(L, mode, f, rng):
    sw = build_swarm(SwarmConfig(long_links=L), rng)
    checks = build_memory_code(sw, rng)
    if mode == "links":
        hurt, alive = drop_links(sw, f, rng), np.ones(sw.cfg.n_bots, bool)
    else:
        hurt, alive = sw, (destroy_region if mode == "regional" else destroy_random)(sw, f, rng)
    r = recover(hurt, checks, alive, rng)
    assert r["verified"], "peeling produced a wrong bit"
    return r["known_before"], r["known_after"]

def main():
    rng = np.random.default_rng(SEED)
    rows = []
    for mode, _ in MODES:
        for L in LONG_LINKS:
            for f in FRACTIONS:
                before, after = zip(*(one_run(L, mode, f, rng) for _ in range(TRIALS)))
                rows.append(dict(mode=mode, long_links=L, fraction_lost=f, kept_without_code=np.mean(before), kept_with_code=np.mean(after), ci95_with_code=ci95(after), trials=TRIALS))
                print(f"{mode:8s} L={L:3d} f={f:.1f}: kept {np.mean(before) * 100:5.1f}% -> "
                      f"{np.mean(after) * 100:5.1f}% after peeling")
    OUT.mkdir(exist_ok=True)
    with open(OUT / "07_random_losses.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=rows[0].keys())
        w.writeheader(); w.writerows(rows)

    kbar = np.mean([2 * build_swarm(SwarmConfig(), rng).graph.number_of_edges() / 500 for _ in range(10)])
    fc = 1 - 2.73 / kbar
    print(f"mean degree {kbar:.2f} -> percolation predicts random-bot collapse near {fc * 100:.0f}% lost")

    fig, axes = plt.subplots(1, 3, figsize=(13.33, 5.4), sharey=True)
    for ax, (mode, title) in zip(axes, MODES):
        for L in LONG_LINKS:
            sel = [r for r in rows if r["mode"] == mode and r["long_links"] == L]
            x = np.array([r["fraction_lost"] for r in sel]) * 100
            y = np.array([r["kept_with_code"] for r in sel]) * 100
            e = np.array([r["ci95_with_code"] for r in sel]) * 100
            ax.fill_between(x, y - e, y + e, color=COLORS[L], alpha=0.18, lw=0)
            ax.plot(x, y, marker=MARKERS[L], ms=7, lw=2, color=COLORS[L], label=f"{L} long links" if mode == "regional" else None)
        sel = [r for r in rows if r["mode"] == mode and r["long_links"] == 0]
        ax.plot([r["fraction_lost"] * 100 for r in sel], [r["kept_without_code"] * 100 for r in sel], ls=":", lw=2, color=MUTED, label="No code, 0 long links" if mode == "regional" else None)
        if mode == "random":
            ax.axvline(fc * 100, color=INK, lw=1.2, ls="--")
            ax.text(fc * 100 - 7, 4, f"percolation theory:\nnetwork shatters\nat {fc * 100:.0f}% lost", ha="right", va="bottom", fontsize=10, color=INK)
        ax.set_title(title, fontsize=13, color=INK, loc="left")
        ax.set_xlabel("Lost (% of bots, or % of links)", fontsize=12, color=MUTED)
        ax.set_xlim(-2, 82); ax.set_ylim(0, 103)
        ax.grid(alpha=0.25); ax.set_axisbelow(True)
        ax.tick_params(labelsize=11, colors=MUTED)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_facecolor(PAPER)
    axes[0].set_ylabel("Swarm knowledge still held (%)", fontsize=12, color=MUTED)
    axes[0].legend(frameon=False, fontsize=10.5, loc="lower left")
    fig.suptitle("Scattered losses are absorbed until the network shatters; a destroyed region hurts at once", fontsize=15, x=0.01, ha="left", color=INK)
    fig.text(0.01, 0.01, f"Measured in simulation (graph model, not physics) · 500 bots, range 0.18, 2-hop checks of 6 bits, "
             f"2 per bot\n{TRIALS} trials per point, seed {SEED} · band = 95% CI · dashed = percolation theory (Lorenz & Ziff 2001)", fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    fig.savefig(OUT / "07_random_losses.png", dpi=220, facecolor=PAPER)
    print(f"\nSaved {OUT / '07_random_losses.png'} and 07_random_losses.csv")

if __name__ == "__main__":
    main()