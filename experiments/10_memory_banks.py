import csv
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from swarm.banks import BANK_CHECKS, BANKS, build_banked_swarm
from swarm.sim import destroy_region, recover

OUT = ROOT / "results"
SEED, TRIALS = 453, 200
DAMAGE = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
CONDS = [("A", "Local checks only (1000)"), ("B", "+500 local checks (control)"), ("C", "+500 checks on 25 memory banks")]
COLORS = {"A": "#52514e", "B": "#eb6834", "C": "#2a78d6"}
MARKERS = {"A": "x", "B": "s", "C": "o"}
from experiments.common import INK, MUTED, PAPER, ci95

def main():
    rng = np.random.default_rng(SEED)
    res = {(c, f): [] for c, _ in CONDS for f in DAMAGE}
    banks_lost = {f: [] for f in DAMAGE}
    for _ in range(TRIALS):
        sw, banks, codes = build_banked_swarm(rng)
        for f in DAMAGE:
            alive = destroy_region(sw, f, rng)
            banks_lost[f].append(np.mean(~alive[banks]))
            state = rng.integers(1 << 32)
            for c, _ in CONDS:
                r = recover(sw, codes[c], alive, np.random.default_rng(state))
                assert r["verified"]
                lost = 1 - r["known_before"]
                res[(c, f)].append((r["known_after"], (r["known_after"] - r["known_before"]) / lost if lost else 1))
    rows = []
    for f in DAMAGE:
        for c, label in CONDS:
            kept, rebuilt = map(np.array, zip(*res[(c, f)]))
            rows.append(dict(condition=c, label=label, damage=f, knowledge_kept=kept.mean(),
                             lost_data_rebuilt=rebuilt.mean(), ci95=ci95(rebuilt),
                             banks_destroyed=np.mean(banks_lost[f]), trials=TRIALS))
        print(f"{int(f * 100):2d}% region destroyed (banks lost {np.mean(banks_lost[f]) * 100:4.1f}%): lost data rebuilt " +
              "  ".join(f"{c} {r['lost_data_rebuilt'] * 100:5.1f}%" for c, r in zip("ABC", rows[-3:])) +
              " | knowledge kept " + "  ".join(f"{c} {r['knowledge_kept'] * 100:5.1f}%" for c, r in zip("ABC", rows[-3:])))
    OUT.mkdir(exist_ok=True)
    with open(OUT / "10_memory_banks.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=rows[0].keys())
        w.writeheader(); w.writerows(rows)
    plot(rows)

def plot(rows):
    fig, ax = plt.subplots(figsize=(11, 6.19))
    for c, label in CONDS:
        sel = [r for r in rows if r["condition"] == c]
        x = np.array([r["damage"] for r in sel]) * 100
        y = np.array([r["lost_data_rebuilt"] for r in sel]) * 100
        e = np.array([r["ci95"] for r in sel]) * 100
        ax.fill_between(x, y - e, y + e, color=COLORS[c], alpha=0.15, lw=0)
        ax.plot(x, y, marker=MARKERS[c], ms=8, lw=2.2, color=COLORS[c], label=label)
    ax.set_xlabel("Region destroyed (% of the swarm)", fontsize=13, color=MUTED)
    ax.set_ylabel("Lost data rebuilt (%)", fontsize=13, color=MUTED)
    ax.set_ylim(0, 102); ax.set_xticks([r * 100 for r in DAMAGE])
    ax.grid(alpha=0.25); ax.set_axisbelow(True); ax.tick_params(labelsize=12, colors=MUTED)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_facecolor(PAPER)
    ax.legend(frameon=False, fontsize=12, loc="lower left")
    ax.set_title("Same extra storage, placed far away: memory banks rebuild what a region loses", fontsize=15, loc="left", color=INK)
    fig.text(0.01, 0.01, f"Measured in simulation (graph model, not physics) · 500 bots, range 0.18, {BANKS} banks with "
             f"a long-range backbone, {BANK_CHECKS} checks each over 6 bits anywhere · {TRIALS} trials, seed {SEED}\n"
             "lost data rebuilt = share of the destroyed bots' bits recovered by peeling (every bit verified) · "
             "band = 95% CI", fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(OUT / "10_memory_banks.png", dpi=220, facecolor=PAPER)
    print(f"Saved {OUT / '10_memory_banks.png'}")

if __name__ == "__main__":
    main()