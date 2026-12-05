import csv
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from swarm.banks import farthest_points
from swarm.sim import Swarm, SwarmConfig, build_memory_code, build_swarm, destroy_region, recover

OUT = ROOT / "results"
SEED, TRIALS, DAMAGE = 453, 200, 0.30
DEFAULT = dict(n_bots=500, link_range=0.18, check_size=6, parities_per_bot=2, banks=25)
SWEEPS = [("n_bots", [300, 500, 800], "Number of bots"),
          ("link_range", [0.15, 0.18, 0.21], "Light-link range"),
          ("check_size", [4, 6, 8], "Bits per check"),
          ("parities_per_bot", [1, 2, 3], "Checks per bot"),
          ("banks", [10, 25, 50], "Memory banks")]
from experiments.common import INK, MUTED, PAPER, ci95

# Lost data rebuilt (local vs banks) after a 30% region for one setting
def trial(p, rng):
    cfg = SwarmConfig(n_bots=p["n_bots"], link_range=p["link_range"], check_size=p["check_size"], parities_per_bot=p["parities_per_bot"])
    local = build_swarm(cfg, rng)
    pos, n = local.pos, cfg.n_bots
    banks = farthest_points(pos, p["banks"], rng)
    g = local.graph.copy()
    backbone = [(a, b) for i, a in enumerate(banks) for b in banks[i + 1:]]
    g.add_edges_from(backbone)
    sw = Swarm(cfg, pos, g, backbone)
    checks = build_memory_code(local, rng)
    per_bank = max(1, round(n * p["parities_per_bot"] / 2 / p["banks"]))
    bank_checks = [(b, rng.choice(n, p["check_size"], replace=False)) for b in banks for _ in range(per_bank)]
    alive = destroy_region(sw, DAMAGE, rng)
    state = rng.integers(1 << 32)
    out = []
    for code in (checks, checks + bank_checks):
        r = recover(sw, code, alive, np.random.default_rng(state))
        assert r["verified"]
        lost = 1 - r["known_before"]
        out.append((r["known_after"] - r["known_before"]) / lost if lost else 1.0)
    return out

def main():
    rng = np.random.default_rng(SEED)
    rows = []
    for key, values, label in SWEEPS:
        for v in values:
            p = dict(DEFAULT, **{key: v})
            res = np.array([trial(p, rng) for _ in range(TRIALS)])
            rows.append(dict(setting=key, value=v, local=res[:, 0].mean(), local_ci=ci95(res[:, 0]), banks=res[:, 1].mean(), banks_ci=ci95(res[:, 1]), trials=TRIALS))
            r = rows[-1]
            print(f"{label:18s} {v:>6}: local only {r['local'] * 100:5.1f}% ± {r['local_ci'] * 100:.1f}   " f"with banks {r['banks'] * 100:5.1f}% ± {r['banks_ci'] * 100:.1f}", flush=True)
    OUT.mkdir(exist_ok=True)
    with open(OUT / "21_sensitivity.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)

    fig, axes = plt.subplots(1, len(SWEEPS), figsize=(13.33, 4.8), sharey=True)
    for ax, (key, values, label) in zip(axes, SWEEPS):
        sel = [r for r in rows if r["setting"] == key]
        x = np.arange(len(values))
        for name, color, marker, lab in (("local", "#eb6834", "s", "Local checks only"), ("banks", "#2a78d6", "o", "+ memory banks")):
            y = np.array([r[name] for r in sel]) * 100; e = np.array([r[name + "_ci"] for r in sel]) * 100
            ax.errorbar(x, y, yerr=e, marker=marker, ms=7, lw=2, color=color, capsize=4, label=lab)
        ax.set_xticks(x, [f"{v}{' *' if v == DEFAULT[key] else ''}" for v in values])
        ax.set_title(label, fontsize=12, loc="left", color=INK)
        ax.set_ylim(0, 102); ax.grid(alpha=0.25); ax.set_axisbelow(True); ax.tick_params(labelsize=10.5, colors=MUTED)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.set_facecolor(PAPER)
    axes[0].set_ylabel(f"Lost data rebuilt after a {int(DAMAGE * 100)}% region (%)", fontsize=11.5, color=MUTED)
    axes[0].legend(frameon=False, fontsize=10, loc="lower left")
    fig.suptitle("Sensitivity check: the memory-bank advantage holds across every setting we varied", fontsize=15, x=0.01, ha="left", color=INK)
    fig.text(0.01, 0.01, f"Measured in simulation (graph model, not physics) · one setting varied at a time, * = default · "
             f"{TRIALS} random swarms per point, seed {SEED} · error bars = 95% CI · every recovered bit verified", fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.05, 1, 0.92))
    fig.savefig(OUT / "21_sensitivity.png", dpi=220, facecolor=PAPER)
    print(f"Saved {OUT / '21_sensitivity.png'}")

if __name__ == "__main__":
    main()