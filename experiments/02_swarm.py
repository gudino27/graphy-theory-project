import csv
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.common import ci95
from swarm.sim import (SwarmConfig, build_memory_code, build_swarm,consensus_rounds, destroy_region, recover, spectral_gap)

OUT = Path(__file__).resolve().parents[1] / "results"
OUT.mkdir(exist_ok=True)
LONG_LINKS = [0, 10, 25, 50, 100, 200, 400]
DAMAGE = [0.10, 0.20, 0.30]
TRIALS = 200
SURVIVE = 0.99
rng = np.random.default_rng(453)

def main():
    rows = []
    for L in LONG_LINKS:
        cfg = SwarmConfig(long_links=L)
        gaps, rounds = [], []
        per_damage = {f: [] for f in DAMAGE}
        for t in range(TRIALS):
            sw = build_swarm(cfg, rng)
            if t < 10:
                gaps.append(spectral_gap(sw.graph))
                rounds.append(consensus_rounds(sw.graph, rng))
            checks = build_memory_code(sw, rng)
            for f in DAMAGE:
                r = recover(sw, checks, destroy_region(sw, f, rng), rng)
                assert r["verified"], "decoder produced a wrong bit"
                lost = 1 - r["known_before"]
                per_damage[f].append({
                    "kept": r["known_after"],"recovered_share": (r["known_after"] - r["known_before"]) / lost if lost else 1.0,
                })
        for f in DAMAGE:
            res = per_damage[f]
            rows.append({
                "long_links": L, "damage": f,
                "knowledge_kept": np.mean([x["kept"] for x in res]),
                "lost_knowledge_recovered": np.mean([x["recovered_share"] for x in res]),
                "ci95_recovered": ci95([x["recovered_share"] for x in res]),
                "survival_rate": np.mean([x["kept"] >= SURVIVE for x in res]),
                "spectral_gap": np.mean(gaps), "consensus_rounds": np.mean(rounds),
            })
        print(f"long links {L:4d}: spectral gap {np.mean(gaps):.4f}, "
              f"consensus {np.mean(rounds):6.1f} rounds | " +
              "  ".join(f"{int(f * 100)}% dmg -> {np.mean([x['recovered_share'] for x in per_damage[f]]) * 100:5.1f}% recovered" for f in DAMAGE))

    with open(OUT / "02_swarm.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=rows[0].keys())
        w.writeheader(); w.writerows(rows)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    by = lambda f, key: [r[key] for r in rows if r["damage"] == f]

    ax = axes[0]
    for f in DAMAGE:
        y, e = np.array(by(f, "lost_knowledge_recovered")) * 100, np.array(by(f, "ci95_recovered")) * 100
        line, = ax.plot(LONG_LINKS, y, "o-", label=f"{int(f * 100)}% of swarm destroyed")
        ax.fill_between(LONG_LINKS, y - e, y + e, color=line.get_color(), alpha=0.2, lw=0)
    ax.set(xlabel="Random long-range links", ylabel="Lost knowledge recovered (%)",
           title=f"Recovery after regional damage ({TRIALS} swarms, band = 95% CI)", ylim=(0, 102))
    ax.grid(alpha=0.3); ax.legend()

    ax = axes[1]
    for f in DAMAGE:
        ax.plot(LONG_LINKS, np.array(by(f, "survival_rate")) * 100, "o-",
                label=f"{int(f * 100)}% destroyed")
    ax.set(xlabel="Random long-range links", ylabel=f"Runs keeping >= {int(SURVIVE * 100)}% (%)",
           title="Swarm survival rate", ylim=(-2, 102))
    ax.grid(alpha=0.3); ax.legend()

    ax = axes[2]
    g = by(DAMAGE[0], "spectral_gap"); c = by(DAMAGE[0], "consensus_rounds")
    ax.plot(LONG_LINKS, g, "o-", color="C0", label="Spectral gap")
    ax.set(xlabel="Random long-range links", ylabel="Spectral gap (higher = better expander)", title="Expansion and hive-mind agreement")
    ax2 = ax.twinx()
    ax2.plot(LONG_LINKS, c, "s--", color="C3", label="Rounds to agree")
    ax2.set_ylabel("Consensus rounds (lower = faster)")
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [l.get_label() for l in lines], loc="center right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "02_swarm.png", dpi=150)

    sw = build_swarm(SwarmConfig(long_links=50), rng)
    alive = destroy_region(sw, 0.2, rng)
    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(projection="3d")
    for i, j in sw.graph.edges:
        if (i, j) in sw.long_edges or (j, i) in sw.long_edges:
            continue
        ax.plot(*sw.pos[[i, j]].T, color="0.8", lw=0.3)
    for i, j in sw.long_edges:
        ax.plot(*sw.pos[[i, j]].T, color="C1", lw=1.0)
    ax.scatter(*sw.pos[alive].T, s=8, color="C0", label="Surviving bots")
    ax.scatter(*sw.pos[~alive].T, s=8, color="C3", label="Destroyed region")
    ax.plot([], [], color="C1", label="Long-range links")
    ax.set_title("Swarm: light links + 50 long-range links, 20% destroyed")
    ax.legend(loc="upper left"); ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(OUT / "02_swarm_picture.png", dpi=150)

    print("\nFewest long links for >=90% of runs to keep 99% of knowledge:")
    for f in DAMAGE:
        ok = [r["long_links"] for r in rows if r["damage"] == f and r["survival_rate"] >= 0.9]
        print(f"  {int(f * 100)}% destroyed: {min(ok) if ok else 'more than ' + str(LONG_LINKS[-1])}")

if __name__ == "__main__":
    main()