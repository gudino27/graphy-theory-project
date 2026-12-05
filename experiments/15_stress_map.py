import csv
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from swarm.banks import build_banked_swarm, fresh_mask, regroup
from swarm.sim import destroy_region, recover

OUT = ROOT / "results"
SEED, TRIALS, RATE = 453, 200, 25
REGION = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
POWER = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
from experiments.common import INK, MUTED, PAPER

def main():
    rng = np.random.default_rng(SEED)
    grid = {(r, p): [] for r in REGION for p in POWER}
    local = {(r, p): [] for r in REGION for p in POWER}
    regrouped = {(r, p): [] for r in REGION for p in POWER}
    survived = {(r, p): [] for r in REGION for p in POWER}
    for _ in range(TRIALS):
        sw, _, codes = build_banked_swarm(rng)
        bank_checks = codes["C"][len(codes["A"]):]
        fresh, covers = fresh_mask(sw.cfg.n_bots, bank_checks, RATE, rng)
        usable = codes["A"] + [(h, cov) for (h, _), cov, ok in zip(bank_checks, covers, fresh) if ok]
        n = sw.cfg.n_bots
        for r in REGION:
            region_alive = destroy_region(sw, r, rng) if r else np.ones(n, bool)
            for p in POWER:
                alive = region_alive.copy()
                k = min(int(round(p * n)), alive.sum() - 1)
                if k > 0:
                    alive[rng.choice(np.flatnonzero(alive), k, replace=False)] = False
                state = rng.integers(1 << 32)
                res = recover(sw, usable, alive, np.random.default_rng(state))
                assert res["verified"]
                grid[(r, p)].append(res["known_after"])
                local[(r, p)].append(recover(sw, codes["A"], alive, np.random.default_rng(state))["known_after"])
                rg = recover(regroup(sw, alive), usable, alive, np.random.default_rng(state))
                assert rg["verified"] and rg["known_after"] >= alive.mean() - 1e-12
                regrouped[(r, p)].append(rg["known_after"]); survived[(r, p)].append(alive.mean())
    rows = [dict(region=r, power_loss=p, knowledge_banks=np.mean(grid[(r, p)]),
                 knowledge_local_only=np.mean(local[(r, p)]), knowledge_banks_regroup=np.mean(regrouped[(r, p)]),
                 bots_survived=np.mean(survived[(r, p)]), trials=TRIALS)
            for r in REGION for p in POWER]
    OUT.mkdir(exist_ok=True)
    with open(OUT / "15_stress_map.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    print("knowledge kept (%), memory banks rotating; rows = region destroyed, columns = random power loss")
    print("region\\power " + " ".join(f"{int(p * 100):5d}%" for p in POWER))
    for r in REGION:
        print(f"{int(r * 100):10d}%  " + " ".join(f"{np.mean(grid[(r, p)]) * 100:5.1f} " for p in POWER))
    print("with regrouping (cut-off pieces reconnect):")
    for r in REGION:
        print(f"{int(r * 100):10d}%  " + " ".join(f"{np.mean(regrouped[(r, p)]) * 100:5.1f} " for p in POWER))
    worst = min(np.mean(regrouped[k]) for k in regrouped)
    print(f"lowest cell with regrouping: {worst * 100:.1f}% (floor = share of bots that survived)")
    plot(grid, regrouped)

def plot(grid, regrouped):
    fig, axes = plt.subplots(1, 2, figsize=(13.33, 6.2))
    for ax, data, title in [(axes[0], grid, "Memory banks, main group only"), (axes[1], regrouped, "Memory banks + regrouping")]:
        M = np.array([[np.mean(data[(r, p)]) * 100 for p in POWER] for r in REGION])
        gone = np.array([[r + p >= 0.999 for p in POWER] for r in REGION])
        im = ax.imshow(np.ma.masked_where(gone, M), cmap="Blues", vmin=0, vmax=100, origin="lower", aspect="auto")
        ax.imshow(np.ma.masked_where(~gone, np.ones_like(M)), cmap="Greys", vmin=0, vmax=4, origin="lower", aspect="auto")
        for i in range(len(REGION)):
            for j in range(len(POWER)):
                ax.text(j, i, "all\nlost" if gone[i, j] else f"{M[i, j]:.0f}", ha="center", va="center",
                        fontsize=8 if gone[i, j] else 10, color=MUTED if gone[i, j] else ("white" if M[i, j] > 60 else INK))
        ax.set_xticks(range(len(POWER)), [f"{int(p * 100)}" for p in POWER])
        ax.set_yticks(range(len(REGION)), [f"{int(r * 100)}" for r in REGION])
        ax.set_xlabel("Random bots dying anywhere, e.g. power loss (% of swarm)", fontsize=11.5, color=MUTED)
        ax.set_ylabel("Region destroyed (% of swarm)", fontsize=11.5, color=MUTED)
        ax.set_title(title, fontsize=13, loc="left", color=INK)
        ax.tick_params(labelsize=10.5, colors=MUTED)
    cb = fig.colorbar(im, cax=fig.add_axes([0.925, 0.14, 0.015, 0.72]))
    cb.set_label("Swarm knowledge kept (%)", fontsize=11, color=MUTED)
    fig.suptitle("Regrouping keeps every survivor's data: knowledge never drops below the share that survived", fontsize=15, x=0.01, ha="left", color=INK)
    fig.text(0.01, 0.01, f"Measured in simulation (graph model, not physics) · 500 bots, data changing 1%/round, banks rotating "
             f"{RATE} checks/round · {TRIALS} trials per cell, seed {SEED}\n"
             "regrouping = each cut-off piece reconnects by one edge to the nearest main-group bot · every recovered bit verified", fontsize=8.5, color=MUTED)
    fig.subplots_adjust(left=0.06, right=0.905, bottom=0.16, top=0.86, wspace=0.22)
    fig.savefig(OUT / "15_stress_map.png", dpi=220, facecolor=PAPER)
    print(f"Saved {OUT / '15_stress_map.png'}")

if __name__ == "__main__":
    main()