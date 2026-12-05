import csv
import sys
from pathlib import Path
import matplotlib.pyplot as plt
plt.rcParams["mathtext.fontset"] = "cm"
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from swarm.banks import BANK_CHECKS, BANKS, build_banked_swarm, fresh_mask
from swarm.sim import destroy_region, recover

OUT = ROOT / "results"
SEED, TRIALS = 453, 200
U = 0.01
RATES = [0, 1, 2, 5, 10, 25, 50, 100, 250, 500]
DAMAGE, T_HIT = 0.3, 1000
from experiments.common import INK, MUTED, PAPER, ci95

# Expected fresh fraction (1 - q^T) / (T (1 - q)) for R refreshes per round
def fresh_theory(R, n_checks):
    if R == 0:
        return (1 - U) ** (6 * T_HIT)
    T, q = n_checks / R, (1 - U) ** 6
    return (1 - q ** T) / (T * (1 - q))

def main():
    rng = np.random.default_rng(SEED)
    rows = {R: dict(fresh=[], rebuilt=[]) for R in RATES}
    base_A, base_B = [], []
    for _ in range(TRIALS):
        sw, _, codes = build_banked_swarm(rng)
        n_local = len(codes["A"])
        bank_checks = codes["C"][n_local:]
        alive = destroy_region(sw, DAMAGE, rng)
        state = rng.integers(1 << 32)
        for name, store in (("A", base_A), ("B", base_B)):
            r = recover(sw, codes[name], alive, np.random.default_rng(state))
            store.append((r["known_after"] - r["known_before"]) / (1 - r["known_before"]))
        for R in RATES:
            fresh, covers = fresh_mask(sw.cfg.n_bots, bank_checks, R, rng, U, T_HIT)
            usable = codes["A"] + [(h, cov) for (h, _), cov, ok in zip(bank_checks, covers, fresh) if ok]
            r = recover(sw, usable, alive, np.random.default_rng(state))
            assert r["verified"]
            rows[R]["fresh"].append(fresh.mean())
            rows[R]["rebuilt"].append((r["known_after"] - r["known_before"]) / (1 - r["known_before"]))
    n_bank = BANKS * BANK_CHECKS
    out = []
    print(f"bit change rate U={U}/round; hit = {int(DAMAGE * 100)}% region after {T_HIT} rounds; "
          f"baselines: local only {np.mean(base_A) * 100:.1f}%, +500 local {np.mean(base_B) * 100:.1f}%")
    for R in RATES:
        f, b = np.array(rows[R]["fresh"]), np.array(rows[R]["rebuilt"])
        out.append(dict(refresh_per_round=R, full_rotation_rounds=n_bank / R if R else float("inf"),
                        fresh_measured=f.mean(), fresh_theory=fresh_theory(R, n_bank),
                        lost_data_rebuilt=b.mean(), ci95=ci95(b),
                        baseline_local=np.mean(base_A), baseline_local_plus500=np.mean(base_B), trials=TRIALS))
        o = out[-1]
        print(f"R={R:3d}/round (full rotation every {o['full_rotation_rounds']:6.0f} rounds): fresh "
              f"{o['fresh_measured'] * 100:5.1f}% (theory {o['fresh_theory'] * 100:5.1f}%) -> lost data rebuilt "
              f"{o['lost_data_rebuilt'] * 100:5.1f}%")
    OUT.mkdir(exist_ok=True)
    with open(OUT / "11_bank_rotation.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=out[0].keys())
        w.writeheader(); w.writerows(out)
    plot(out, n_bank)

def plot(out, n_bank):
    xs = [o["refresh_per_round"] for o in out]
    xpos = np.arange(len(xs))
    fig, axes = plt.subplots(1, 2, figsize=(13.33, 5.6))
    ax = axes[0]
    ax.plot(xpos, [o["fresh_theory"] * 100 for o in out], color=INK, ls="--", lw=1.6, label=r"Theory $\frac{1-q^T}{T\,(1-q)}$")
    ax.plot(xpos, [o["fresh_measured"] * 100 for o in out], "o", ms=9, color="#2a78d6", label="Measured")
    ax.set_ylabel("Bank checks still valid (%)", fontsize=12, color=MUTED)
    ax.set_title("How fresh the banks stay", fontsize=13, loc="left", color=INK)
    ax = axes[1]
    y = np.array([o["lost_data_rebuilt"] for o in out]) * 100; e = np.array([o["ci95"] for o in out]) * 100
    ax.fill_between(xpos, y - e, y + e, color="#2a78d6", alpha=0.15, lw=0)
    ax.plot(xpos, y, "o-", ms=8, lw=2.2, color="#2a78d6", label="Memory banks, rotating")
    ax.axhline(out[0]["baseline_local_plus500"] * 100, color="#eb6834", ls="-", lw=2, label="+500 local checks (control)")
    ax.axhline(out[0]["baseline_local"] * 100, color=MUTED, ls=":", lw=2, label="Local checks only")
    ax.set_ylabel(f"Lost data rebuilt after a {int(DAMAGE * 100)}% region loss (%)", fontsize=12, color=MUTED)
    ax.set_title("What rotation buys", fontsize=13, loc="left", color=INK)
    for ax in axes:
        ax.set_xticks(xpos, [str(x) for x in xs])
        ax.set_xlabel("Bank checks refreshed per round (all 25 banks together)", fontsize=12, color=MUTED)
        ax.set_ylim(0, 102); ax.grid(alpha=0.25); ax.set_axisbelow(True)
        ax.tick_params(labelsize=11, colors=MUTED)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_facecolor(PAPER)
        ax.legend(frameon=False, fontsize=10.5, loc="lower right")
    fig.suptitle("Data keeps changing: banks must keep rotating, or their checks go stale and are useless", fontsize=15, x=0.01, ha="left", color=INK)
    fig.text(0.01, 0.01, f"Measured in simulation (graph model, not physics) · each bit changes with prob. {U}/round · "
             f"{n_bank} bank checks, round-robin refresh, stale checks discarded (version numbers) · hit after {T_HIT} rounds\n"
             f"{TRIALS} trials, seed {SEED} · band = 95% CI · dashed = theory, $q = (1-{U})^6$, $T = {n_bank}/R$", fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(OUT / "11_bank_rotation.png", dpi=220, facecolor=PAPER)
    print(f"Saved {OUT / '11_bank_rotation.png'}")

if __name__ == "__main__":
    main()