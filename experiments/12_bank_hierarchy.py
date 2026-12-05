import csv
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from swarm.banks import BANK_CHECKS, BANKS, build_banked_swarm
from swarm.repair import peel
from swarm.sim import destroy_region

OUT = ROOT / "results"
SEED, TRIALS = 453, 200
NB, SLOTS, GROUPS = BANKS, BANK_CHECKS, 5
DAMAGE = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
U, R, T_HIT, DAMAGE_B = 0.01, 25, 1000, 0.5
M_SWEEP = [1, 2, 5, 10, 20, 50, None]
from experiments.common import INK, MUTED, PAPER, ci95
COLORS = {"local": "#52514e", "banks": "#2a78d6", "extra": "#eb6834", "meta": "#1baf7a"}
MARKERS = {"local": "x", "banks": "o", "extra": "s", "meta": "^"}
LABELS = {"local": "Local checks only", "banks": "Memory banks (Exp. 10)", "extra": "Banks + 100 more bank checks (control)", "meta": "Banks + 100 meta-parities (banks check banks)"}

# Splits banks into groups whose members are far apart
def spread_groups(pos, banks):
    groups = [[] for _ in range(GROUPS)]
    for b in banks:
        open_ = [g for g in groups if len(g) < NB // GROUPS]
        best = max(open_, key=lambda g: min((np.linalg.norm(pos[b] - pos[o]) for o in g), default=np.inf))
        best.append(b)
    return groups

def setup(rng):
    sw, banks, codes = build_banked_swarm(rng)
    local = codes["A"]
    bank_checks = {(b, j): cov for (b, cov), j in zip(codes["C"][len(local):], [j for _ in banks for j in range(SLOTS)])}
    groups = spread_groups(sw.pos, banks)
    meta_holder = {(g, j): groups[(g + 1) % GROUPS][j % len(groups[0])] for g in range(GROUPS) for j in range(SLOTS)}
    extra = [(banks[i % NB], rng.choice(sw.cfg.n_bots, 6, replace=False)) for i in range(GROUPS * SLOTS)]
    return sw, banks, local, bank_checks, groups, meta_holder, extra

# Banks rotate their checks while data changes; returns when each check was made
def simulate_time(sw, banks, bank_checks, M, rng):
    order = [(b, j) for j in range(SLOTS) for b in banks]
    made = {k: 0 for k in order}; last = np.full(sw.cfg.n_bots, -1)
    meta_made = {(g, j): 0 for g in range(GROUPS) for j in range(SLOTS)}
    ptr, credit = 0, 0.0
    for t in range(1, T_HIT + 1):
        last[rng.random(sw.cfg.n_bots) < U] = t
        credit += R
        while credit >= 1:
            k = order[ptr]; bank_checks[k] = rng.choice(sw.cfg.n_bots, 6, replace=False); made[k] = t
            ptr = (ptr + 1) % len(order); credit -= 1
        if M and t % M == 0:
            for key in meta_made:
                meta_made[key] = t
    fresh = {k: bool((last[cov] <= made[k]).all()) for k, cov in bank_checks.items()}
    return made, fresh, meta_made

# Peels lost bits with local, bank and (by mode) meta-parity or extra checks
def decode(sw, alive, local, bank_checks, groups, meta_holder, extra, mode, rng, fresh=None, made=None, meta_made=None):
    n = sw.cfg.n_bots
    truth = rng.integers(0, 2, n)
    surv = sw.graph.subgraph(np.flatnonzero(alive))
    main = max(nx.connected_components(surv), key=len)
    in_main = np.zeros(n, bool); in_main[list(main)] = True
    ok = lambda k: fresh is None or fresh[k]
    checks = [(cov, int(truth[cov].sum() & 1)) for h, cov in local if in_main[h]]
    if mode in ("banks", "extra", "meta"):
        checks += [(cov, int(truth[cov].sum() & 1)) for (b, j), cov in bank_checks.items() if in_main[b] and ok((b, j))]
    if mode == "extra":
        checks += [(cov, int(truth[cov].sum() & 1)) for h, cov in extra if in_main[h]]
    rebuilt_banks = 0
    if mode == "meta":
        for g, members in enumerate(groups):
            dead = [b for b in members if not in_main[b]]
            if len(dead) != 1:
                continue
            rebuilt_banks += 1
            for j in range(SLOTS):
                if not in_main[meta_holder[(g, j)]]:
                    continue
                if meta_made is not None and meta_made[(g, j)] < max(made[(b, j)] for b in members):
                    continue
                k = (dead[0], j)
                if ok(k):
                    checks.append((bank_checks[k], int(truth[bank_checks[k]].sum() & 1)))
    known = in_main.copy()
    before = known.mean()
    peel(checks, truth, known)
    lost = 1 - before
    return (known.mean() - before) / lost if lost else 1.0, rebuilt_banks

def main():
    rng = np.random.default_rng(SEED)
    rows_a, rows_b = [], []
    resA = {(m, f): [] for m in LABELS for f in DAMAGE}
    two_dead = {f: [] for f in DAMAGE}
    resB = {M: dict(meta=[], banks=[]) for M in M_SWEEP}
    for _ in range(TRIALS):
        sw, banks, local, bank_checks, groups, meta_holder, extra = setup(rng)
        for f in DAMAGE:
            alive = destroy_region(sw, f, rng)
            two_dead[f].append(np.mean([sum(not alive[b] for b in g) >= 2 for g in groups]))
            state = rng.integers(1 << 32)
            for m in LABELS:
                resA[(m, f)].append(decode(sw, alive, local, bank_checks, groups, meta_holder, extra, m, np.random.default_rng(state))[0])
        for M in M_SWEEP:
            bc = dict(bank_checks)
            made, fresh, meta_made = simulate_time(sw, banks, bc, M, rng)
            alive = destroy_region(sw, DAMAGE_B, rng)
            state = rng.integers(1 << 32)
            for m in ("meta", "banks"):
                resB[M][m].append(decode(sw, alive, local, bc, groups, meta_holder, extra, m, np.random.default_rng(state), fresh, made, meta_made)[0])
    print("Part A, static data: lost data rebuilt")
    for f in DAMAGE:
        line = []
        for m in LABELS:
            v = np.array(resA[(m, f)])
            rows_a.append(dict(part="A", condition=m, damage=f, lost_data_rebuilt=v.mean(), ci95=ci95(v), groups_with_2plus_dead=np.mean(two_dead[f])))
            line.append(f"{m} {v.mean() * 100:5.1f}%")
        print(f"  {int(f * 100)}% region (groups with 2+ banks dead {np.mean(two_dead[f]) * 100:4.0f}%): " + "  ".join(line))
    print(f"Part B, data changing (U={U}), rotation {R}/round, {int(DAMAGE_B * 100)}% region: lost data rebuilt")
    for M in M_SWEEP:
        a, b = np.array(resB[M]["meta"]), np.array(resB[M]["banks"])
        rows_b.append(dict(part="B", meta_every=M or "never", meta=a.mean(), meta_ci95=ci95(a), banks_only=b.mean()))
        print(f"  metas exchanged every {str(M or 'never'):>5} rounds: banks+meta {a.mean() * 100:5.1f}%  vs banks only {b.mean() * 100:5.1f}%")
    OUT.mkdir(exist_ok=True)
    with open(OUT / "12_bank_hierarchy.csv", "w", newline="") as fh:
        keys = sorted({k for r in rows_a + rows_b for k in r})
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows_a + rows_b)
    plot(rows_a, rows_b)

def plot(rows_a, rows_b):
    fig, axes = plt.subplots(1, 2, figsize=(13.33, 5.8))
    ax = axes[0]
    for m, label in LABELS.items():
        sel = [r for r in rows_a if r["condition"] == m]
        x = np.array([r["damage"] for r in sel]) * 100
        y = np.array([r["lost_data_rebuilt"] for r in sel]) * 100; e = np.array([r["ci95"] for r in sel]) * 100
        ax.fill_between(x, y - e, y + e, color=COLORS[m], alpha=0.15, lw=0)
        ax.plot(x, y, marker=MARKERS[m], ms=8, lw=2.2, color=COLORS[m], label=label)
    ax.set_xlabel("Region destroyed (% of the swarm)", fontsize=12, color=MUTED)
    ax.set_title("Static data: rebuilding destroyed banks", fontsize=13, loc="left", color=INK)
    ax.legend(frameon=False, fontsize=10, loc="lower left")
    ax = axes[1]
    labels = [str(r["meta_every"]) for r in rows_b]; xpos = np.arange(len(labels))
    y = np.array([r["meta"] for r in rows_b]) * 100; e = np.array([r["meta_ci95"] for r in rows_b]) * 100
    ax.fill_between(xpos, y - e, y + e, color=COLORS["meta"], alpha=0.15, lw=0)
    ax.plot(xpos, y, marker="^", ms=8, lw=2.2, color=COLORS["meta"], label="Banks + meta-parities")
    ax.plot(xpos, [r["banks_only"] * 100 for r in rows_b], marker="o", ms=7, lw=2, color=COLORS["banks"], label="Banks only")
    ax.set_xticks(xpos, labels)
    ax.set_xlabel("Rounds between meta exchanges", fontsize=12, color=MUTED)
    ax.set_title(f"Changing data ({int(DAMAGE_B * 100)}% region, rotating {R}/round): exchange interval", fontsize=13, loc="left", color=INK)
    ax.legend(frameon=False, fontsize=10, loc="lower left")
    for ax in axes:
        ax.set_ylabel("Lost data rebuilt (%)", fontsize=12, color=MUTED)
        ax.set_ylim(0, 102); ax.grid(alpha=0.25); ax.set_axisbelow(True); ax.tick_params(labelsize=11, colors=MUTED)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_facecolor(PAPER)
    fig.suptitle("Banks checking banks works, but the same storage spent on plain bank checks works better", fontsize=15, x=0.01, ha="left", color=INK)
    fig.text(0.01, 0.01, f"Measured in simulation (graph model, not physics) · 500 bots, {NB} banks × {SLOTS} checks, "
             f"5 spread-out groups of 5, 1 meta-parity per group and slot (100 values) on another group's bank · "
             f"{TRIALS} trials, seed {SEED}\nband = 95% CI · stale checks and metas discarded (version numbers)", fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(OUT / "12_bank_hierarchy.png", dpi=220, facecolor=PAPER)
    print(f"Saved {OUT / '12_bank_hierarchy.png'}")

if __name__ == "__main__":
    main()