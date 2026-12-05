import csv
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from expander.codes import (damage_checks, decode_trial, local_tanner_graph,random_tanner_graph, second_singular_value,vertex_expansion)

OUT = Path(__file__).resolve().parents[1] / "results"
OUT.mkdir(exist_ok=True)
N, C, D = 1000, 5, 10
TRIALS = 200
ERROR_RATES = np.round(np.arange(0.0, 0.081, 0.005), 3)
rng = np.random.default_rng(453)

# Fraction of trials decoded exactly at each error rate
def success_curve(g, rates):
    return [np.mean([decode_trial(g, p, rng) for _ in range(TRIALS)]) for p in rates]

def main():
    expander = random_tanner_graph(N, C, D, rng)
    local = local_tanner_graph(N, C, D)

    print("Graph properties")
    for name, g in [("random expander", expander), ("local control", local)]:
        l2, l1 = second_singular_value(g)
        scattered = vertex_expansion(g, size=20, trials=200, rng=rng)
        cluster = vertex_expansion(g, size=20, trials=200, rng=rng, clustered=True)
        print(f"  {name:16s} lambda2/lambda1 = {l2 / l1:.3f}   expansion of 20 bits: "
              f"scattered {scattered:.3f}, clustered {cluster:.3f}")
    print(f"  Ramanujan bound lambda2/lambda1 = {(np.sqrt(C - 1) + np.sqrt(D - 1)) / np.sqrt(C * D):.3f}")
    exp_curve = success_curve(expander, ERROR_RATES)
    loc_curve = success_curve(local, ERROR_RATES)
    defect_levels = [0.0, 0.1, 0.2, 0.3]
    defect_curves = {f: success_curve(damage_checks(expander, f, rng), ERROR_RATES)
                     for f in defect_levels}

    with open(OUT / "01_flip_decoder.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["error_rate", "expander", "local"] + [f"defects_{f}" for f in defect_levels])
        for i, p in enumerate(ERROR_RATES):
            w.writerow([p, exp_curve[i], loc_curve[i]] + [defect_curves[f][i] for f in defect_levels])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    ax.plot(ERROR_RATES * 100, exp_curve, "o-", label="Random expander")
    ax.plot(ERROR_RATES * 100, loc_curve, "s--", label="Local graph (same degrees)")
    ax.set(xlabel="Bit error rate (%)", ylabel="Decoding success rate",
           title=f"Flip decoder, n={N}, ({C},{D}) Tanner graphs")
    ax.grid(alpha=0.3); ax.legend()

    ax = axes[1]
    for f in defect_levels:
        ax.plot(ERROR_RATES * 100, defect_curves[f], "o-", label=f"{int(f * 100)}% checks dead")
    ax.set(xlabel="Bit error rate (%)", ylabel="Decoding success rate",
           title="Expander code with manufacturing defects")
    ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "01_flip_decoder.png", dpi=150)

    def threshold(curve):
        ok = [p for p, s in zip(ERROR_RATES, curve) if s >= 0.9]
        return max(ok) if ok else 0.0
    print("\nHighest error rate with >=90% success")
    print(f"  expander: {threshold(exp_curve) * 100:.1f}%   local: {threshold(loc_curve) * 100:.1f}%")
    for f in defect_levels:
        print(f"  {int(f * 100):2d}% dead checks: {threshold(defect_curves[f]) * 100:.1f}%")

if __name__ == "__main__":
    main()