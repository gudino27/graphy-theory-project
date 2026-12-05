import csv
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.common import PAPER, wilson
RES = ROOT / "results"
SHOTS_PER_CIRCUIT = 4000
UNPROTECTED, CODED = "#eb6834", "#2a78d6"

SOURCES = [
    ("04_fake_brisbane.csv", "Brisbane\nEagle r3 (older)\nsimulated"),
    ("04_fake_torino.csv", "Torino\nHeron r1\nsimulated"),
    ("04_fake_fez.csv", "Fez\nHeron r2 (newest)\nsimulated"),
]

# Bare-qubit and coded error (with intervals) from runs with no injected error
def no_error_rates(path):
    all_rows = list(csv.DictReader(open(path)))
    rows = [r for r in all_rows if r["injected_error_qubit"] in ("None", "")]
    bare = [r for r in all_rows if r["injected_error_qubit"] == "bare"]
    if not bare:
        sys.exit(f"{path.name} has no bare-qubit rows: rerun 04_ibm_hardware.py to regenerate it")
    n = SHOTS_PER_CIRCUIT * len(rows)
    single = np.mean([float(r["single_qubit_error"]) for r in bare])
    coded = np.mean([float(r["corrected_error"]) for r in rows])
    return single, coded, n, SHOTS_PER_CIRCUIT * len(bare), rows[0]["backend"]

def main():
    entries = [(RES / f, lab) for f, lab in SOURCES]
    entries += [(p, f"{p.stem.removeprefix('04_livesim_')}\nlive calibration\nsimulated")
                for p in sorted(RES.glob("04_livesim_*.csv")) if not p.stem.endswith("_together") and "_decay" not in p.stem]
    entries += [(RES / "04_ibm_hardware.csv", ""), (RES / "04_ibm_hardware_together.csv", "\nall measured at once")]
    entries = [(p, lab) for p, lab in entries if p.exists()]
    if not entries:
        sys.exit("No results/04_*.csv found. Run: python experiments/04_ibm_hardware.py --fake fez")

    labels, s_vals, c_vals, s_ci, c_ci = [], [], [], [], []
    print("chip                       bare qubit    with code   ratio   shots (coded)")
    for path, lab in entries:
        s, c, n, n_bare, backend = no_error_rates(path)
        labels.append(f"{backend}\nREAL CHIP{lab}" if "ibm_hardware" in path.name else lab)
        s_vals.append(s); c_vals.append(c)
        s_ci.append(wilson(s, n_bare)); c_ci.append(wilson(c, n))
        print(f"{backend[:26]:26s} {s:11.4f} {c:11.4f} {s / max(c, 1e-9):7.1f}x {n:7d}")

    x = np.arange(len(labels)); w = 0.36
    fig, ax = plt.subplots(figsize=(13.33, 7.5))
    for off, vals, ci, color, name, hatch in [
            (-w / 2, s_vals, s_ci, UNPROTECTED, "Bare qubit (no code)", "//"),
            (w / 2, c_vals, c_ci, CODED, "3-qubit code", None)]:
        err = np.array([[v - lo for v, (lo, hi) in zip(vals, ci)], [hi - v for v, (lo, hi) in zip(vals, ci)]])
        bars = ax.bar(x + off, vals, w * 0.94, color=color, hatch=hatch, edgecolor="white", linewidth=0, label=name, yerr=err, capsize=4, error_kw={"lw": 1.2, "ecolor": "#52514e"})
        for b, v, (lo, hi) in zip(bars, vals, ci):
            ax.text(b.get_x() + b.get_width() / 2, hi + 0.0012, f"{100 * v:.1f}%", ha="center", va="bottom", fontsize=12, color="#0b0b0b")

    ax.set_xticks(x, labels, fontsize=11)
    ax.set_ylabel("Logical error rate (no injected error)", fontsize=13, color="#52514e")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{100 * v:.1f}%"))
    ax.tick_params(axis="y", labelsize=12, colors="#52514e")
    ax.set_ylim(0, max(hi for _, hi in s_ci + c_ci) * 1.25)
    ax.grid(axis="y", alpha=0.25); ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title("Does the 3-qubit code beat a bare qubit on each chip?", fontsize=15, loc="left", color="#0b0b0b")
    ax.legend(frameon=False, fontsize=12, loc="upper left", bbox_to_anchor=(0.3, 1.0))
    real = any("ibm_hardware" in p.name for p, _ in entries)
    fig.text(0.01, 0.01, ("Simulated with IBM calibration data" + (" + REAL CHIP runs (measured)" if real else "")) + " · 4000 shots per circuit, logical 0 & 1 pooled\n"
             "bare qubit = the code's own 3 physical qubits, prepared and measured · seed 453 · 95% Wilson intervals", fontsize=8.5, color="#52514e")
    ax.set_facecolor(PAPER)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    out = RES / "05_hardware_comparison.png"
    fig.savefig(out, dpi=220, facecolor=PAPER)
    print(f"\nSaved {out}")

if __name__ == "__main__":
    main()