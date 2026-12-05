import csv
import sys
from collections import Counter
from pathlib import Path
import matplotlib.pyplot as plt
plt.rcParams["mathtext.fontset"] = "cm"
import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, transpile
from qiskit_aer import AerSimulator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "results"
SEED, N = 453, 20000
FRACTIONS = [0.0, 0.1, 0.25, 0.44, 0.5, 0.75, 1.0]
THRESHOLD = 0.11
SHOTS_HW = 2000
from experiments.common import INK, MUTED, PAPER

def circuit(bit, a_basis, eve, e_basis, b_basis):
    q = QuantumRegister(1, "q"); e = ClassicalRegister(1, "eve"); b = ClassicalRegister(1, "bob")
    qc = QuantumCircuit(q, e, b)
    if bit:
        qc.x(0)
    if a_basis:
        qc.h(0)
    if eve:
        if e_basis:
            qc.h(0)
        qc.measure(0, e[0])
        if e_basis:
            qc.h(0)
    if b_basis:
        qc.h(0)
    qc.measure(0, b[0])
    return qc

# Simulated BB84 error rate when Eve intercepts a fraction f of the qubits
def run(f, sim, rng):
    bits, ab, bb, eb = (rng.integers(0, 2, N) for _ in range(4))
    ev = rng.random(N) < f
    combos = Counter(zip(bits, ab, ev, eb * ev, bb))
    keys = list(combos)
    circs = transpile([circuit(*k) for k in keys], sim, optimization_level=0, seed_transpiler=1)
    errors = sifted = 0
    for i, k in enumerate(keys):
        if k[1] != k[4]:
            continue
        res = sim.run(circs[i], shots=int(combos[k]), seed_simulator=SEED + i).result().get_counts()
        for key, c in res.items():
            bob = int(key.split(" ")[0])
            errors += c * (bob != k[0]); sifted += c
    return errors / sifted, sifted

def main():
    from qiskit_ibm_runtime.fake_provider import FakeFez
    rng = np.random.default_rng(SEED)
    sims = {"ideal": AerSimulator(), "fez": AerSimulator.from_backend(FakeFez())}
    rows = []
    for f in FRACTIONS:
        r = dict(eve_fraction=f, theory=f / 4)
        for name, sim in sims.items():
            q, n = run(f, sim, rng)
            r[f"qber_{name}"] = q; r[f"sifted_{name}"] = n
            r[f"ci95_{name}"] = 1.96 * np.sqrt(q * (1 - q) / n)
        rows.append(r)
        print(f"Eve reads {f * 100:3.0f}%: QBER ideal {r['qber_ideal'] * 100:5.2f}%  IBM-Fez noise {r['qber_fez'] * 100:5.2f}%  "
              f"(theory {f * 25:5.2f}%) -> {'ABORT' if r['qber_fez'] > THRESHOLD else 'key accepted'}  "
              f"[sifted {r['sifted_ideal']} bits]")
    OUT.mkdir(exist_ok=True)
    with open(OUT / "14_bb84.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)

    fig, ax = plt.subplots(figsize=(11, 6.19))
    x = np.array(FRACTIONS) * 100
    ax.plot(x, [r["theory"] * 100 for r in rows], ls="--", lw=1.6, color=INK, label=r"Theory: QBER $= f/4$")
    ax.errorbar(x, [r["qber_ideal"] * 100 for r in rows], yerr=[r["ci95_ideal"] * 100 for r in rows], fmt="o", ms=8, color="#2a78d6", capsize=3, label="Simulated, ideal qubits")
    ax.errorbar(x, [r["qber_fez"] * 100 for r in rows], yerr=[r["ci95_fez"] * 100 for r in rows], fmt="s", ms=8, color="#eb6834", capsize=3, label="Simulated with IBM Fez's noise")
    hw_csv = OUT / "18_bb84_hardware.csv"
    if hw_csv.exists():
        rows_hw = list(csv.DictReader(open(hw_csv)))
        for eve, xv in ((0, 0.0), (1, 100.0)):
            q = np.mean([float(r["qber"]) for r in rows_hw if int(r["eve"]) == eve])
            n = SHOTS_HW * sum(int(r["eve"]) == eve for r in rows_hw)
            ax.errorbar([xv], [q * 100], yerr=[1.96 * np.sqrt(q * (1 - q) / n) * 100], fmt="D", ms=11, color="#1baf7a",
                        mec=INK, capsize=4, label=f"REAL CHIP: {rows_hw[0]['backend']}" if eve == 0 else None)
    ax.axhline(THRESHOLD * 100, color="#b42318", lw=2)
    ax.text(1, THRESHOLD * 100 + 0.6, "11% security limit: above this, throw the key away", fontsize=11, color="#b42318")
    ax.set_xlabel("Share of qubits the eavesdropper intercepts (%)", fontsize=13, color=MUTED)
    ax.set_ylabel("Error rate in the compared bits, QBER (%)", fontsize=13, color=MUTED)
    ax.set_ylim(0, 30); ax.grid(alpha=0.25); ax.set_axisbelow(True); ax.tick_params(labelsize=12, colors=MUTED)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_facecolor(PAPER)
    ax.legend(frameon=False, fontsize=11.5, loc="upper left")
    ax.set_title("No-cloning in action: an eavesdropper on the quantum channel always leaves errors", fontsize=14.5, loc="left", color=INK)
    fig.text(0.01, 0.01, f"BB84, intercept-resend attack · {N} qubits per point (about half survive sifting) · Qiskit Aer, "
             f"seed {SEED} · error bars = 95% CI\nproven: $f/4$ and the 11% limit (Shor & Preskill 2000); measured: simulation + real chip (Exp. 18, 2000 shots per circuit, job dbmo7cu74qds73dsmv3g)", fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(OUT / "14_bb84.png", dpi=220, facecolor=PAPER)
    print(f"Saved {OUT / '14_bb84.png'}")

if __name__ == "__main__":
    main()