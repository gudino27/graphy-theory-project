import csv
import sys
from pathlib import Path
import matplotlib.pyplot as plt
plt.rcParams["mathtext.fontset"] = "cm"
import numpy as np
from qiskit import transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, pauli_error
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quantum.repetition import decode_counts, repetition_circuit

OUT = Path(__file__).resolve().parents[1] / "results"
OUT.mkdir(exist_ok=True)
SHOTS = 4000
SEED = 453


def ideal_check():
    sim = AerSimulator()
    print("3a. Ideal simulator, one injected error")
    print("    kind   logical  error on  syndrome  decoded correctly")
    for kind in ["bit", "phase"]:
        for logical in [0, 1]:
            for q in [None, 0, 1, 2]:
                counts = sim.run(repetition_circuit(logical, q, kind), shots=200, seed_simulator=SEED).result().get_counts()
                key = max(counts, key=counts.get)
                _, err = decode_counts(counts, logical)
                print(f"    {kind:6s} {logical:5d}    {str(q):8s}  {key.split()[1]:8s}  {err == 0}")

def noise_sweep():
    rates = np.linspace(0, 0.5, 11)
    single, coded = [], []
    for p in rates:
        noise = NoiseModel()
        noise.add_all_qubit_quantum_error(pauli_error([("X", p), ("I", 1 - p)]), ["id"])
        sim = AerSimulator(noise_model=noise)
        qc = transpile(repetition_circuit(0, channel=True), sim, optimization_level=0)
        counts = sim.run(qc, shots=SHOTS, seed_simulator=SEED).result().get_counts()
        s, c = decode_counts(counts, 0)
        single.append(s); coded.append(c)
    theory = 3 * rates**2 - 2 * rates**3

    with open(OUT / "03_noise_sweep.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["p", "unprotected", "encoded", "theory"])
        w.writerows(zip(rates, single, coded, theory))

    fig, ax = plt.subplots(figsize=(6, 4.3))
    ax.plot(rates, single, "s--", label="Unprotected qubit")
    ax.plot(rates, coded, "o-", label="3-qubit code (simulated)")
    ax.plot(rates, theory, ":", color="k", label=r"Theory $3p^2 - 2p^3$")
    ax.set(xlabel="Physical bit-flip probability p", ylabel="Logical error rate", title="Quantum repetition code (Qiskit Aer)")
    ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(OUT / "03_noise_sweep.png", dpi=150)
    print("\n3b. Noise sweep saved. The code helps while p < 0.5 "
          f"(e.g. p=0.1: unprotected {single[2]:.3f}, encoded {coded[2]:.3f}, theory {theory[2]:.3f})")


def fake_backend():
    try:
        from qiskit_ibm_runtime.fake_provider import FakeBrisbane
    except ImportError:
        print("\n3c. skipped: pip install qiskit-ibm-runtime")
        return
    backend = FakeBrisbane()
    sim = AerSimulator.from_backend(backend)
    print(f"\n3c. Fake backend with real noise data: {backend.name}")
    print("    injected error  logical bit  single-qubit err  corrected err")
    rows = []
    for q in [None, 0, 1, 2]:
        for logical in [0, 1]:
            qc = transpile(repetition_circuit(logical, q), backend, optimization_level=1, seed_transpiler=1)
            counts = sim.run(qc, shots=SHOTS, seed_simulator=SEED).result().get_counts()
            s, c = decode_counts(counts, logical)
            rows.append((q, logical, s, c))
            print(f"    {str(q):14s}  {logical:11d}  {s:16.3f}  {c:13.3f}")
    with open(OUT / "03_fake_backend.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["injected_error_qubit", "logical", "single_qubit_error", "corrected_error"])
        w.writerows(rows)

if __name__ == "__main__":
    ideal_check()
    noise_sweep()
    fake_backend()