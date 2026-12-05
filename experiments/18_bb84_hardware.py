import argparse
import csv
import sys
from pathlib import Path
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, transpile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quantum.ibm import get_service, live_simulator, best_readout_qubit
OUT = ROOT / "results"
SHOTS, SEED = 2000, 453
CASES = [(bit, basis, eve, eb) for eve in (0, 1) for bit in (0, 1) for basis in (0, 1) for eb in ((0,) if not eve else (0, 1))]

def circuit(bit, basis, eve, eve_basis):
    q = QuantumRegister(1, "q"); e = ClassicalRegister(1, "eve"); b = ClassicalRegister(1, "bob")
    qc = QuantumCircuit(q, e, b)
    if bit:
        qc.x(0)
    if basis:
        qc.h(0)
    if eve:
        if eve_basis:
            qc.h(0)
        qc.measure(0, e[0])
        if eve_basis:
            qc.h(0)
    if basis:
        qc.h(0)
    qc.measure(0, b[0])
    return qc

def build(backend):
    q = best_readout_qubit(backend)
    circs = transpile([circuit(*c) for c in CASES], backend, initial_layout=[q], optimization_level=1, seed_transpiler=1)
    print(f"Backend {backend.name}: {len(circs)} circuits x {SHOTS} shots, physical qubit " f"{circs[0].layout.initial_index_layout()[0]}, depth up to {max(c.depth() for c in circs)}")
    return circs

def report(result, label, filename):
    rows, tot = [], {0: [0, 0], 1: [0, 0]}
    for (bit, basis, eve, eb), pub in zip(CASES, result):
        bob = pub.data.bob.get_bitstrings()
        err = sum(int(x) != bit for x in bob)
        tot[eve][0] += err; tot[eve][1] += len(bob)
        rows.append((label, bit, "XZ"[basis == 0], eve, ("XZ"[eb == 0] if eve else ""), err / len(bob)))
    OUT.mkdir(exist_ok=True)
    with open(OUT / filename, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["backend", "bit", "basis", "eve", "eve_basis", "qber"]); w.writerows(rows)
    for eve in (0, 1):
        q = tot[eve][0] / tot[eve][1]
        print(f"{label}: {'Eve reads every qubit' if eve else 'no eavesdropper    '}  QBER {q * 100:5.2f}%  " f"({tot[eve][1]} sifted bits) -> {'ABORT' if q > 0.11 else 'key accepted'}")
    print(f"Saved {OUT / filename}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fake", action="store_true"); ap.add_argument("--submit", action="store_true")
    ap.add_argument("--live-sim", action="store_true"); ap.add_argument("--job")
    ap.add_argument("--backend", default="ibm_fez"); ap.add_argument("--max-seconds", type=int, default=60)
    args = ap.parse_args()
    from qiskit_ibm_runtime import SamplerV2
    if args.fake:
        from qiskit_ibm_runtime.fake_provider import FakeFez
        b = FakeFez()
        res = SamplerV2(mode=b, options={"simulator": {"seed_simulator": SEED}}).run(build(b), shots=SHOTS).result()
        return report(res, f"{b.name} (simulated)", "18_bb84_fake_fez.csv")
    service = get_service()
    if args.job:
        job = service.job(args.job); print(f"Job {args.job}: {job.status()}")
        return report(job.result(), job.backend().name, "18_bb84_hardware.csv")
    b = service.backend(args.backend)
    circs = build(b)
    print(f"Queue: {b.status().pending_jobs} jobs waiting")
    if args.live_sim:
        sim = live_simulator(b)
        res = SamplerV2(mode=sim, options={"simulator": {"seed_simulator": SEED}}).run(circs, shots=SHOTS).result()
        return report(res, f"{b.name} (live calibration, simulated)", f"18_bb84_livesim_{b.name}.csv")
    if not args.submit:
        print("Dry run only, no QPU time used. Re-run with --submit to send the job.")
        return
    sampler = SamplerV2(mode=b); sampler.options.max_execution_time = args.max_seconds
    job = sampler.run(circs, shots=SHOTS)
    print(f"Submitted job {job.job_id()} (QPU time capped at {args.max_seconds}s). Fetch later with --job {job.job_id()}")

if __name__ == "__main__":
    main()