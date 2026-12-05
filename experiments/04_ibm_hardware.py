import argparse
import csv
import sys
from pathlib import Path
from qiskit import transpile
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quantum.ibm import get_service, live_simulator, qpu_seconds, with_idle_decay
from quantum.repetition import bare_baseline_circuits, decode_counts, repetition_circuit

OUT = ROOT / "results"
SHOTS = 4000
SEED = 453
CASES = [(q, logical) for q in [None, 0, 1, 2] for logical in [0, 1]]
BARE = [0, 1] * 3
FAKE_BACKENDS = {"fez": "FakeFez", "torino": "FakeTorino", "brisbane": "FakeBrisbane"}
READOUT = "sequential"

def build_circuits(backend):
    circuits = [transpile(repetition_circuit(logical, q, readout=READOUT), backend, optimization_level=1, seed_transpiler=1)
                for q, logical in CASES]
    circuits += bare_baseline_circuits(backend, circuits[0])
    used = sorted({circuits[0].find_bit(q).index for inst in circuits[0].data for q in inst.qubits})
    print(f"Backend: {backend.name} ({backend.num_qubits} qubits); circuit uses physical qubits {used}")
    print(f"{len(circuits)} circuits x {SHOTS} shots, depth {max(c.depth() for c in circuits)}, "
          f"two-qubit gates {max(sum(1 for i in c.data if i.operation.num_qubits == 2) for c in circuits)}")
    return circuits

def report(result, label, filename):
    rows = []
    print(f"\nResults: {label}")
    print("injected error  logical bit  q0 raw / bare err  corrected err")
    pubs = list(result)
    for logical, pub in zip(BARE, pubs[len(CASES):]):
        bits = pub.data.out.get_bitstrings()
        err = sum(int(b) != logical for b in bits) / len(bits)
        rows.append(("bare", logical, err, ""))
        print(f"{'bare qubit':14s}  {logical:11d}  {err:16.3f}  {'(no code)':>13s}")
    for (q, logical), pub in zip(CASES, pubs[:len(CASES)]):
        syn = pub.data.syn.get_bitstrings()
        out = pub.data.out.get_bitstrings()
        counts = {}
        for o, s in zip(out, syn):
            counts[f"{o} {s}"] = counts.get(f"{o} {s}", 0) + 1
        s_err, c_err = decode_counts(counts, logical)
        rows.append((q, logical, s_err, c_err))
        print(f"{str(q):14s}  {logical:11d}  {s_err:16.3f}  {c_err:13.3f}")
    OUT.mkdir(exist_ok=True)
    with open(OUT / filename, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["backend", "injected_error_qubit", "logical", "single_qubit_error", "corrected_error"])
        w.writerows((label, *r) for r in rows)
    print(f"\nSaved to {OUT / filename}")
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fake", nargs="?", const="fez", choices=FAKE_BACKENDS, help="run on a simulated IBM chip (default: fez, a 156-qubit Heron)")
    ap.add_argument("--submit", action="store_true", help="send the job to real hardware")
    ap.add_argument("--job", help="fetch results of an earlier job id")
    ap.add_argument("--backend", help="pick a specific real backend instead of the least busy")
    ap.add_argument("--live-sim", action="store_true", help="simulate locally with the chosen real chip's current calibration (no QPU time)")
    ap.add_argument("--max-seconds", type=int, default=60, help="hard cap on QPU time for the job")
    ap.add_argument("--readout", choices=["sequential", "together"], default="sequential", help="together = measure syndrome and data at the same moment (no idle wait)")
    ap.add_argument("--idle-decay", action="store_true", help="with --live-sim: add T1/T2 decay while qubits wait")
    ap.add_argument("--wait-us", type=float, default=0.0, help="extra wait before data readout (mid-circuit latency)")
    args = ap.parse_args()
    global READOUT
    READOUT = args.readout
    tag = "" if READOUT == "sequential" else "_together"
    from qiskit_ibm_runtime import SamplerV2

    if args.fake:
        from qiskit_ibm_runtime import fake_provider
        backend = getattr(fake_provider, FAKE_BACKENDS[args.fake])()
        circuits = build_circuits(backend)
        sampler = SamplerV2(mode=backend, options={"simulator": {"seed_simulator": SEED}})
        result = sampler.run(circuits, shots=SHOTS).result()
        report(result, f"{backend.name} (simulated with real calibration data)", f"04_fake_{args.fake}{tag}.csv")
        return

    service = get_service()
    if args.job:
        job = service.job(args.job)
        print(f"Job {args.job}: {job.status()}")
        report(job.result(), job.backend().name, f"04_ibm_hardware{tag}.csv")
        return

    backend = (service.backend(args.backend) if args.backend
               else service.least_busy(operational=True, simulator=False, min_num_qubits=5))
    circuits = build_circuits(backend)
    print(f"Queue: {backend.status().pending_jobs} jobs waiting")

    if args.live_sim:
        if args.idle_decay:
            circuits = with_idle_decay(circuits, backend, args.wait_us)
            tag += f"_decay{args.wait_us:g}us"
        sampler = SamplerV2(mode=live_simulator(backend), options={"simulator": {"seed_simulator": SEED}})
        result = sampler.run(circuits, shots=SHOTS).result()
        report(result, f"{backend.name} (live calibration, simulated)", f"04_livesim_{backend.name}{tag}.csv")
        return

    if not args.submit:
        print("\nDry run only, no QPU time used. Re-run with --submit to send the job.")
        return
    sampler = SamplerV2(mode=backend)
    sampler.options.max_execution_time = args.max_seconds
    job = sampler.run(circuits, shots=SHOTS)
    print(f"Submitted job {job.job_id()} (QPU time capped at {args.max_seconds}s)")
    print("Save this id. If you stop waiting, fetch later with --job", job.job_id())
    result = job.result()
    print(f"QPU time used: {qpu_seconds(job)} s")
    report(result, backend.name, f"04_ibm_hardware{tag}.csv")

if __name__ == "__main__":
    main()