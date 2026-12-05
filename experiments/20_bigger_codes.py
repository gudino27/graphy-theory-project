import argparse
import csv
import sys
import time
from pathlib import Path
import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, transpile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.common import INK, MUTED, PAPER, wilson
from quantum.ibm import get_service, joined_counts, live_simulator, with_idle_decay
from quantum.path_code import best_path, decode_path_counts, layout_for, path_code_circuit

OUT = ROOT / "results"
SEED, CODE_SHOTS, BARE_SHOTS, LENGTH = 453, 4000, 1000, 17
DS = [3, 5, 7, 9]
CASES = ([("code", b, d, lg, ()) for b in ("Z", "X") for d in DS for lg in (0, 1)] +
         [("code", "X", 3, lg, (0,)) for lg in (0, 1)] +
         [("bare", b, None, lg, (k,)) for b in ("Z", "X") for k in range(9) for lg in (0, 1)])

# Unprotected qubit, measured in the Z or X basis
def bare(logical, basis):
    qc = QuantumCircuit(QuantumRegister(1, "q"), ClassicalRegister(1, "out"))
    if logical:
        qc.x(0)
    if basis == "X":
        qc.h(0); qc.barrier(); qc.h(0)
    qc.measure(0, 0)
    return qc

# Middle 2d - 1 qubits of the path, for a distance-d code
def sub_path(path, d):
    start = (len(path) - (2 * d - 1)) // 2
    return path[start:start + 2 * d - 1]

def build(backend):
    t0 = time.time()
    path, cost = best_path(backend, LENGTH)
    data9 = path[0::2]
    pubs = []
    for kind, basis, d, lg, e in CASES:
        if kind == "code":
            qc, lay, shots = path_code_circuit(d, lg, e, basis=basis), layout_for(sub_path(path, d)), CODE_SHOTS
        else:
            qc, lay, shots = bare(lg, basis), [data9[e[0]]], BARE_SHOTS
        pubs.append((transpile(qc, backend, initial_layout=lay, optimization_level=1, seed_transpiler=1), None, shots))
    for d in DS:
        c = pubs[CASES.index(("code", "Z", d, 0, ()))][0]
        n2 = sum(1 for i in c.data if i.operation.num_qubits == 2)
        assert n2 == 2 * (d - 1), f"d={d}: {n2} two-qubit gates, SWAPs were added"
    shots = sum(p[2] for p in pubs)
    print(f"Backend {backend.name}: best {LENGTH}-qubit path {path} (cost {cost:.4f}, search {time.time() - t0:.1f}s)")
    print(f"{len(pubs)} circuits, {shots} shots in total; two-qubit gates per code = 2(d-1), no SWAPs")
    return pubs, path

def report(result, label, filename):
    rows, agg = [], {}
    for (kind, basis, d, lg, e), pub in zip(CASES, result):
        out = pub.data.out.get_bitstrings()
        if kind == "bare":
            err = sum(int(b) != lg for b in out) / len(out)
            for dd in DS:
                if abs(e[0] - 4) <= (dd - 1) // 2:
                    agg.setdefault(("bare", basis, dd, 0), []).append((err, len(out)))
            rows.append((label, "bare", basis, "", lg, e[0], err))
            continue
        _, err, _ = decode_path_counts(joined_counts(pub), d, lg)
        agg.setdefault(("code", basis, d, len(e)), []).append((err, len(out)))
        rows.append((label, "code", basis, d, lg, len(e), err))
    OUT.mkdir(exist_ok=True)
    with open(OUT / filename, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["backend", "kind", "basis", "d", "logical", "injected_or_qubit", "error"]); w.writerows(rows)
    print(f"\n{label}: logical error, 0/1 pooled (95% CI)")
    for basis in ("Z", "X"):
        print(f"  {'bit-flip code (Z basis)' if basis == 'Z' else 'phase-flip code (X basis)'}")
        for d in DS:
            for kind in ("bare", "code"):
                v = agg[(kind, basis, d, 0)]
                n = sum(x[1] for x in v); p = sum(x[0] * x[1] for x in v) / n; lo, hi = wilson(p, n)
                print(f"    d={d} {kind:4s}: {p * 100:5.2f}%  [{lo * 100:4.2f}, {hi * 100:4.2f}]")
    v = agg[("code", "X", 3, 1)]; n = sum(x[1] for x in v); p = sum(x[0] * x[1] for x in v) / n
    print(f"  phase-flip d=3 with one Z forced: {p * 100:.2f}%")
    print(f"Saved {OUT / filename}")

def plot(filename="20_hardware.csv"):
    import matplotlib.pyplot as plt
    rows = list(csv.DictReader(open(OUT / filename)))
    fig, axes = plt.subplots(1, 2, figsize=(13.33, 6.0), sharey=True)
    for ax, basis, title in ((axes[0], "Z", "Bit-flip code (X errors)"), (axes[1], "X", "Phase-flip code (Z errors)")):
        code, bare_ = [], []
        for d in DS:
            c = [float(r["error"]) for r in rows if r["kind"] == "code" and r["basis"] == basis and r["d"] == str(d) and r["injected_or_qubit"] == "0"]
            b = [float(r["error"]) for r in rows if r["kind"] == "bare" and r["basis"] == basis and abs(int(r["injected_or_qubit"]) - 4) <= (d - 1) // 2]
            code.append((np.mean(c), CODE_SHOTS * len(c))); bare_.append((np.mean(b), BARE_SHOTS * len(b)))
        for vals, color, marker, lab in ((bare_, "#eb6834", "s", "Bare qubit (same data qubits)"), (code, "#2a78d6", "o", "Repetition code")):
            p = np.array([v[0] for v in vals]); ci = np.array([wilson(*v) for v in vals])
            ax.errorbar(DS, p * 100, yerr=[(p - ci[:, 0]) * 100, (ci[:, 1] - p) * 100], marker=marker, ms=8, lw=2.2, color=color, capsize=4, label=lab)
            for d, pv in zip(DS, p):
                ax.text(d + 0.22, pv * 100 + 0.12, f"{pv * 100:.2f}%", ha="left", va="center", fontsize=10.5, color=INK, bbox=dict(fc=PAPER, ec="none", pad=1.5), zorder=5)
        ax.set_xticks(DS, [f"d={d}\n{2 * d - 1} qubits" for d in DS]); ax.set_xlim(2.4, 10.4); ax.set_ylim(0, None)
        ax.set_title(title, fontsize=13, loc="left", color=INK)
        ax.grid(alpha=0.25); ax.set_axisbelow(True); ax.tick_params(labelsize=11, colors=MUTED)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.set_facecolor(PAPER)
    axes[0].set_ylabel("Logical error, real chip (%)", fontsize=12, color=MUTED)
    axes[0].legend(frameon=False, fontsize=11)
    fig.suptitle("Real chip: every code size beats a bare qubit 4–9×, for both kinds of error; bigger isn't better yet", fontsize=15, x=0.01, ha="left", color=INK)
    fig.text(0.01, 0.01, f"Measured on ibm_marrakesh · one {LENGTH}-qubit path from a noise-aware search, codes nested and centred, direct "
             f"preparation, all qubits measured at once\n{CODE_SHOTS} shots per code circuit, {BARE_SHOTS} per bare circuit, "
             "logical 0/1 pooled · 95% Wilson intervals", fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    fig.savefig(OUT / "20_bigger_codes.png", dpi=220, facecolor=PAPER)
    print(f"Saved {OUT / '20_bigger_codes.png'}")

def main():
    ap = argparse.ArgumentParser()
    for f in ("--fake", "--submit", "--live-sim", "--idle-decay", "--plot"):
        ap.add_argument(f, action="store_true")
    ap.add_argument("--job"); ap.add_argument("--backend", default="ibm_marrakesh")
    ap.add_argument("--max-seconds", type=int, default=90)
    args = ap.parse_args()
    if args.plot:
        return plot()
    from qiskit_ibm_runtime import SamplerV2
    if args.fake:
        from qiskit_ibm_runtime.fake_provider import FakeFez
        b = FakeFez(); pubs, _ = build(b)
        res = SamplerV2(mode=b, options={"simulator": {"seed_simulator": SEED}}).run(pubs).result()
        return report(res, f"{b.name} (simulated)", "20_fake_fez.csv")
    service = get_service()
    if args.job:
        job = service.job(args.job); print(f"Job {args.job}: {job.status()}")
        report(job.result(), job.backend().name, "20_hardware.csv"); return plot()
    b = service.backend(args.backend)
    pubs, _ = build(b)
    print(f"Queue: {b.status().pending_jobs} jobs waiting")
    if args.live_sim:
        if args.idle_decay:
            pubs = [(c, p, s) for c, (_, p, s) in zip(with_idle_decay([x[0] for x in pubs], b), pubs)]
        res = SamplerV2(mode=live_simulator(b), options={"simulator": {"seed_simulator": SEED}}).run(pubs).result()
        return report(res, f"{b.name} (live calibration{', idle decay' if args.idle_decay else ''}, simulated)", f"20_livesim_{b.name}.csv")
    if not args.submit:
        print("Dry run only, no QPU time used. Re-run with --submit to send the job.")
        return
    sampler = SamplerV2(mode=b); sampler.options.max_execution_time = args.max_seconds
    job = sampler.run(pubs)
    print(f"Submitted job {job.job_id()} (QPU time capped at {args.max_seconds}s). Fetch with --job {job.job_id()}")

if __name__ == "__main__":
    main()