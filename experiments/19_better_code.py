import argparse
import csv
import sys
from pathlib import Path
import numpy as np
from qiskit import transpile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.common import INK, MUTED, PAPER, wilson
from quantum.ibm import get_service, joined_counts, live_simulator, with_idle_decay
from quantum.path_code import best_path, decode_path_counts, layout_for, path_code_circuit
from quantum.repetition import bare_circuit, decode_counts, repetition_circuit

OUT = ROOT / "results"
SHOTS, SEED = 4000, 453
CASES = ([("d3_direct", lg, e) for lg in (0, 1) for e in ((), (0,))] +
         [("d5_direct", lg, e) for lg in (0, 1) for e in ((), (0,), (0, 3))] +
         [("d3_center", lg, ()) for lg in (0, 1)] +
         [("bare", lg, (k,)) for k in range(5) for lg in (0, 1)])

def build(backend):
    path, cost = best_path(backend, 9)
    mid = path[2:7]
    circs = []
    for name, lg, e in CASES:
        if name == "d5_direct":
            qc, lay = path_code_circuit(5, lg, e), layout_for(path)
        elif name == "d3_direct":
            qc, lay = path_code_circuit(3, lg, e), layout_for(mid)
        elif name == "d3_center":
            qc, lay = repetition_circuit(lg, None, readout="together"), layout_for(mid)
        else:
            qc, lay = bare_circuit(lg), [path[0::2][e[0]]]
        circs.append(transpile(qc, backend, initial_layout=lay, optimization_level=1, seed_transpiler=1))
    n2 = {name: max(sum(1 for i in c.data if i.operation.num_qubits == 2) for c, (n, _, _) in zip(circs, CASES) if n == name) for name in ("d3_direct", "d5_direct", "d3_center")}
    print(f"Backend {backend.name}: best 9-qubit path {path} (cost {cost:.4f}); {len(circs)} circuits x {SHOTS} shots")
    print(f"two-qubit gates: d3_direct {n2['d3_direct']} (expect 4), d5_direct {n2['d5_direct']} (expect 8), " f"d3_center {n2['d3_center']} (expect 10)")
    assert n2["d3_direct"] == 4 and n2["d5_direct"] == 8 and n2["d3_center"] == 10, "SWAPs were added"
    return circs, path

def report(result, label, filename):
    rows, agg = [], {}
    for (name, lg, e), pub in zip(CASES, result):
        if name == "bare":
            bits = pub.data.out.get_bitstrings()
            err = sum(int(b) != lg for b in bits) / len(bits); maj = err
        elif name == "d3_center":
            _, err = decode_counts(joined_counts(pub), lg); maj = float("nan")
        else:
            d = 5 if name == "d5_direct" else 3
            _, err, maj = decode_path_counts(joined_counts(pub), d, lg)
        ne = len(e) if name != "bare" else 0
        rows.append((label, name, lg, ne, err, maj))
        agg.setdefault((name, ne), []).append(err)
    OUT.mkdir(exist_ok=True)
    with open(OUT / filename, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["backend", "version", "logical", "injected_errors", "logical_error", "majority_only_error"])
        w.writerows(rows)
    print(f"\n{label}: logical error (0 and 1 pooled, 95% CI)")
    for (name, ne), v in sorted(agg.items()):
        p = float(np.mean(v)); n = SHOTS * len(v); lo, hi = wilson(p, n)
        print(f"  {name:10s} {ne} injected: {p * 100:5.2f}%  [{lo * 100:4.2f}, {hi * 100:4.2f}]  ({n} shots)")
    print(f"Saved {OUT / filename}")

def plot():
    import matplotlib.pyplot as plt
    def load(f):
        agg = {}
        for r in csv.DictReader(open(OUT / f)):
            agg.setdefault((r["version"], int(r["injected_errors"])), []).append(float(r["logical_error"]))
        return {k: (float(np.mean(v)), SHOTS * len(v)) for k, v in agg.items()}
    real, pred = load("19_hardware.csv"), load("19_livesim_ibm_marrakesh_decay.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13.33, 6.2), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    vers = [("bare", "Bare qubit", "#eb6834"), ("d3_center", "Old encoder\n(10 two-qubit gates)", "#eda100"),
            ("d3_direct", "3-qubit code,\ndirect prep (4)", "#2a78d6"), ("d5_direct", "5-qubit code,\ndirect prep (8)", "#1baf7a")]
    x = np.arange(len(vers)); w = 0.38
    for off, data, hatch, lab in ((-w / 2, real, None, "Real chip (ibm_marrakesh)"), (w / 2, pred, "//", "Predicted (calibration + idle decay)")):
        for i, (k, _, c) in enumerate(vers):
            p_, n = data[(k, 0)]; lo, hi = wilson(p_, n)
            ax.bar(i + off, p_ * 100, w * 0.94, color=c, hatch=hatch, edgecolor="white", alpha=1 if hatch is None else 0.55,
                   yerr=[[(p_ - lo) * 100], [(hi - p_) * 100]], capsize=4, error_kw={"ecolor": MUTED},
                   label=lab if i == 0 else None)
            if hatch is None:
                ax.text(i + off, hi * 100 + 0.04, f"{p_ * 100:.2f}%", ha="center", fontsize=11.5, color=INK)
    ax.set_xticks(x, [v[1] for v in vers], fontsize=11)
    ax.set_ylabel("Logical error, no injected error (%)", fontsize=12, color=MUTED)
    ax.set_title("The code now beats the bare qubit ~7×", fontsize=13, loc="left", color=INK)
    leg = ax.legend(frameon=False, fontsize=10.5, loc="upper right")
    for h in leg.legend_handles:
        h.set_facecolor("#9aa3ad")
    ax = axes[1]
    groups = [("d3_direct", 0), ("d3_direct", 1), ("d5_direct", 0), ("d5_direct", 1), ("d5_direct", 2)]
    for i, (k, ne) in enumerate(groups):
        p_, n = real[(k, ne)]; lo, hi = wilson(p_, n)
        ax.bar(i, p_ * 100, 0.6, color="#2a78d6" if k == "d3_direct" else "#1baf7a", yerr=[[(p_ - lo) * 100], [(hi - p_) * 100]], capsize=4, error_kw={"ecolor": MUTED})
        ax.text(i, hi * 100 + 0.12, f"{p_ * 100:.1f}%", ha="center", fontsize=11.5, color=INK)
    ax.set_xticks(range(len(groups)), [f"{'3' if k == 'd3_direct' else '5'}-qubit\n{ne} forced" for k, ne in groups], fontsize=11)
    ax.set_ylabel("Logical error on the real chip (%)", fontsize=12, color=MUTED)
    ax.set_title("Forced errors: the 5-qubit code absorbs two", fontsize=13, loc="left", color=INK)
    for ax in axes:
        ax.grid(alpha=0.25, axis="y"); ax.set_axisbelow(True); ax.tick_params(labelsize=11, colors=MUTED)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.set_facecolor(PAPER)
    fig.suptitle("Real IBM chip: removing the spreading step makes error correction pay off", fontsize=15, x=0.01, ha="left", color=INK)
    fig.text(0.01, 0.01, "Measured on ibm_marrakesh, job dbn52tc4148s7390b250, 2026-11-06 · same 9-qubit path for every version, chosen "
             "by a noise-aware path search · 4000 shots per circuit, logical 0 & 1 pooled · 95% Wilson intervals\n"
             "bare = each of the code's 5 data qubits prepared and measured", fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.06, 1, 0.94))
    fig.savefig(OUT / "19_better_code.png", dpi=220, facecolor=PAPER)
    print(f"Saved {OUT / '19_better_code.png'}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fake", action="store_true"); ap.add_argument("--submit", action="store_true")
    ap.add_argument("--live-sim", action="store_true"); ap.add_argument("--idle-decay", action="store_true")
    ap.add_argument("--job"); ap.add_argument("--backend", default="ibm_marrakesh")
    ap.add_argument("--max-seconds", type=int, default=60)
    ap.add_argument("--plot", action="store_true", help="draw the slide figure from the saved CSVs")
    args = ap.parse_args()
    if args.plot:
        return plot()
    from qiskit_ibm_runtime import SamplerV2
    if args.fake:
        from qiskit_ibm_runtime.fake_provider import FakeFez
        b = FakeFez(); circs, _ = build(b)
        res = SamplerV2(mode=b, options={"simulator": {"seed_simulator": SEED}}).run(circs, shots=SHOTS).result()
        return report(res, f"{b.name} (simulated)", "19_fake_fez.csv")
    service = get_service()
    if args.job:
        job = service.job(args.job); print(f"Job {args.job}: {job.status()}")
        return report(job.result(), job.backend().name, "19_hardware.csv")
    b = service.backend(args.backend)
    circs, _ = build(b)
    print(f"Queue: {b.status().pending_jobs} jobs waiting")
    if args.live_sim:
        if args.idle_decay:
            circs = with_idle_decay(circs, b)
        res = SamplerV2(mode=live_simulator(b), options={"simulator": {"seed_simulator": SEED}}).run(circs, shots=SHOTS).result()
        return report(res, f"{b.name} (live calibration{', idle decay' if args.idle_decay else ''}, simulated)", f"19_livesim_{b.name}{'_decay' if args.idle_decay else ''}.csv")
    if not args.submit:
        print("Dry run only, no QPU time used. Re-run with --submit to send the job.")
        return
    sampler = SamplerV2(mode=b); sampler.options.max_execution_time = args.max_seconds
    job = sampler.run(circs, shots=SHOTS)
    print(f"Submitted job {job.job_id()} (QPU time capped at {args.max_seconds}s). Fetch with --job {job.job_id()}")

if __name__ == "__main__":
    main()