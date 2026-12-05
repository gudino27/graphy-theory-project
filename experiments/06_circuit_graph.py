import csv
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from networkx.algorithms import isomorphism
from qiskit import transpile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.common import wilson
from quantum.ibm import joined_counts
from quantum.repetition import bare_baseline_circuits, decode_counts, interaction_graph, repetition_circuit

OUT = ROOT / "results"
SHOTS, SEED = 4000, 453
CHIPS = [("FakeBrisbane", "Brisbane\n(Eagle r3)"), ("FakeTorino", "Torino\n(Heron r1)"), ("FakeFez", "Fez\n(Heron r2)")]
ENCODERS = ["star", "path", "center"]
from experiments.common import INK, MUTED, PAPER
COLORS = {"none": "#eb6834", "star": "#1baf7a", "path": "#eda100", "center": "#2a78d6"}
NAMES = {"none": "Bare qubit (no code)", "star": "Code: textbook circuit (has a triangle)", "path": "Code: path circuit, start at end", "center": "Code: path circuit, start at center"}
EDGE_COLOURS = ("#2a78d6", "#eb6834")

def chip_graph(backend):
    g = nx.Graph()
    g.add_edges_from(list(backend.coupling_map.get_edges()))
    return g

# Runs all three encoders on one simulated chip and records gate counts and errors
def run_chip(backend):
    from qiskit_ibm_runtime import SamplerV2
    H = chip_graph(backend)
    sampler = SamplerV2(mode=backend, options={"simulator": {"seed_simulator": SEED}})
    rows = []
    for enc in ENCODERS:
        G = interaction_graph(repetition_circuit(0, None, encoder=enc))
        fits = isomorphism.GraphMatcher(H, G).subgraph_is_monomorphic()
        cases = [(q, logical) for q in [None, 0, 1, 2] for logical in [0, 1]]
        circuits = [transpile(repetition_circuit(logical, q, encoder=enc), backend, optimization_level=1, seed_transpiler=1) for q, logical in cases]
        n2q = max(sum(1 for i in c.data if i.operation.num_qubits == 2) for c in circuits)
        depth = max(c.depth() for c in circuits)
        result = sampler.run(circuits, shots=SHOTS).result()
        for (q, logical), pub in zip(cases, result):
            single, corrected = decode_counts(joined_counts(pub), logical)
            rows.append(dict(chip=backend.name, encoder=enc, triangles=sum(nx.triangles(G).values()) // 3,
                             fits_chip=fits, two_qubit_gates=n2q, depth=depth, injected_error_qubit=q,
                             logical=logical, single_qubit_error=single, corrected_error=corrected))
    coded = transpile(repetition_circuit(0, None), backend, optimization_level=1, seed_transpiler=1)
    bare = bare_baseline_circuits(backend, coded)
    for logical, pub in zip((0, 1) * 3, sampler.run(bare, shots=SHOTS).result()):
        bits = pub.data.out.get_bitstrings()
        err = sum(int(b) != logical for b in bits) / len(bits)
        rows.append(dict(chip=backend.name, encoder="bare", triangles=0, fits_chip=True, two_qubit_gates=0, depth=bare[0].depth(),
                         injected_error_qubit=None, logical=logical, single_qubit_error=err, corrected_error=err))
    return rows, H

# Mean corrected error and shot count for one chip, encoder and injected/not
def summarise(rows, chip, enc, injected):
    sel = [r for r in rows if r["chip"] == chip and r["encoder"] == enc and ((r["injected_error_qubit"] is None) != injected)]
    n = SHOTS * len(sel)
    return np.mean([r["corrected_error"] for r in sel]), n

def draw_graph(ax, enc):
    G = interaction_graph(repetition_circuit(0, None, encoder=enc))
    labels = {0: "q0", 1: "q1", 2: "q2", 3: "a0", 4: "a1"}
    pos = ({0: (0, 0), 3: (1, 0), 1: (2, 0), 4: (3, 0), 2: (4, 0)} if enc != "star" else {0: (0, 0.0), 3: (1, 0.9), 1: (2, 0.0), 4: (3, 0.9), 2: (4, 0.0)})
    tri = {frozenset(e) for e in [(0, 1), (1, 3), (0, 3)]}
    colour1 = {frozenset((0, 3)), frozenset((1, 4))}
    for u, v in G.edges():
        e = frozenset((u, v))
        if enc == "star":
            c, lw = ("#e34948", 4) if e in tri else (MUTED, 2)
        else:
            c, lw = (EDGE_COLOURS[0] if e in colour1 else EDGE_COLOURS[1]), 4
        (x0, y0), (x1, y1) = pos[u], pos[v]
        if enc == "star" and e == frozenset((0, 2)):
            t = np.linspace(0, 1, 50)
            ax.plot(x0 + (x1 - x0) * t, y0 - 0.75 * np.sin(np.pi * t), color=c, lw=lw, zorder=1)
        else:
            ax.plot((x0, x1), (y0, y1), color=c, lw=lw, zorder=1, solid_capstyle="round")
    for n, (x, y) in pos.items():
        start = (enc == "center" and n == 1) or (enc == "star" and n == 0)
        ax.scatter(x, y, s=650, color=INK if n < 3 else PAPER, edgecolor="#e34948" if start else INK, lw=3.5 if start else 1.8, zorder=2)
        ax.text(x, y, labels[n], ha="center", va="center", fontsize=11, color=PAPER if n < 3 else INK, zorder=3)
    ax.set_xlim(-0.6, 4.6); ax.set_ylim(-1.0, 1.6); ax.axis("off")
    if enc == "star":
        title = "Textbook circuit: triangle q0–q1–a0 (red)\n→ can't fit a bipartite chip graph → SWAPs"
    else:
        title = ("Our circuit = the code's Tanner graph (a path)\n"
                 "starts at center q1 · 2 edge colours = 2 check steps")
    ax.set_title(title, fontsize=11.5, color=INK, loc="left")

def main():
    from qiskit_ibm_runtime import fake_provider
    all_rows = []
    print("chip            bipartite girth | encoder triangles fits  2q-gates depth | bare qubit   coded(no err)  coded(1 err)")
    for cls, _ in CHIPS:
        backend = getattr(fake_provider, cls)()
        rows, H = run_chip(backend)
        all_rows += rows
        for enc in ENCODERS:
            r0 = next(r for r in rows if r["encoder"] == enc)
            c0, _ = summarise(rows, backend.name, enc, False)
            s0, _ = summarise(rows, backend.name, "bare", False)
            c1, _ = summarise(rows, backend.name, enc, True)
            print(f"{backend.name:15s} {str(nx.is_bipartite(H)):9s} {nx.girth(H):5d} | {enc:7s} {r0['triangles']:9d} "
                  f"{str(r0['fits_chip']):5s} {r0['two_qubit_gates']:8d} {r0['depth']:5d} | "
                  f"{s0:11.4f}  {c0:13.4f}  {c1:12.4f}")

    OUT.mkdir(exist_ok=True)
    with open(OUT / "06_circuit_graph.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(all_rows[0]))
        w.writeheader(); w.writerows(all_rows)

    fig = plt.figure(figsize=(13.33, 7.5))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.5], hspace=0.5, wspace=0.22, left=0.03, right=0.98, top=0.86, bottom=0.17)
    draw_graph(fig.add_subplot(gs[0, 0]), "star")
    draw_graph(fig.add_subplot(gs[1, 0]), "center")
    ax = fig.add_subplot(gs[:, 1])
    chips = [getattr(fake_provider, c)().name for c, _ in CHIPS]
    x, w = np.arange(len(chips)), 0.2
    tops = []
    for k, series in enumerate(["none", "star", "path", "center"]):
        vals, los, his = [], [], []
        for chip in chips:
            v, n = summarise(all_rows, chip, "bare" if series == "none" else series, False)
            lo, hi = wilson(v, n); vals.append(v); los.append(v - lo); his.append(hi - v); tops.append(hi)
        bars = ax.bar(x + (k - 1.5) * w, vals, w * 0.92, color=COLORS[series], hatch="//" if series == "none" else None,
                      edgecolor=PAPER, lw=0, label=NAMES[series], yerr=[los, his], capsize=3,
                      error_kw={"lw": 1.1, "ecolor": MUTED})
        for b, v, h in zip(bars, vals, his):
            ax.text(b.get_x() + b.get_width() / 2, v + h + 0.0008, f"{100 * v:.1f}%", ha="center", va="bottom", fontsize=9.5, color=INK)
    gates = {(r["chip"], r["encoder"]): r["two_qubit_gates"] for r in all_rows}
    ax.set_xticks(x, [f"{lab}\n2-qubit gates: {gates[(c, 'star')]} → {gates[(c, 'center')]}" for c, (_, lab) in zip(chips, CHIPS)], fontsize=11)
    ax.yaxis.set_major_locator(plt.MultipleLocator(0.005))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{100 * v:.1f}%"))
    ax.tick_params(axis="y", labelsize=11, colors=MUTED)
    ax.set_ylabel("Logical error rate (no injected error)", fontsize=12, color=MUTED)
    ax.set_ylim(0, max(tops) * 1.3); ax.grid(axis="y", alpha=0.25); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_facecolor(PAPER)
    ax.legend(frameon=False, fontsize=10.5, loc="upper right")
    ax.set_title("Error with only the chip's own noise", fontsize=12.5, color=INK, loc="left")
    fig.suptitle("Fitting the error check to the chip's graph", fontsize=16, color=INK, x=0.02, ha="left")
    fig.text(0.02, 0.015, "Measured in simulation with IBM calibration snapshots · 4000 shots per circuit, logical 0 & 1 "
             "pooled · seed 453 · 95% Wilson intervals\n"
             "Theorems (König): a graph is bipartite ⇔ it has no odd cycle; a bipartite graph's edges can be coloured "
             "with Δ colours", fontsize=9, color=MUTED)
    fig.savefig(OUT / "06_circuit_graph.png", dpi=200, facecolor=PAPER)
    print(f"\nSaved {OUT / '06_circuit_graph.png'} and 06_circuit_graph.csv")

if __name__ == "__main__":
    main()