import sys
from pathlib import Path
import matplotlib.pyplot as plt
import networkx as nx
from qiskit import qpy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quantum.repetition import repetition_circuit

OUT = ROOT / "results"
JOB = sys.argv[1] if len(sys.argv) > 1 else "dbmlsbhkbkrc73cpou70"
CACHE = OUT / "09_job_circuit.qpy"
from experiments.common import INK, MUTED
ROLE = ["q0", "q1", "q2", "a0", "a1"]

def job_circuit():
    if CACHE.exists():
        with open(CACHE, "rb") as fh:
            c = qpy.load(fh)[0]
        return c, c.metadata.get("backend", "the chip")
    from quantum.ibm import get_service
    job = get_service().job(JOB)
    pub = job.inputs["pubs"][0]
    circ = pub[0] if isinstance(pub, (tuple, list)) else pub.circuit
    circ.metadata = {**(circ.metadata or {}), "backend": job.backend().name}
    OUT.mkdir(exist_ok=True)
    with open(CACHE, "wb") as fh:
        qpy.dump(circ, fh)
    return circ, job.backend().name

def main():
    circ, backend = job_circuit()
    phys = circ.layout.initial_index_layout()[:5]
    two = [tuple(circ.find_bit(q).index for q in i.qubits) for i in circ.data if i.operation.num_qubits == 2]
    names = sorted({i.operation.name for i in circ.data} - {"barrier", "measure"})
    print(f"backend {backend}: layout " + ", ".join(f"{r}->{p}" for r, p in zip(ROLE, phys)))
    print(f"native gates {names}; two-qubit gates {len(two)}: {two}")

    G = nx.Graph(two)
    path = [phys[0], phys[3], phys[1], phys[4], phys[2]]
    assert nx.is_isomorphic(G, nx.path_graph(5)) and all(G.has_edge(a, b) for a, b in zip(path, path[1:]))

    labels = ["end of encoding", "error slot", "end of check"]
    k = 0
    for inst in circ.data:
        if inst.operation.name == "barrier" and k < len(labels):
            inst.operation.label = labels[k]; k += 1

    style = {"fontsize": 13, "subfontsize": 10}
    design = repetition_circuit(0, None)
    f1 = design.draw("mpl", fold=-1, style=style, plot_barriers=True)
    f2 = circ.draw("mpl", idle_wires=False, fold=-1, style=style, plot_barriers=True)
    for f, name in [(f1, "09a"), (f2, "09b")]:
        f.savefig(OUT / f"{name}_tmp.png", dpi=220, bbox_inches="tight", facecolor="white")
        plt.close(f)

    a, b = plt.imread(OUT / "09a_tmp.png"), plt.imread(OUT / "09b_tmp.png")
    fig = plt.figure(figsize=(13.33, 7.5))
    ax1 = fig.add_axes([0.02, 0.56, 0.96, 0.32]); ax2 = fig.add_axes([0.02, 0.05, 0.96, 0.41])
    for ax, img in [(ax1, a), (ax2, b)]:
        ax.imshow(img); ax.set_axis_off()
    fig.text(0.02, 0.955, f"What we designed vs what {backend} actually runs", fontsize=17, color=INK)
    fig.text(0.02, 0.905, "Designed: 10 CNOTs along the Tanner path q0–a0–q1–a1–q2 (6 encode, 4 check in 2 colour layers)", fontsize=12, color=MUTED)
    fig.text(0.02, 0.535, f"Compiled to the chip's native gates {', '.join(n.upper() for n in names)}: "
             f"each CNOT = H·CZ·H on its target, H = RZ(π/2)·√X·RZ(π/2).\n{len(two)} CZ = one per CNOT, no SWAPs.  "
             "Physical qubits: " + ",  ".join(f"{r} → {p}" for r, p in zip(ROLE, phys)) +
             f"  (the path {' – '.join(str(q) for q in path)} on the chip)", fontsize=11.5, color=MUTED, va="top")
    fig.text(0.02, 0.015, f"Circuit 1 of 14 in IBM job {JOB} (logical 0, no injected error), fetched from IBM · "
             "proven: this is the compiler's output, not a measurement", fontsize=9, color=MUTED)
    out = OUT / "09_real_circuit.png"
    fig.savefig(out, dpi=220, facecolor="white")
    for t in ("09a_tmp.png", "09b_tmp.png"):
        (OUT / t).unlink()
    print(f"Saved {out}")

if __name__ == "__main__":
    main()