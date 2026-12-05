from __future__ import annotations
import networkx as nx
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

# Distance-d repetition code laid out as a path: data, check, data, ..., data
def path_code_circuit(d: int, logical: int = 0, errors=(), prep: str = "direct", basis: str = "Z") -> QuantumCircuit:
    if prep != "direct":
        raise ValueError("only prep='direct' here; the d=3 centre encoder is repetition.repetition_circuit")
    data, anc = QuantumRegister(d, "q"), QuantumRegister(d - 1, "a")
    syn, out = ClassicalRegister(d - 1, "syn"), ClassicalRegister(d, "out")
    qc = QuantumCircuit(data, anc, syn, out)
    if logical:
        qc.x(data)
    if basis == "X":
        qc.h(data)
    qc.barrier()
    for q in errors:
        (qc.z if basis == "X" else qc.x)(data[q])
    qc.barrier()
    if basis == "X":
        qc.h(data)
    for i in range(d - 1):
        qc.cx(data[i], anc[i])
    for i in range(d - 1):
        qc.cx(data[i + 1], anc[i])
    qc.measure(anc, syn)
    qc.measure(data, out)
    return qc

# Minimum-weight error pattern consistent with a path syndrome
def correction(syndrome: list[int]) -> list[int]:
    e = [0]
    for s in syndrome:
        e.append(e[-1] ^ s)
    comp = [1 - x for x in e]
    return e if sum(e) <= sum(comp) else comp

# Returns (bare first bit, decoded, plain majority) logical error rates
def decode_path_counts(counts: dict[str, int], d: int, logical: int) -> tuple[float, float, float]:
    raw = dec = maj = total = 0
    for key, n in counts.items():
        out_bits, syn_bits = key.split(" ")
        data = [int(b) for b in reversed(out_bits)]
        syn = [int(b) for b in reversed(syn_bits)]
        raw += n * (data[0] != logical)
        fixed = [x ^ c for x, c in zip(data, correction(syn))]
        dec += n * (int(sum(fixed) * 2 > d) != logical)
        maj += n * (int(sum(data) * 2 > d) != logical)
        total += n
    return raw / total, dec / total, maj / total

# Searches the coupling graph for the path with the lowest readout + CZ error
def best_path(backend, length: int):
    t = backend.target
    gate = "cz" if "cz" in t.operation_names else "ecr"
    ro = {q[0]: p.error for q, p in t["measure"].items() if p is not None and p.error is not None}
    cz = {}
    for (u, v), p in t[gate].items():
        if p is not None and p.error is not None and p.error < 1:
            cz[frozenset((u, v))] = min(cz.get(frozenset((u, v)), 1), p.error)
    g = nx.Graph()
    g.add_edges_from(tuple(e) for e in cz)
    best = (float("inf"), None)

    def dfs(path, cost):
        nonlocal best
        if cost >= best[0]:
            return
        if len(path) == length:
            best = (cost, list(path)); return
        for nb in g.neighbors(path[-1]):
            if nb not in path and nb in ro:
                path.append(nb)
                dfs(path, cost + ro[nb] + cz[frozenset((path[-2], nb))])
                path.pop()

    for start in sorted(g.nodes, key=lambda q: ro.get(q, 1)):
        if start in ro:
            dfs([start], ro[start])
    return best[1], best[0]

# Maps path qubits to the circuit's order: data qubits first, then checks
def layout_for(path: list[int]) -> list[int]:
    return path[0::2] + path[1::2]