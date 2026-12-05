from __future__ import annotations
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

LOOKUP = {(0, 0): None, (1, 0): 0, (1, 1): 1, (0, 1): 2}

# Graph of qubits joined by a two-qubit gate in the circuit
def interaction_graph(qc: QuantumCircuit):
    import networkx as nx
    g = nx.Graph()
    g.add_nodes_from(range(qc.num_qubits))
    for inst in qc.data:
        if inst.operation.num_qubits == 2:
            g.add_edge(*(qc.find_bit(q).index for q in inst.qubits))
    return g

# 3-qubit bit-flip code with 2 ancilla checks; encoder chooses center, path or star
def repetition_circuit(logical: int = 0, error_qubit: int | None = None, kind: str = "bit", channel: bool = False, encoder: str = "center", readout: str = "sequential") -> QuantumCircuit:
    data, anc = QuantumRegister(3, "q"), QuantumRegister(2, "a")
    syn, out = ClassicalRegister(2, "syn"), ClassicalRegister(3, "out")
    qc = QuantumCircuit(data, anc, syn, out)

    if logical:
        qc.x(data[1] if encoder == "center" else data[0])
    if encoder == "star":
        qc.cx(data[0], data[1])
        qc.cx(data[0], data[2])
    elif encoder == "center":
        qc.cx(data[1], anc[0]); qc.cx(data[1], anc[1])
        qc.cx(anc[0], data[0]); qc.cx(anc[1], data[2])
        qc.cx(data[0], anc[0]); qc.cx(data[2], anc[1])
    elif encoder == "path":
        qc.cx(data[0], anc[0]); qc.cx(anc[0], data[1])
        qc.cx(data[1], anc[1]); qc.cx(anc[1], data[2])
        qc.cx(data[1], anc[0]); qc.cx(data[2], anc[1])
    else:
        raise ValueError(f"encoder must be 'center', 'path' or 'star', not {encoder!r}")
    if kind == "phase":
        qc.h(data)
    qc.barrier()

    if error_qubit is not None:
        (qc.x if kind == "bit" else qc.z)(data[error_qubit])
    if channel:
        qc.id(data)
    qc.barrier()

    if kind == "phase":
        qc.h(data)
    qc.cx(data[0], anc[0]); qc.cx(data[1], anc[1])
    qc.cx(data[1], anc[0]); qc.cx(data[2], anc[1])
    qc.measure(anc, syn)
    if readout == "sequential": qc.barrier()

    qc.measure(data, out)
    return qc

def bare_circuit(logical: int = 0) -> QuantumCircuit:
    out = ClassicalRegister(1, "out")
    qc = QuantumCircuit(QuantumRegister(1, "q"), out)
    if logical:
        qc.x(0)
    qc.measure(0, out[0])
    return qc

# Unprotected qubit pinned to each physical data qubit of the coded circuit
def bare_baseline_circuits(backend, coded):
    from qiskit import transpile
    phys = coded.layout.initial_index_layout()[:3]
    return [transpile(bare_circuit(logical), backend, initial_layout=[p], optimization_level=1, seed_transpiler=1) for p in phys for logical in (0, 1)]

# Returns (bare first bit, after lookup correction) logical error rates
def decode_counts(counts: dict[str, int], logical: int) -> tuple[float, float]:
    raw_err = fixed_err = total = 0
    for key, n in counts.items():
        out_bits, syn_bits = key.split(" ")
        data = [int(b) for b in reversed(out_bits)]
        s = tuple(int(b) for b in reversed(syn_bits))
        raw_err += n * (data[0] != logical)
        fix = LOOKUP[s]
        if fix is not None:
            data[fix] ^= 1
        decoded = int(sum(data) >= 2)
        fixed_err += n * (decoded != logical)
        total += n
    return raw_err / total, fixed_err / total