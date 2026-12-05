from __future__ import annotations
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# IBM login from .env (laptop) or Colab Secrets; the token is never printed
def get_service():
    from qiskit_ibm_runtime import QiskitRuntimeService
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except ImportError:
        pass
    token = os.getenv("IBM_QUANTUM_TOKEN")
    instance = os.getenv("IBM_QUANTUM_INSTANCE") or None
    source = ".env"
    if not token:
        try:
            from google.colab import userdata
            try:
                token, source = userdata.get("IBM_QUANTUM_TOKEN"), "Colab Secrets"
            except Exception as e:
                raise RuntimeError("Colab can't read IBM_QUANTUM_TOKEN: click the key icon on the left, add a secret "
                                   "named IBM_QUANTUM_TOKEN, and switch on 'Notebook access' for it. "
                                   f"({type(e).__name__})") from None
            try:
                instance = userdata.get("IBM_QUANTUM_INSTANCE") or None
            except Exception:
                instance = None
        except ImportError:
            pass
    if token:
        print(f"Using credentials from {source}")
        return QiskitRuntimeService(token=token, instance=instance)
    print("No IBM_QUANTUM_TOKEN in .env, using saved account")
    return QiskitRuntimeService()

# Aer simulator built from the chip's current calibration
def live_simulator(backend):
    from qiskit_aer import AerSimulator
    return AerSimulator.from_backend(backend)

# Adds T1/T2 decay during idle time, scheduled with the chip's real gate durations
def with_idle_decay(circuits, backend, wait_us=0.0):
    from qiskit.circuit import CircuitInstruction, Delay
    from qiskit.transpiler import PassManager
    from qiskit.transpiler.passes import ALAPScheduleAnalysis, PadDelay
    from qiskit_aer.noise.passes import RelaxationNoisePass
    t = backend.target

    def prop(q, k, default):
        p = t.qubit_properties[q] if t.qubit_properties else None
        v = getattr(p, k, None) if p else None
        return v if v else default
    t1 = [prop(q, "t1", 1e-3) for q in range(backend.num_qubits)]
    t2 = [min(prop(q, "t2", 1e-3), 2 * t1[q]) for q in range(backend.num_qubits)]
    relax = RelaxationNoisePass(t1, t2, dt=backend.dt, op_types=[Delay])
    pm = PassManager([ALAPScheduleAnalysis(target=t), PadDelay(target=t)])
    out = []
    for c in circuits:
        c = c.copy()
        if wait_us and "syn" in [r.name for r in c.cregs]:
            first = next(i for i, ins in enumerate(c.data) if ins.operation.name == "measure" and any(c.find_bit(b).registers[0][0].name == "out" for b in ins.clbits))
            data_q = [ins.qubits[0] for ins in c.data[first:] if ins.operation.name == "measure" and c.find_bit(ins.clbits[0]).registers[0][0].name == "out"]
            for q in data_q:
                c.data.insert(first, CircuitInstruction(Delay(int(wait_us * 1e-6 / backend.dt), "dt"), (q,)))
        out.append(relax(pm.run(c)))
    return out

# Physical qubit with the lowest readout error
def best_readout_qubit(backend):
    errs = {q[0]: p.error for q, p in backend.target["measure"].items() if p is not None and p.error is not None}
    return min(errs, key=errs.get)

# Sampler result -> counts keyed 'out syn', as the decoders expect
def joined_counts(pub):
    counts = {}
    for o, s in zip(pub.data.out.get_bitstrings(), pub.data.syn.get_bitstrings()):
        counts[f"{o} {s}"] = counts.get(f"{o} {s}", 0) + 1
    return counts

def qpu_seconds(job):
    return (job.metrics() or {}).get("usage", {}).get("qpu_charge_time_seconds")